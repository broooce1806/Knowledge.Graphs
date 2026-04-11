"""
FastAPI application — n8n calls these endpoints to orchestrate the
case-study knowledge-graph pipeline.
"""

import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import httpx
from openai import APITimeoutError, APIConnectionError

from .ontology_builder import build_ontology
from .extractor import extract_from_text
from .nquad_builder import build_nquads
from .vector_store import store_chunks
from .oracle_ontology_builder import build_oracle_ontology
from .oracle_extractor import extract_oracle_from_text
from .oracle_nquad_builder import build_oracle_nquads
from .skos_builder import build_skos_vocabulary
from .graphdb_client import (
    upload_turtle,
    upload_nquads,
    clear_graph,
    sparql_query,
    health_check as graphdb_health,
)

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-25s  %(levelname)-5s  %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Graph RAG — Python Pipeline API",
    description="Sidecar service for ontology generation, LLM extraction, "
                "N-Quad building, and GraphDB loading.",
    version="0.1.0",
)
_dead_letter: list[dict] = []

def log_dead_letter(stage: str, doc_title: str, error: str) -> None:
    from datetime import datetime, timezone
    entry = {
        "stage": stage,
        "doc_title": doc_title,
        "error": error,
        "failed_at": datetime.now(timezone.utc).isoformat(),
    }
    _dead_letter.append(entry)
    logger.error("DEAD LETTER [%s] doc=%s error=%s", stage, doc_title, error)

@app.get("/dead-letters")
def get_dead_letters():
    return {"count": len(_dead_letter), "entries": _dead_letter}

# ─── Schemas ─────────────────────────────────────────────────────────────────

class ExtractRequest(BaseModel):
    text: str = Field(..., description="Full document text")
    doc_title: str = Field(..., description="Document title / filename")
    model: str = Field("gpt-4o", description="OpenAI model name")


class ExtractResponse(BaseModel):
    entities: list[dict]
    relationships: list[dict]
    entity_count: int
    relationship_count: int


class BuildNQuadsRequest(BaseModel):
    entities: list[dict]
    relationships: list[dict]
    doc_title: str
    graph_iri: str | None = Field(None, description="Optional named-graph IRI override")


class BuildNQuadsResponse(BaseModel):
    nquads: str
    quad_count: int


class LoadRequest(BaseModel):
    content: str = Field(..., description="Turtle or N-Quads content")
    format: str = Field(..., description="'turtle' or 'nquads'")
    graph_iri: str | None = Field(None, description="Named graph IRI (used for turtle and clearing)")
    clear_before_load: bool = Field(True, description="If True, clears the named graph before loading. Ensures idempotency.")


class PromoteRequest(BaseModel):
    staging_graph_iri: str = Field(..., description="The completely loaded staging graph IRI")
    prod_graph_iri: str = Field(..., description="The target prod graph IRI")
    ontology_type: str = Field(..., description="'neo4j' or 'oracle'")

class PromoteResponse(BaseModel):
    status: str
    prod_graph_iri: str
    triple_count: int
    timestamp: str


class LoadResponse(BaseModel):
    status: str
    detail: dict | None = None


class EmbedRequest(BaseModel):
    text: str = Field(..., description="Full document text")
    doc_title: str = Field(..., description="Document title / filename")
    collection: str = Field("casestudy_docs", description="ChromaDB collection name")


class EmbedResponse(BaseModel):
    status: str
    chunks_stored: int


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Basic health check — also probes GraphDB connectivity."""
    gdb = graphdb_health()
    return {"api": "ok", "graphdb": gdb}


@app.post("/generate-ontology")
def generate_ontology():
    """
    Generate the case-study ontology using rdflib and return the
    serialized Turtle.  n8n calls this once per pipeline run.
    """
    logger.info("Generating ontology …")
    ttl, count = build_ontology()
    logger.info("Ontology ready — %d triples", count)
    return {"ttl": ttl, "triple_count": count}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    """
    Send document text to OpenAI for entity/relationship extraction
    guided by the ontology schema.
    """
    try:
        result = extract_from_text(
            text=req.text,
            doc_title=req.doc_title,
            model=req.model,
        )
    except APITimeoutError as e:
        log_dead_letter("extract", req.doc_title, f"OpenAI timeout: {e}")
        raise HTTPException(status_code=504, detail="OpenAI request timed out")
    except APIConnectionError as e:
        log_dead_letter("extract", req.doc_title, f"OpenAI connection error: {e}")
        raise HTTPException(status_code=502, detail="Cannot reach OpenAI API")
    except Exception as e:
        log_dead_letter("extract", req.doc_title, f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return ExtractResponse(
        entities=result["entities"],
        relationships=result["relationships"],
        entity_count=len(result["entities"]),
        relationship_count=len(result["relationships"]),
    )


@app.post("/build-nquads", response_model=BuildNQuadsResponse)
def build_nquads_endpoint(req: BuildNQuadsRequest):
    """
    Convert extracted entities & relationships into N-Quads.
    """
    nquads, count = build_nquads(
        entities=req.entities,
        relationships=req.relationships,
        doc_title=req.doc_title,
        graph_iri=req.graph_iri,
    )
    return BuildNQuadsResponse(nquads=nquads, quad_count=count)


@app.post("/load", response_model=LoadResponse)
def load(req: LoadRequest):
    """
    Upload Turtle or N-Quads content to GraphDB.
    """
    try:
        if req.clear_before_load and req.graph_iri:
            clear_graph(req.graph_iri)

        if req.format == "turtle":
            detail = upload_turtle(req.content, graph_iri=req.graph_iri)
        elif req.format == "nquads":
            detail = upload_nquads(req.content)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format: {req.format}. Use 'turtle' or 'nquads'.",
            )
    except httpx.ConnectError as e:
        log_dead_letter("load", req.graph_iri or "default", f"GraphDB offline: {e}")
        raise HTTPException(status_code=503, detail="GraphDB is unreachable")
    except httpx.TimeoutException as e:
        log_dead_letter("load", req.graph_iri or "default", f"GraphDB timeout: {e}")
        raise HTTPException(status_code=504, detail="GraphDB request timed out")
    except Exception as e:
        log_dead_letter("load", req.graph_iri or "default", f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return LoadResponse(status="loaded", detail=detail)


@app.post("/validate-and-promote", response_model=PromoteResponse)
def validate_and_promote(req: PromoteRequest):
    """
    Validate staging graph against SHACL shapes, then promote to Prod.
    """
    import importlib.resources as pkg_resources
    from pathlib import Path
    from pyshacl import validate
    from rdflib import ConjunctiveGraph, Graph
    from datetime import datetime, timezone
    from .graphdb_client import get_graph_turtle, clear_graph, upload_turtle

    if req.ontology_type not in ["neo4j", "oracle"]:
        raise HTTPException(status_code=400, detail="ontology_type must be 'neo4j' or 'oracle'")

    # Step 1: Query GraphDB for the Staging Dataset
    try:
        ttl_content = get_graph_turtle(req.staging_graph_iri)
    except httpx.ConnectError as e:
        raise HTTPException(status_code=503, detail="GraphDB is unreachable")
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail="GraphDB request timed out")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch staging graph: {e}")

    # Step 2: Parse into Memory
    data_graph = Graph()
    try:
        data_graph.parse(data=ttl_content, format="turtle")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse staging Turtle: {e}")

    # Step 3: Load Shapes
    shapes_dir = Path(__file__).parent / "shapes"
    shapes_file = shapes_dir / f"{req.ontology_type}_shapes.ttl"
    
    if not shapes_file.exists():
        raise HTTPException(status_code=500, detail=f"Shapes file not found: {shapes_file}")

    shapes_graph = Graph()
    shapes_graph.parse(shapes_file, format="turtle")

    # Step 4: Run SHACL validation
    conforms, results_graph, results_text = validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="rdfs",
        abort_on_first=False,
        meta_shacl=False,
        advanced=False,
        debug=False
    )

    # Step 5: Fail state
    if not conforms:
        serialized_violations = results_graph.serialize(format="turtle")
        log_dead_letter("validate", req.ontology_type, f"SHACL Violation in staging {req.staging_graph_iri}:\n{serialized_violations}")
        raise HTTPException(
            status_code=422,
            detail=f"SHACL Validation Failed:\n{serialized_violations}"
        )
    
    # Step 6: Passed! Clear Prod beforehand for Idempotency
    try:
        clear_graph(req.prod_graph_iri)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear prod graph: {e}")

    # Step 7: Push the turtle payload cleanly to Prod!
    try:
        upload_turtle(ttl_content, graph_iri=req.prod_graph_iri)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload to prod graph: {e}")
        
    # Step 8: Clean up Staging cleanly so the next test doesn't duplicate
    try:
        clear_graph(req.staging_graph_iri)
    except Exception as e:
        logger.warning("Failed to clean up staging graph: %s", e)
        
    # Step 9: Delivery
    return PromoteResponse(
        status="promoted",
        prod_graph_iri=req.prod_graph_iri,
        triple_count=len(data_graph),
        timestamp=datetime.now(timezone.utc).isoformat()
    )


@app.delete("/clear-graph")
def clear(graph_iri: str):
    """
    Delete all triples in a named graph (useful for re-ingestion).
    """
    try:
        result = clear_graph(graph_iri)
    except Exception as e:
        logger.exception("Clear graph failed")
        raise HTTPException(status_code=502, detail=str(e))
    return result


@app.post("/embed", response_model=EmbedResponse)
def embed_endpoint(req: EmbedRequest):
    """
    Chunk the document dynamically and store semantic embeddings in ChromaDB.
    """
    try:
        count = store_chunks(req.text, req.doc_title, req.collection)
        return EmbedResponse(status="success", chunks_stored=count)
    except httpx.ConnectError as e:
        log_dead_letter("embed", req.doc_title, f"Chroma or OpenAI connection error: {e}")
        raise HTTPException(status_code=503, detail="Connection error during embedding")
    except APITimeoutError as e:
        log_dead_letter("embed", req.doc_title, f"OpenAI timeout: {e}")
        raise HTTPException(status_code=504, detail="OpenAI request timed out")
    except APIConnectionError as e:
        log_dead_letter("embed", req.doc_title, f"OpenAI connection error: {e}")
        raise HTTPException(status_code=502, detail="Cannot reach OpenAI API")
    except Exception as e:
        log_dead_letter("embed", req.doc_title, f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ─── Oracle Endpoints ──────────────────────────────────────────────────────────

@app.post("/oracle/generate-ontology")
def generate_oracle_ontology_endpoint():
    try:
        ttl, count = build_oracle_ontology()
        return {"ttl": ttl, "triple_count": count}
    except Exception as e:
        logger.exception("Failed to generate Oracle ontology")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/oracle/load-ontology")
def load_oracle_ontology(req: LoadRequest):
    try:
        from .graphdb_client import upload_turtle
        detail = upload_turtle(req.content, graph_iri=req.graph_iri)
        return LoadResponse(status="loaded", detail=detail)
    except httpx.ConnectError as e:
        log_dead_letter("load_oracle_ontology", req.graph_iri or "default", f"GraphDB offline: {e}")
        raise HTTPException(status_code=503, detail="GraphDB is unreachable")
    except httpx.TimeoutException as e:
        log_dead_letter("load_oracle_ontology", req.graph_iri or "default", f"GraphDB timeout: {e}")
        raise HTTPException(status_code=504, detail="GraphDB request timed out")
    except Exception as e:
        log_dead_letter("load_oracle_ontology", req.graph_iri or "default", f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/oracle/extract")
def extract_oracle_endpoint(req: ExtractRequest):
    try:
        return extract_oracle_from_text(req.text, req.doc_title, req.model)
    except APITimeoutError as e:
        log_dead_letter("extract_oracle", req.doc_title, f"OpenAI timeout: {e}")
        raise HTTPException(status_code=504, detail="OpenAI request timed out")
    except APIConnectionError as e:
        log_dead_letter("extract_oracle", req.doc_title, f"OpenAI connection error: {e}")
        raise HTTPException(status_code=502, detail="Cannot reach OpenAI API")
    except Exception as e:
        log_dead_letter("extract_oracle", req.doc_title, f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/oracle/build-nquads")
def build_oracle_nquads_endpoint(req: BuildNQuadsRequest):
    try:
        nquads, count = build_oracle_nquads(
            entities=req.entities,
            relationships=req.relationships,
            doc_title=req.doc_title,
            graph_iri=req.graph_iri,
        )
        return {"nquads": nquads, "quad_count": count}
    except Exception as e:
        logger.exception("Oracle N-Quads generation failed")
        raise HTTPException(status_code=500, detail=str(e))

# ─── SKOS Endpoints ──────────────────────────────────────────────────────────

@app.post("/generate-skos")
def generate_skos_endpoint():
    try:
        ttl, count = build_skos_vocabulary()
        return {"ttl": ttl, "triple_count": count}
    except Exception as e:
        logger.exception("Failed to generate SKOS vocabulary")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/load-skos")
def load_skos(req: LoadRequest):
    try:
        detail = upload_turtle(req.content, graph_iri=req.graph_iri)
        return LoadResponse(status="loaded", detail=detail)
    except httpx.ConnectError as e:
        log_dead_letter("load_skos", req.graph_iri or "default", f"GraphDB offline: {e}")
        raise HTTPException(status_code=503, detail="GraphDB is unreachable")
    except httpx.TimeoutException as e:
        log_dead_letter("load_skos", req.graph_iri or "default", f"GraphDB timeout: {e}")
        raise HTTPException(status_code=504, detail="GraphDB request timed out")
    except Exception as e:
        log_dead_letter("load_skos", req.graph_iri or "default", f"Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ─── Verification Endpoints ──────────────────────────────────────────────────

@app.get("/verify-alignment")
def verify_alignment():
    query = """
    PREFIX owl: <http://www.w3.org/2002/07/owl#>
    SELECT ?class1 ?class2
    WHERE {
      ?class1 owl:equivalentClass ?class2 .
    }
    """
    try:
        return sparql_query(query)
    except Exception as e:
        logger.exception("Alignment verification failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/verify-graphs")
def verify_graphs():
    query = """
    SELECT ?graph (COUNT(*) as ?tripleCount)
    WHERE { GRAPH ?graph { ?s ?p ?o } }
    GROUP BY ?graph
    ORDER BY DESC(?tripleCount)
    """
    try:
        return sparql_query(query)
    except Exception as e:
        logger.exception("Graph verification failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/verify-skos")
def verify_skos():
    query = """
    PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
    SELECT ?concept ?label ?broader
    WHERE {
      ?concept a skos:Concept ;
               skos:prefLabel ?label .
      OPTIONAL { ?concept skos:broader ?broader }
    }
    ORDER BY ?broader ?label
    """
    try:
        return sparql_query(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ─── Triple Quality Evaluation Endpoints ─────────────────────────────────────

from fastapi.responses import HTMLResponse
from .kg_embedding_rag import materialize_kg_embeddings
from .rag_evaluator import evaluate_single, run_benchmark
from .dashboard import get_dashboard_html

@app.get("/eval/dashboard", response_class=HTMLResponse)
def eval_dashboard():
    """Returns the visual HTML dashboard for evaluating RAG triple extraction quality."""
    return get_dashboard_html()

@app.post("/eval/materialize-kg-embeddings")
def eval_materialize(force: bool = False):
    try:
        count = materialize_kg_embeddings(force=force)
        return {"status": "success", "embedded_count": count}
    except Exception as e:
        logger.exception("Materialization failed")
        raise HTTPException(status_code=500, detail=str(e))

class EvalRequest(BaseModel):
    question: str
    model: str = "gpt-4o"

@app.post("/eval/compare")
def eval_compare(req: EvalRequest):
    try:
        return evaluate_single(req.question, req.model)
    except Exception as e:
        logger.exception("Evaluation comparison failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/eval/benchmark")
def eval_benchmark(model: str = "gpt-4o"):
    try:
        return run_benchmark(model)
    except Exception as e:
        logger.exception("Benchmark failed")
        raise HTTPException(status_code=500, detail=str(e))

# ─── ADD THESE TO YOUR EXISTING main.py ──────────────────────────────────────
#
# Place these Pydantic models with your other model definitions,
# and the endpoints with your other endpoint definitions.
# ─────────────────────────────────────────────────────────────────────────────

# ── Pydantic models (add near your other BaseModel classes) ──────────────────

class TripleAuditRequest(BaseModel):
    doc_title: str = Field(
        ...,
        description="Document filename as used in the graph IRI, e.g. 'boston-scientific.pdf'",
    )
    source_text: str = Field(
        ...,
        description="Full extracted PDF text for this document",
    )
    model: str = Field("gpt-4o", description="OpenAI model to use as judge")
    max_triples: int = Field(
        50,
        description="Maximum number of triples to verify. Increase for full coverage.",
    )


class BenchmarkRequest(BaseModel):
    model: str = Field("gpt-4o", description="OpenAI model to use for evaluation")


class MaterializeRequest(BaseModel):
    force: bool = Field(
        True,
        description="If True, always rebuild the KG embeddings collection from scratch.",
    )


# ── Endpoints (add in the Evaluation section of main.py) ────────────────────

@app.post("/eval/triple-audit")
def triple_audit_endpoint(req: TripleAuditRequest):
    """
    Directly verify whether extracted triples faithfully represent
    the source document text.

    This measures triple quality independent of retrieval — it answers
    whether GPT-4o preserved meaning during extraction or hallucinated
    content that was never in the source PDF.

    Returns per-triple verdicts, hallucination rate, and average
    faithfulness score per predicate type.
    """
    try:
        from .rag_evaluator import run_triple_audit
        return run_triple_audit(
            doc_title=req.doc_title,
            source_text=req.source_text,
            model=req.model,
            max_triples=req.max_triples,
        )
    except Exception as e:
        logger.exception("Triple audit failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/eval/benchmark")
def benchmark_endpoint(req: BenchmarkRequest):
    """
    Run the full RAG benchmark across all configured questions.

    Compares Vector RAG (ground-truth baseline), Graph RAG (SPARQL triples),
    and KG Embedding RAG. Returns aggregate scores and per-question details
    with analysis notes explaining false baseline cases and hallucinations.

    Auto-triggers KG embedding materialisation if the collection is empty.
    """
    try:
        from .rag_evaluator import run_benchmark
        return run_benchmark(model=req.model)
    except Exception as e:
        logger.exception("Benchmark failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/eval/materialize-kg-embeddings")
def materialize_endpoint(req: MaterializeRequest):
    """
    Convert all production graph triples to natural language sentences
    and store embeddings in ChromaDB for KG Embedding RAG retrieval.

    Use force=True to always rebuild (picks up template changes).
    Use force=False to skip if collection already has the expected count.
    """
    try:
        from .kg_embedding_rag import materialize_kg_embeddings
        count = materialize_kg_embeddings(force=req.force)
        return {
            "status": "ok",
            "sentences_embedded": count,
            "collection": "kg_triples",
            "force": req.force,
        }
    except Exception as e:
        logger.exception("KG embedding materialisation failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/eval/kg-collection-status")
def kg_collection_status():
    """
    Check whether the KG triples ChromaDB collection is populated.
    Use this to verify materialisation completed successfully before
    running the benchmark.
    """
    try:
        from .vector_store import get_chroma_client
        client = get_chroma_client()
        try:
            col = client.get_collection("kg_triples")
            count = col.count()
            sample = col.get(limit=3)
            return {
                "status": "populated" if count > 0 else "empty",
                "count": count,
                "sample_sentences": sample.get("documents", []),
            }
        except Exception:
            return {"status": "missing", "count": 0, "sample_sentences": []}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))