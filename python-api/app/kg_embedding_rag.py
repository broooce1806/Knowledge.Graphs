"""
KG Embedding RAG module.

Converts RDF triples into natural language sentences before embedding,
so cosine similarity with natural language questions is meaningful.
"""

import time
import os
import logging
import logging
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from .vector_store import get_chroma_client
from .graphdb_client import sparql_query

logger = logging.getLogger(__name__)

# Ontology/system graphs to skip — these contain schema triples not content
SKIP_GRAPHS = {
    "http://example.org/neo4j/casestudy/ontology",
    "http://example.org/oracle/graph/ontology",
    "http://example.org/skos/graph",
}

# Human-readable templates per predicate local name
# Anything not listed falls back to the generic template
PREDICATE_TEMPLATES = {
    "companyName":      lambda s, o: f"{s} is a company named {o}.",
    "industryName":     lambda s, o: f"{s} operates in the {o} industry.",
    "technologyName":   lambda s, o: f"{s} is a technology called {o}.",
    "personName":       lambda s, o: f"{s} is a person named {o}.",
    "personRole":       lambda s, o: f"{s} has the role of {o}.",
    "metricValue":      lambda s, o: f"{s} achieved a metric value of {o}.",
    "metricContext":    lambda s, o: f"{s} metric context: {o}.",
    "problemDesc":      lambda s, o: f"The problem is: {o}",
    "solutionDesc":     lambda s, o: f"The graph solution is: {o}",
    "useCaseName":      lambda s, o: f"{s} is a use case named {o}.",
    "sectionName":      lambda s, o: f"{s} is a section named {o}.",
    "algorithmName":    lambda s, o: f"{s} is a graph algorithm named {o}.",
    "regulationName":   lambda s, o: f"{s} is a regulation named {o}.",
    "documentName":     lambda s, o: f"The document is named {o}.",
    "hasCompany":       lambda s, o: f"{s} features the company {o}.",
    "hasChallenge":     lambda s, o: f"{s} faced the challenge {o}.",
    "hasSolution":      lambda s, o: f"{s} implemented the solution {o}.",
    "hasResult":        lambda s, o: f"{s} achieved the result {o}.",
    "usesTechnology":   lambda s, o: f"{s} uses the technology {o}.",
    "hasProblem":       lambda s, o: f"{s} addresses the problem {o}.",
    "hasGraphSolution": lambda s, o: f"{s} has the graph solution {o}.",
    "usesAlgorithm":    lambda s, o: f"{s} applies the algorithm {o}.",
    "hasUseCase":       lambda s, o: f"{s} contains the use case {o}.",
    "coversIndustry":   lambda s, o: f"{s} covers the industry sector {o}.",
    "operatesInIndustry": lambda s, o: f"{s} operates in the industry {o}.",
    "employedBy":       lambda s, o: f"{s} is employed by {o}.",
    "broader":          lambda s, o: f"{s} is a narrower concept under {o}.",
    "narrower":         lambda s, o: f"{s} has a narrower concept {o}.",
    "exactMatch":       lambda s, o: f"{s} is the same concept as {o}.",
    "related":          lambda s, o: f"{s} is related to {o}.",
    "prefLabel":        lambda s, o: f"{s} is known as {o}.",
    "altLabel":         lambda s, o: f"{s} is also known as {o}.",
}

GENERIC_TEMPLATE = lambda s, p, o: f"{s} {p.replace('_', ' ')} {o}."


def _clean(value: str, is_literal: bool) -> str:
    """Return the local name for URIs, raw value for literals."""
    if is_literal:
        return value.strip()
    return value.split("#")[-1].split("/")[-1].replace("-", " ").replace("_", " ")


def _to_sentence(s: str, p: str, o: str,
                 s_raw: str, p_raw: str, o_raw: str,
                 o_is_literal: bool) -> str:
    """
    Convert a triple into a natural language sentence using predicate templates.
    Falls back to a generic template for unknown predicates.
    """
    p_local = p_raw.split("#")[-1].split("/")[-1]
    template = PREDICATE_TEMPLATES.get(p_local)
    if template:
        return template(s, o)
    return GENERIC_TEMPLATE(s, p_local, o)


def materialize_kg_embeddings(collection_name: str = "kg_triples", force: bool = False) -> int:
    """
    Fetches all instance data triples from production named graphs in GraphDB,
    converts them to natural language sentences, and stores embeddings in ChromaDB.

    Only production graphs are embedded — ontology and SKOS graphs are skipped
    because they contain schema triples that add noise without aiding retrieval.

    Args:
        collection_name: The name of the ChromaDB collection.
        force: If True, always rebuilds the collection. If False, skips if count matches.
    """
    # Fetch all triples across all named graphs
    query = """
    SELECT ?g ?s ?p ?o
    WHERE {
      GRAPH ?g { ?s ?p ?o }
    }
    """

    try:
        results = sparql_query(query)
    except Exception as e:
        logger.error("Failed to fetch triples for KG embeddings: %s", e)
        return 0

    bindings = results.get("results", {}).get("bindings", [])
    if not bindings:
        logger.warning("No triples returned from GraphDB.")
        return 0

    sentences = []
    metadatas = []
    ids = []

    for idx, b in enumerate(bindings):
        g_raw = b["g"]["value"]

        # Skip ontology and SKOS graphs — content-free schema triples
        if g_raw in SKIP_GRAPHS:
            continue

        # Also skip staging graphs — only embed production data
        if "/staging/" in g_raw:
            continue

        s_raw = b["s"]["value"]
        p_raw = b["p"]["value"]
        o_raw = b["o"]["value"]
        o_is_literal = b["o"]["type"] == "literal"

        # Skip rdf:type and owl boilerplate — not useful for retrieval
        p_local = p_raw.split("#")[-1].split("/")[-1]
        if p_local in ("type", "sameAs", "inverseOf", "equivalentClass",
                       "subClassOf", "domain", "range"):
            continue

        s = _clean(s_raw, False)
        p = _clean(p_raw, False)
        o = _clean(o_raw, o_is_literal)

        sentence = _to_sentence(s, p, o, s_raw, p_raw, o_raw, o_is_literal)

        # Store rich metadata so results are traceable
        meta = {
            "graph":    g_raw,
            "subject":  s_raw,
            "predicate": p_raw,
            "is_prod":  "/prod/" in g_raw,
        }

        sentences.append(sentence)
        metadatas.append(meta)
        ids.append(f"kg_{idx}")

    if not sentences:
        logger.warning("No embeddable triples after filtering.")
        return 0

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not set.")
        return 0

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    client = get_chroma_client()

    # Heuristic check
    try:
        existing_count = client.get_collection(collection_name).count()
        if not force and existing_count == len(sentences):
            logger.info(
                "KG embeddings collection already up to date (%d sentences). Skipping.",
                existing_count,
            )
            return existing_count
        
        # If force=True or count mismatch, clear and rebuild
        client.delete_collection(collection_name)
        logger.info("Rebuilding KG embeddings collection (force=%s).", force)
    except Exception:
        # Collection does not exist yet
        pass

    # Initialize vectorstore AFTER potential deletion
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    logger.info("Storing %d KG sentences...", len(sentences))

    
    # Batch processing via LangChain
    batch_size = 500
    total = 0
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        
        vectorstore.add_texts(
            texts=batch_sentences,
            metadatas=batch_meta,
            ids=batch_ids,
        )
        total += len(batch_sentences)
        logger.info("Embedded batch %d/%d", i // batch_size + 1,
                    (len(sentences) + batch_size - 1) // batch_size)

    logger.info("KG embedding complete: %d sentences stored in '%s'",
                total, collection_name)
    return total



def query_kg_embedding_rag(
    question: str,
    collection_name: str = "kg_triples",
    top_k: int = 20,
) -> dict:
    """
    Query ChromaDB for KG triple sentences semantically matching the question.

    Returns a dict with keys:
      context     - newline-joined matched sentences
      statements  - list of matched sentence strings
      source      - "kg_embed_rag"
      latency_ms  - wall-clock time in milliseconds
      error       - present only on failure
    """
    start_time = time.time()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {
            "context": "", "statements": [], "source": "kg_embed_rag",
            "latency_ms": 0, "error": "OPENAI_API_KEY not set",
        }

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    client = get_chroma_client()

    try:
        vectorstore = Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=embeddings,
        )
    except Exception:
        return {
            "context": "", "statements": [], "source": "kg_embed_rag",
            "latency_ms": 0,
            "error": (
                f"Collection '{collection_name}' not found. "
                "Call POST /materialize-kg-embeddings first."
            ),
        }

    try:
        # Use simple similarity search
        docs = vectorstore.similarity_search(question, k=top_k)
        statements = [d.page_content for d in docs]
    except Exception as e:
        logger.error("KG embedding query failed: %s", e)
        return {
            "context": "", "statements": [], "source": "kg_embed_rag",
            "latency_ms": (time.time() - start_time) * 1000, "error": str(e),
        }


    context = "\n".join(statements)
    latency = (time.time() - start_time) * 1000

    logger.info(
        "KG Embed RAG: %d statements retrieved in %.0f ms", len(statements), latency
    )

    return {
        "context": context,
        "statements": statements,
        "source": "kg_embed_rag",
        "latency_ms": latency,
    }