"""
Graph RAG retrieval module.

Replaces the original 1-hop URI regex approach with a 2-hop literal-anchored
traversal that correctly follows the ontology property chains to reach
descriptive content (problemDesc, solutionDesc, technologyName etc.)
"""

import time
import os
import json
import logging
from openai import OpenAI
from .graphdb_client import sparql_query

logger = logging.getLogger(__name__)


def extract_entities_from_question(question: str) -> list[str]:
    """
    Use GPT-4o to extract named entities and key concepts from the question.
    Returns a list of strings to use as SPARQL search anchors.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return []

    client = OpenAI(api_key=api_key)
    prompt = f"""
Extract the key named entities (companies, industries, technologies, use cases, problems etc.)
from the following question.
Return them as a JSON object with a single key 'entities' containing a list of strings.
Include broad search terms if no specific entity is found.

Question: {question}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You extract named entities and core concepts from questions "
                        "and output JSON with a single key 'entities' containing a list of strings."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(response.choices[0].message.content)
        return data.get("entities", [])
    except Exception as e:
        logger.error("Failed to extract entities: %s", e)
        return []


def _build_traversal_query(ent_clean: str) -> str:
    """
    Build a SPARQL query that:
      1. Anchors on nodes whose literal property values match the entity string (case-insensitive).
      2. Retrieves direct (1-hop) properties of those anchor nodes.
      3. Retrieves 2-hop outbound properties (anchor -> mid -> o).
      4. Retrieves inbound relationships pointing TO the anchor node.

    This correctly traverses property chains such as:
      Company -[hasSolution]-> Solution -[usesTechnology]-> Technology -[technologyName]-> "Neo4j"
      Section -[hasUseCase]-> UseCase -[hasProblem]-> Problem -[problemDesc]-> "..."
    """
    return f"""
SELECT DISTINCT ?s ?p ?o
WHERE {{
  {{
    # 1-hop outbound: anchor node's direct properties
    ?anchor ?anyProp ?labelVal .
    FILTER(isLiteral(?labelVal) && regex(str(?labelVal), "{ent_clean}", "i"))
    ?anchor ?p ?o .
    BIND(?anchor AS ?s)
  }}
  UNION
  {{
    # 2-hop outbound: anchor -> intermediate node -> value
    ?anchor ?anyProp ?labelVal .
    FILTER(isLiteral(?labelVal) && regex(str(?labelVal), "{ent_clean}", "i"))
    ?anchor ?hop1 ?mid .
    FILTER(?hop1 != <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>)
    ?mid ?p ?o .
    BIND(?mid AS ?s)
  }}
  UNION
  {{
    # Inbound: other nodes pointing TO the anchor
    ?anchor ?anyProp ?labelVal .
    FILTER(isLiteral(?labelVal) && regex(str(?labelVal), "{ent_clean}", "i"))
    ?s ?p ?anchor .
    BIND(?anchor AS ?o)
  }}
}}
LIMIT 150
"""


def _clean_uri(value: str) -> str:
    """Strip namespace prefix from a URI to produce a readable local name."""
    return value.split("#")[-1].split("/")[-1]


def query_graph_rag(question: str) -> dict:
    """
    Main Graph RAG retrieval function.

    For each entity extracted from the question:
      - Runs a 2-hop SPARQL traversal anchored on literal label matches.
      - Deduplicates triples across all entity queries.
      - Returns a formatted context string ready for LLM consumption.

    Returns a dict with keys:
      context          - newline-joined triple strings
      triples_used     - count of unique triples retrieved
      source           - "graph_rag"
      latency_ms       - total wall-clock time in milliseconds
      extracted_entities - list of entities used as anchors
      error            - present only on failure
    """
    start_time = time.time()

    entities = extract_entities_from_question(question)
    logger.info("Graph RAG entities extracted: %s", entities)

    if not entities:
        return {
            "context": "",
            "triples_used": 0,
            "source": "graph_rag",
            "latency_ms": (time.time() - start_time) * 1000,
            "error": "No entities found in question",
        }

    seen = set()
    all_triples: list[str] = []

    for ent in entities:
        # Sanitise for safe SPARQL string interpolation
        ent_clean = ent.replace('"', "").replace("'", "").replace("\\", "")
        if not ent_clean:
            continue

        query = _build_traversal_query(ent_clean)

        try:
            results = sparql_query(query)
        except Exception as e:
            logger.error("Graph RAG SPARQL failed for entity '%s': %s", ent, e)
            continue

        bindings = results.get("results", {}).get("bindings", [])
        logger.info("Entity '%s' returned %d bindings", ent, len(bindings))

        for b in bindings:
            s_raw = b["s"]["value"]
            p_raw = b["p"]["value"]
            o_raw = b["o"]["value"]

            s_clean = _clean_uri(s_raw)
            p_clean = _clean_uri(p_raw)

            # Keep literals as-is; clean URIs for object nodes
            o_clean = (
                o_raw
                if b["o"]["type"] == "literal"
                else _clean_uri(o_raw)
            )

            # Skip uninformative RDF boilerplate triples
            if p_clean in ("type", "sameAs"):
                continue

            triple = f"{s_clean} -[{p_clean}]-> {o_clean}"

            if triple not in seen:
                seen.add(triple)
                all_triples.append(triple)

    context = "\n".join(all_triples)
    latency = (time.time() - start_time) * 1000

    logger.info(
        "Graph RAG complete: %d unique triples, %.0f ms", len(all_triples), latency
    )

    return {
        "context": context,
        "triples_used": len(all_triples),
        "source": "graph_rag",
        "latency_ms": latency,
        "extracted_entities": entities,
    }