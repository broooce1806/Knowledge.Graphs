"""
N-Quad builder — converts the extracted entity/relationship JSON
into RDF N-Quads using rdflib.
"""

import re
from rdflib import Graph, ConjunctiveGraph, Namespace, RDF, OWL, XSD, URIRef, Literal

# ─── Namespaces (must match ontology_builder.py) ─────────────────────────────
NEO4JCS = Namespace("http://example.org/neo4j/casestudy#")
RESOURCE = Namespace("http://example.org/neo4j/casestudy/resource/")
GRAPH_NS = Namespace("http://example.org/neo4j/casestudy/graph/")
DCT = Namespace("http://purl.org/dc/terms/")


def _slugify(text: str) -> str:
    """Convert a string to a URL-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


# Maps ontology datatype property names to XSD types
_XSD_MAP = {
    "employeeCount": XSD.integer,
}


def build_nquads(
    entities: list[dict],
    relationships: list[dict],
    doc_title: str,
    graph_iri: str | None = None,
) -> tuple[str, int]:
    """
    Convert extracted entities and relationships into N-Quads.

    Parameters
    ----------
    entities : list of {"id", "type", "properties": {...}}
    relationships : list of {"source", "relationship", "target"}
    doc_title : document title (used for graph IRI default)
    graph_iri : optional named-graph IRI override

    Returns
    -------
    (nquads_string, quad_count)
    """
    if graph_iri is None:
        graph_iri = str(GRAPH_NS[_slugify(doc_title)])

    named_graph = URIRef(graph_iri)
    cg = ConjunctiveGraph()
    g = cg.get_context(named_graph)

    g.bind("neo4jcs", NEO4JCS)
    g.bind("res", RESOURCE)
    g.bind("dct", DCT)

    from datetime import datetime, timezone
    loaded_at = datetime.now(timezone.utc).isoformat()
    g.add((named_graph, DCT.modified, Literal(loaded_at, datatype=XSD.dateTime)))
    g.add((named_graph, DCT.title, Literal(doc_title)))
    g.add((named_graph, DCT.source, Literal(doc_title)))
    g.add((named_graph, DCT.creator, Literal("Graph RAG Pipeline")))

    # ── Build entity nodes ───────────────────────────────────────────────────
    entity_uris: dict[str, URIRef] = {}

    for ent in entities:
        eid = ent["id"]
        etype = ent["type"]
        props = ent.get("properties", {})

        uri = RESOURCE[_slugify(eid)]
        entity_uris[eid] = uri

        # rdf:type
        g.add((uri, RDF.type, NEO4JCS[etype]))

        # Data properties
        for pname, pvalue in props.items():
            if pvalue is None or pvalue == "":
                continue
            xsd_type = _XSD_MAP.get(pname, XSD.string)
            g.add((uri, NEO4JCS[pname], Literal(pvalue, datatype=xsd_type)))

    # ── Build relationship edges ─────────────────────────────────────────────
    for rel in relationships:
        src_uri = entity_uris.get(rel["source"])
        tgt_uri = entity_uris.get(rel["target"])
        if src_uri is None or tgt_uri is None:
            continue  # skip dangling references
        predicate = NEO4JCS[rel["relationship"]]
        g.add((src_uri, predicate, tgt_uri))

    # ── Serialize to N-Quads ─────────────────────────────────────────────────
    nquads = cg.serialize(format="nquads")
    quad_count = len(g)

    return nquads, quad_count
