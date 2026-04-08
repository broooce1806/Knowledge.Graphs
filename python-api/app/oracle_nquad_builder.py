"""
N-Quad builder for Oracle.
"""

import re
from rdflib import ConjunctiveGraph, Namespace, RDF, OWL, XSD, URIRef, Literal

ORACLEG = Namespace("http://example.org/oracle/graph#")
RESOURCE = Namespace("http://example.org/oracle/resource/")
GRAPH_NS = Namespace("http://example.org/oracle/graph/named/")
DCT = Namespace("http://purl.org/dc/terms/")

def _slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")

_XSD_MAP = {
    "sectionPageStart": XSD.integer,
}

def build_oracle_nquads(
    entities: list[dict],
    relationships: list[dict],
    doc_title: str,
    graph_iri: str | None = None,
) -> tuple[str, int]:
    
    if graph_iri is None:
        graph_iri = str(GRAPH_NS[_slugify(doc_title)])

    named_graph = URIRef(graph_iri)
    cg = ConjunctiveGraph()
    g = cg.get_context(named_graph)

    g.bind("oracleg", ORACLEG)
    g.bind("res", RESOURCE)
    g.bind("dct", DCT)

    from datetime import datetime, timezone
    loaded_at = datetime.now(timezone.utc).isoformat()
    g.add((named_graph, DCT.modified, Literal(loaded_at, datatype=XSD.dateTime)))
    g.add((named_graph, DCT.title, Literal(doc_title)))
    g.add((named_graph, DCT.source, Literal(doc_title)))
    g.add((named_graph, DCT.creator, Literal("Graph RAG Pipeline")))

    entity_uris: dict[str, URIRef] = {}

    for ent in entities:
        eid = ent["id"]
        etype = ent["type"]
        props = ent.get("properties", {})

        uri = RESOURCE[_slugify(eid)]
        entity_uris[eid] = uri

        g.add((uri, RDF.type, ORACLEG[etype]))

        for pname, pvalue in props.items():
            if pvalue is None or pvalue == "":
                continue
            xsd_type = _XSD_MAP.get(pname, XSD.string)
            g.add((uri, ORACLEG[pname], Literal(pvalue, datatype=xsd_type)))

    for rel in relationships:
        src_uri = entity_uris.get(rel["source"])
        tgt_uri = entity_uris.get(rel["target"])
        if src_uri is None or tgt_uri is None:
            continue
        predicate = ORACLEG[rel["relationship"]]
        g.add((src_uri, predicate, tgt_uri))

    nquads = cg.serialize(format="nquads")
    quad_count = len(g)

    return nquads, quad_count
