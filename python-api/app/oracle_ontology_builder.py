"""
Ontology builder — generates the Oracle Graph Use Cases ebook ontology using rdflib.
Covers the section-based structure: Industry > UseCase > Problem > GraphSolution
"""

from rdflib import Graph, Namespace, RDF, RDFS, OWL, XSD, URIRef, Literal
from rdflib.namespace import DC

# ─── Namespaces ──────────────────────────────────────────────────────────────
ORACLEG = Namespace("http://example.org/oracle/graph#")
NEO4JCS = Namespace("http://example.org/neo4j/casestudy#")
DCT = Namespace("http://purl.org/dc/terms/")


def build_oracle_ontology() -> tuple[str, int]:
    """
    Build the Oracle graph use cases ontology and return (ttl_string, triple_count).
    """
    g = Graph()
    g.bind("oracleg", ORACLEG)
    g.bind("neo4jcs", NEO4JCS)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    g.bind("dct", DCT)

    # ─── Ontology Declaration ────────────────────────────────────────────────
    ontology = URIRef("http://example.org/oracle/graph")
    g.add((ontology, RDF.type, OWL.Ontology))
    g.add((ontology, RDFS.label, Literal("Oracle Graph Use Cases Ontology")))
    g.add((ontology, DCT.publisher, Literal("Oracle")))
    g.add((ontology, DCT.description, Literal(
        "Ontology for the Oracle '17 Use Cases for Graph Databases and Graph Analytics' ebook. "
        "Covers industry sectors, use cases, problems, graph solutions, "
        "graph types, algorithms, and technologies referenced."
    )))

    # ─── Classes ─────────────────────────────────────────────────────────────
    classes = {
        # Document level
        "Document":        "A document ingested into the RAG pipeline",
        "Ebook":           "A multi-section ebook document — subclass of Document",

        # Content structure
        "Section":         "A top-level section of the ebook (e.g. Financial Services, Manufacturing)",
        "UseCase":         "A specific graph database use case described in the ebook",
        "Problem":         "The problem or challenge that the use case addresses",
        "GraphSolution":   "The graph-based solution proposed for the problem",

        # Domain concepts
        "IndustrySector":  "A broad industry or domain category (e.g. Financial Services, Government)",
        "GraphType":       "A type of graph model (e.g. Property Graph, RDF Graph)",
        "Algorithm":       "A graph algorithm referenced in the ebook (e.g. PageRank, Betweenness Centrality)",
        "Technology":      "A specific technology or product referenced (e.g. Oracle Autonomous Database)",
        "Concept":         "A graph concept explained in the ebook (e.g. vertices, edges, centrality)",
        "Regulation":      "A regulatory framework mentioned (e.g. GDPR)",
    }

    for cls_name, comment in classes.items():
        cls = ORACLEG[cls_name]
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.label, Literal(cls_name)))
        g.add((cls, RDFS.comment, Literal(comment)))

    # Subclass declarations
    g.add((ORACLEG.Ebook,        RDFS.subClassOf, ORACLEG.Document))
    g.add((ORACLEG.GraphSolution, RDFS.subClassOf, ORACLEG.UseCase))

    # ─── Equivalent Classes (cross-ontology alignment with Neo4j ontology) ──
    # These link the Oracle ontology to the Neo4j case study ontology
    g.add((ORACLEG.Problem,        OWL.equivalentClass, NEO4JCS.Challenge))
    g.add((ORACLEG.GraphSolution,  OWL.equivalentClass, NEO4JCS.Solution))
    g.add((ORACLEG.IndustrySector, OWL.equivalentClass, NEO4JCS.Industry))
    g.add((ORACLEG.UseCase,        OWL.equivalentClass, NEO4JCS.UseCase))

    # ─── Object Properties ───────────────────────────────────────────────────
    object_properties = [
        # Document structure
        ("hasSection",          "Ebook",         "Section",        "Links the ebook to its top-level sections"),
        ("belongsToSection",    "UseCase",        "Section",        "Links a use case to its parent section"),
        ("coversIndustry",      "Section",        "IndustrySector", "Links a section to the industry it covers"),
        ("hasUseCase",          "Section",        "UseCase",        "Links a section to its use cases"),

        # Use case structure
        ("hasProblem",          "UseCase",        "Problem",        "Links a use case to the problem it addresses"),
        ("hasGraphSolution",    "UseCase",        "GraphSolution",  "Links a use case to its graph-based solution"),
        ("solves",              "GraphSolution",  "Problem",        "Links a solution to the problem it solves"),
        ("solvedBy",            "Problem",        "GraphSolution",  "Inverse of solves"),

        # Graph technology references
        ("usesGraphType",       "UseCase",        "GraphType",      "Links a use case to the type of graph used"),
        ("usesAlgorithm",       "GraphSolution",  "Algorithm",      "Links a solution to graph algorithms it applies"),
        ("usesTechnology",      "GraphSolution",  "Technology",     "Links a solution to technologies it uses"),
        ("involvesConcept",     "UseCase",        "Concept",        "Links a use case to graph concepts it involves"),
        ("addressesRegulation", "UseCase",        "Regulation",     "Links a use case to a regulation it addresses"),

        # Cross-document links
        ("relatedToUseCase",    "UseCase",        "UseCase",        "Links related use cases across sections"),
    ]

    for prop_name, domain, range_, comment in object_properties:
        prop = ORACLEG[prop_name]
        g.add((prop, RDF.type, OWL.ObjectProperty))
        g.add((prop, RDFS.domain, ORACLEG[domain]))
        g.add((prop, RDFS.range, ORACLEG[range_]))
        g.add((prop, RDFS.comment, Literal(comment)))
        g.add((prop, RDFS.label, Literal(prop_name)))

    # ─── Inverse Properties ──────────────────────────────────────────────────
    g.add((ORACLEG.solves,           OWL.inverseOf, ORACLEG.solvedBy))
    g.add((ORACLEG.hasUseCase,       OWL.inverseOf, ORACLEG.belongsToSection))
    g.add((ORACLEG.hasGraphSolution, OWL.inverseOf, ORACLEG.solves))

    # ─── Functional Properties ───────────────────────────────────────────────
    g.add((ORACLEG.useCaseName,    RDF.type, OWL.FunctionalProperty))
    g.add((ORACLEG.sectionName,    RDF.type, OWL.FunctionalProperty))
    g.add((ORACLEG.algorithmName,  RDF.type, OWL.FunctionalProperty))

    # ─── Datatype Properties ─────────────────────────────────────────────────
    datatype_properties = [
        ("documentName",     "Document",       XSD.string,  "File name of the document"),
        ("documentTitle",    "Document",       XSD.string,  "Full title of the document"),
        ("sectionName",      "Section",        XSD.string,  "Name of the ebook section"),
        ("sectionPageStart", "Section",        XSD.integer, "Page number where the section starts"),
        ("useCaseName",      "UseCase",        XSD.string,  "Name of the graph use case"),
        ("problemDesc",      "Problem",        XSD.string,  "Description of the problem"),
        ("solutionDesc",     "GraphSolution",  XSD.string,  "Description of the graph solution"),
        ("industryName",     "IndustrySector", XSD.string,  "Name of the industry sector"),
        ("graphTypeName",    "GraphType",      XSD.string,  "Name of the graph type"),
        ("algorithmName",    "Algorithm",      XSD.string,  "Name of the graph algorithm"),
        ("technologyName",   "Technology",     XSD.string,  "Name of the technology or product"),
        ("conceptName",      "Concept",        XSD.string,  "Name of the graph concept"),
        ("regulationName",   "Regulation",     XSD.string,  "Name of the regulation or framework"),
    ]

    for prop_name, domain, range_, comment in datatype_properties:
        prop = ORACLEG[prop_name]
        g.add((prop, RDF.type, OWL.DatatypeProperty))
        g.add((prop, RDFS.domain, ORACLEG[domain]))
        g.add((prop, RDFS.range, range_))
        g.add((prop, RDFS.comment, Literal(comment)))
        g.add((prop, RDFS.label, Literal(prop_name)))

    # ─── Serialize ───────────────────────────────────────────────────────────
    ttl = g.serialize(format="turtle")
    return ttl, len(g)


def get_oracle_ontology_schema_prompt() -> str:
    """
    Return a compact schema description for use as LLM extraction context.
    Tells OpenAI exactly what to extract from the Oracle ebook.
    """
    classes_desc = [
        "Document — the ebook itself",
        "Ebook (subclass of Document) — the Oracle 17 use cases ebook",
        "Section — a top-level industry section (e.g. Financial Services, Manufacturing, Government)",
        "UseCase — a named graph use case within a section (e.g. Money Laundering, Bill of Materials)",
        "Problem — the specific problem described under 'The Problem' heading",
        "GraphSolution — the graph-based solution described under 'The Graph Solution' heading",
        "IndustrySector — the industry domain a section covers",
        "GraphType — type of graph used: Property Graph or RDF Graph",
        "Algorithm — a named graph algorithm (e.g. PageRank, Betweenness Centrality, Dijkstra)",
        "Technology — a named technology or product (e.g. Oracle Autonomous Database, Oracle Database)",
        "Concept — a graph concept explained in the ebook (e.g. vertex, edge, centrality, clustering)",
        "Regulation — a regulatory framework mentioned (e.g. GDPR)",
    ]

    relationships_desc = [
        "Ebook -hasSection-> Section",
        "Section -coversIndustry-> IndustrySector",
        "Section -hasUseCase-> UseCase",
        "UseCase -belongsToSection-> Section",
        "UseCase -hasProblem-> Problem",
        "UseCase -hasGraphSolution-> GraphSolution",
        "UseCase -usesGraphType-> GraphType",
        "UseCase -involvesConcept-> Concept",
        "UseCase -addressesRegulation-> Regulation",
        "GraphSolution -solves-> Problem",
        "GraphSolution -usesAlgorithm-> Algorithm",
        "GraphSolution -usesTechnology-> Technology",
        "UseCase -relatedToUseCase-> UseCase",
    ]

    data_props_desc = [
        "Document.documentName (string), .documentTitle (string)",
        "Section.sectionName (string), .sectionPageStart (integer)",
        "UseCase.useCaseName (string)",
        "Problem.problemDesc (string)",
        "GraphSolution.solutionDesc (string)",
        "IndustrySector.industryName (string)",
        "GraphType.graphTypeName (string) — values: 'Property Graph' or 'RDF Graph'",
        "Algorithm.algorithmName (string)",
        "Technology.technologyName (string)",
        "Concept.conceptName (string)",
        "Regulation.regulationName (string)",
    ]

    sections_hint = """
IMPORTANT — The ebook has these exact sections, each containing multiple use cases:
- Financial Services (page 7): Money Laundering, Detecting Money Mules, Real-Time Fraud Detection
- Manufacturing (page 10): Bill of Materials, Traceability, Master Data Management
- Government (page 13): Tax Fraud, Criminal Investigation, Contact Tracing
- Data Regulation and Privacy (page 16): GDPR, Data Privacy, Cyber Security
- Marketing (page 18): Customer 360-Degree Analysis, Product Recommendations, Social Media
- AI and Machine Learning Research (page 21): Feature Engineering, Graph Neural Networks

Extract ALL use cases. Each use case must have a Problem and a GraphSolution entity.
"""

    return (
        "=== ORACLE GRAPH EBOOK ONTOLOGY SCHEMA ===\n\n"
        "CLASSES:\n" + "\n".join(f"  - {c}" for c in classes_desc) + "\n\n"
        "RELATIONSHIPS (object properties):\n" + "\n".join(f"  - {r}" for r in relationships_desc) + "\n\n"
        "DATA PROPERTIES:\n" + "\n".join(f"  - {d}" for d in data_props_desc) + "\n\n"
        + sections_hint
    )
