"""
Ontology builder — generates the Neo4j Case Study ontology using rdflib.

Returns the serialized Turtle string and triple count.
"""

from rdflib import Graph, Namespace, RDF, RDFS, OWL, XSD, URIRef, Literal
from rdflib.namespace import DC

# ─── Namespaces ──────────────────────────────────────────────────────────────
NEO4JCS = Namespace("http://example.org/neo4j/casestudy#")
DCT = Namespace("http://purl.org/dc/terms/")


def build_ontology() -> tuple[str, int]:
    """
    Build the case-study ontology graph and return (ttl_string, triple_count).
    """
    g = Graph()
    g.bind("neo4jcs", NEO4JCS)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    g.bind("dct", DCT)

    # ─── Ontology declaration ────────────────────────────────────────────────
    ontology = URIRef("http://example.org/neo4j/casestudy")
    g.add((ontology, RDF.type, OWL.Ontology))
    g.add((ontology, RDFS.label, Literal("Neo4j Case Study Ontology")))
    g.add((ontology, DCT.publisher, Literal("Neo4j")))
    g.add((
        ontology,
        DCT.description,
        Literal(
            "Ontology for Neo4j case study documents covering companies, "
            "industries, challenges, solutions, results, persons, "
            "technologies and metrics."
        ),
    ))

    # ─── Classes ─────────────────────────────────────────────────────────────
    classes = {
        "Document":   "A document ingested into the RAG pipeline",
        "CaseStudy":  "A Neo4j case study document — subclass of Document",
        "Company":    "An organisation featured in a case study",
        "Industry":   "The industry sector a company operates in",
        "UseCase":    "The specific use case addressed in the case study",
        "Goal":       "The business goal the company aimed to achieve",
        "Challenge":  "The problem or obstacle the company faced",
        "Solution":   "The technical or strategic solution implemented",
        "Result":     "The outcome achieved after implementing the solution",
        "Person":     "A named individual mentioned in the case study",
        "Technology": "A specific technology, tool or platform referenced",
        "Metric":     "A quantified measurement mentioned in the results",
    }

    for cls_name, comment in classes.items():
        cls = NEO4JCS[cls_name]
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.label, Literal(cls_name)))
        g.add((cls, RDFS.comment, Literal(comment)))

    # CaseStudy is a subclass of Document
    g.add((NEO4JCS.CaseStudy, RDFS.subClassOf, NEO4JCS.Document))

    # ─── Object Properties ──────────────────────────────────────────────────
    object_properties = [
        ("hasCompany",         "CaseStudy", "Company",    "Links a case study to its featured company"),
        ("operatesInIndustry", "Company",   "Industry",   "Links a company to its industry sector"),
        ("hasUseCase",         "CaseStudy", "UseCase",    "Links a case study to its use case"),
        ("hasGoal",            "Company",   "Goal",       "Links a company to its business goal"),
        ("hasChallenge",       "Company",   "Challenge",  "Links a company to its challenge"),
        ("hasSolution",        "Company",   "Solution",   "Links a company to its solution"),
        ("hasResult",          "Company",   "Result",     "Links a company to its result"),
        ("achievedBySolution", "Goal",      "Solution",   "Links a goal to the solution that achieved it"),
        ("blockedByChallenge", "Goal",      "Challenge",  "Links a goal to the challenge that blocked it"),
        ("producedResult",     "Solution",  "Result",     "Links a solution to the result it produced"),
        ("resultOf",           "Result",    "Solution",   "Inverse of producedResult"),
        ("achieves",           "Solution",  "Goal",       "Inverse of achievedBySolution"),
        ("hasPerson",          "CaseStudy", "Person",     "Links a case study to a mentioned person"),
        ("employedBy",         "Person",    "Company",    "Links a person to their company"),
        ("usesTechnology",     "Solution",  "Technology", "Links a solution to a technology it uses"),
        ("hasMetric",          "Result",    "Metric",     "Links a result to a quantified metric"),
    ]

    for prop_name, domain, range_, comment in object_properties:
        prop = NEO4JCS[prop_name]
        g.add((prop, RDF.type, OWL.ObjectProperty))
        g.add((prop, RDFS.domain, NEO4JCS[domain]))
        g.add((prop, RDFS.range, NEO4JCS[range_]))
        g.add((prop, RDFS.comment, Literal(comment)))
        g.add((prop, RDFS.label, Literal(prop_name)))

    # ─── Inverse Properties ─────────────────────────────────────────────────
    g.add((NEO4JCS.producedResult,     OWL.inverseOf, NEO4JCS.resultOf))
    g.add((NEO4JCS.achievedBySolution, OWL.inverseOf, NEO4JCS.achieves))
    g.add((NEO4JCS.hasResult,          OWL.inverseOf, NEO4JCS.resultOf))

    # ─── Functional Properties ───────────────────────────────────────────────
    g.add((NEO4JCS.companyName, RDF.type, OWL.FunctionalProperty))
    g.add((NEO4JCS.personName,  RDF.type, OWL.FunctionalProperty))

    # ─── Datatype Properties ────────────────────────────────────────────────
    datatype_properties = [
        ("documentName",  "Document",   XSD.string,  "The file name of the document"),
        ("companyName",   "Company",    XSD.string,  "The name of the company"),
        ("companyType",   "Company",    XSD.string,  "The type or sector of the company"),
        ("employeeCount", "Company",    XSD.integer, "Number of employees"),
        ("revenue",       "Company",    XSD.string,  "Reported revenue of the company"),
        ("personName",    "Person",     XSD.string,  "Full name of the person"),
        ("personRole",    "Person",     XSD.string,  "Job title or role of the person"),
        ("industryName",  "Industry",   XSD.string,  "Name of the industry sector"),
        ("metricValue",   "Metric",     XSD.string,  "The quantified value of the metric"),
        ("metricContext", "Metric",     XSD.string,  "Description of what the metric measures"),
        ("technologyName","Technology", XSD.string,  "Name of the technology or tool"),
    ]

    for prop_name, domain, range_, comment in datatype_properties:
        prop = NEO4JCS[prop_name]
        g.add((prop, RDF.type, OWL.DatatypeProperty))
        g.add((prop, RDFS.domain, NEO4JCS[domain]))
        g.add((prop, RDFS.range, range_))
        g.add((prop, RDFS.comment, Literal(comment)))
        g.add((prop, RDFS.label, Literal(prop_name)))

    # ─── Equivalent Classes (for future merging) ────────────────────────────
    g.add((NEO4JCS.Solution,  OWL.equivalentClass, URIRef("http://example.org/oracle/graph#Solution")))
    g.add((NEO4JCS.Challenge, OWL.equivalentClass, URIRef("http://example.org/oracle/graph#Problem")))
    g.add((NEO4JCS.Result,    OWL.equivalentClass, URIRef("http://example.org/oracle/graph#Outcome")))

    # ─── Serialize ──────────────────────────────────────────────────────────
    ttl = g.serialize(format="turtle")
    return ttl, len(g)


def get_ontology_schema_prompt() -> str:
    """
    Return a compact human-readable description of the ontology schema
    for use as context in LLM extraction prompts.
    """
    classes_desc = [
        "Document — A document ingested into the RAG pipeline",
        "CaseStudy (subclass of Document) — A Neo4j case study document",
        "Company — An organisation featured in a case study",
        "Industry — The industry sector a company operates in",
        "UseCase — The specific use case addressed",
        "Goal — The business goal the company aimed to achieve",
        "Challenge — The problem or obstacle the company faced",
        "Solution — The technical or strategic solution implemented",
        "Result — The outcome achieved after implementing the solution",
        "Person — A named individual mentioned in the case study",
        "Technology — A specific technology, tool or platform referenced",
        "Metric — A quantified measurement mentioned in the results",
    ]

    relationships_desc = [
        "CaseStudy -hasCompany-> Company",
        "Company -operatesInIndustry-> Industry",
        "CaseStudy -hasUseCase-> UseCase",
        "Company -hasGoal-> Goal",
        "Company -hasChallenge-> Challenge",
        "Company -hasSolution-> Solution",
        "Company -hasResult-> Result",
        "Goal -achievedBySolution-> Solution",
        "Goal -blockedByChallenge-> Challenge",
        "Solution -producedResult-> Result",
        "CaseStudy -hasPerson-> Person",
        "Person -employedBy-> Company",
        "Solution -usesTechnology-> Technology",
        "Result -hasMetric-> Metric",
    ]

    data_props_desc = [
        "Document.documentName (string)",
        "Company.companyName (string), .companyType (string), .employeeCount (integer), .revenue (string)",
        "Person.personName (string), .personRole (string)",
        "Industry.industryName (string)",
        "Metric.metricValue (string), .metricContext (string)",
        "Technology.technologyName (string)",
    ]

    return (
        "=== ONTOLOGY SCHEMA ===\n\n"
        "CLASSES:\n" + "\n".join(f"  - {c}" for c in classes_desc) + "\n\n"
        "RELATIONSHIPS (object properties):\n" + "\n".join(f"  - {r}" for r in relationships_desc) + "\n\n"
        "DATA PROPERTIES:\n" + "\n".join(f"  - {d}" for d in data_props_desc)
    )
