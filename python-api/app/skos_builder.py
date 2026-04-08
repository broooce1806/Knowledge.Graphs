"""
SKOS vocabulary builder — generates a SKOS ConceptScheme that unifies
domain vocabulary from both the Neo4j case study ontology and the Oracle
graph use cases ebook ontology into a navigable, query-expandable taxonomy.
"""

from rdflib import Graph, Namespace, RDF, RDFS, OWL, Literal, URIRef
from rdflib.namespace import SKOS, DCTERMS


# ─── Namespaces ──────────────────────────────────────────────────────────────
NEO4JCS = Namespace("http://example.org/neo4j/casestudy#")
ORACLEG = Namespace("http://example.org/oracle/graph#")
SKOSG   = Namespace("http://example.org/skos/graph#")


def _slug(name: str) -> str:
    """Convert a human label into a URI-safe slug."""
    return name.replace(" ", "_").replace("-", "_")


def _add_concept(g: Graph, local_name: str, pref_label: str,
                 alt_labels: list[str] | None = None,
                 scheme: URIRef | None = None,
                 same_as: URIRef | None = None) -> URIRef:
    """Helper to declare a skos:Concept with common properties."""
    concept = SKOSG[local_name]
    g.add((concept, RDF.type, SKOS.Concept))
    g.add((concept, SKOS.prefLabel, Literal(pref_label)))
    if alt_labels:
        for label in alt_labels:
            g.add((concept, SKOS.altLabel, Literal(label)))
    if scheme:
        g.add((concept, SKOS.inScheme, scheme))
    if same_as:
        g.add((concept, OWL.sameAs, same_as))
    return concept


def build_skos_vocabulary() -> tuple[str, int]:
    """
    Build the SKOS ConceptScheme and return (ttl_string, triple_count).
    """
    g = Graph()
    g.bind("skos",    SKOS)
    g.bind("skosg",   SKOSG)
    g.bind("neo4jcs", NEO4JCS)
    g.bind("oracleg", ORACLEG)
    g.bind("owl",     OWL)
    g.bind("dct",     DCTERMS)

    # ═════════════════════════════════════════════════════════════════════════
    # Concept Scheme
    # ═════════════════════════════════════════════════════════════════════════
    scheme = SKOSG["GraphDatabaseKnowledgeScheme"]
    g.add((scheme, RDF.type, SKOS.ConceptScheme))
    g.add((scheme, SKOS.prefLabel, Literal("Graph Database Knowledge Scheme")))
    g.add((scheme, DCTERMS.description, Literal(
        "Unified SKOS vocabulary that organises domain concepts from "
        "Neo4j customer case studies and the Oracle '17 Use Cases for "
        "Graph Databases and Graph Analytics' ebook into a single "
        "navigable, query-expandable taxonomy."
    )))

    # ═════════════════════════════════════════════════════════════════════════
    # NEO4J BRANCH — Industries
    # ═════════════════════════════════════════════════════════════════════════
    neo4j_life_sciences = _add_concept(
        g, "Neo4j_LifeSciences", "Life Sciences",
        alt_labels=["Healthcare", "Biomedical"],
        scheme=scheme,
        same_as=NEO4JCS["Industry_LifeSciences"],
    )
    neo4j_it = _add_concept(
        g, "Neo4j_InformationTechnology", "Information Technology",
        alt_labels=["IT", "Tech"],
        scheme=scheme,
        same_as=NEO4JCS["Industry_InformationTechnology"],
    )
    neo4j_manufacturing = _add_concept(
        g, "Neo4j_Manufacturing", "Manufacturing",
        alt_labels=["Industrial", "Production"],
        scheme=scheme,
        same_as=NEO4JCS["Industry_Manufacturing"],
    )
    neo4j_automotive = _add_concept(
        g, "Neo4j_Automotive", "Automotive",
        alt_labels=["Automobile", "Vehicle Industry"],
        scheme=scheme,
        same_as=NEO4JCS["Industry_Automotive"],
    )

    # ─── Neo4j Use Case Types ────────────────────────────────────────────────
    neo4j_supply_chain = _add_concept(
        g, "Neo4j_SupplyChainAnalysis", "Supply Chain Analysis",
        alt_labels=["Supply Chain Management"],
        scheme=scheme,
    )
    g.add((neo4j_supply_chain, SKOS.broader, neo4j_manufacturing))

    neo4j_knowledge_graph = _add_concept(
        g, "Neo4j_KnowledgeGraph", "Knowledge Graph",
        alt_labels=["Enterprise Knowledge Graph"],
        scheme=scheme,
    )
    g.add((neo4j_knowledge_graph, SKOS.broader, neo4j_it))

    neo4j_nlp = _add_concept(
        g, "Neo4j_NLP", "Natural Language Processing",
        alt_labels=["NLP", "Text Analytics"],
        scheme=scheme,
    )
    g.add((neo4j_nlp, SKOS.broader, neo4j_manufacturing))

    neo4j_mdm = _add_concept(
        g, "Neo4j_MasterDataManagement", "Master Data Management",
        alt_labels=["MDM"],
        scheme=scheme,
    )
    g.add((neo4j_mdm, SKOS.broader, neo4j_it))

    # ─── Neo4j Technologies ──────────────────────────────────────────────────
    neo4j_tech = _add_concept(g, "Neo4j_Neo4j", "Neo4j",
                              alt_labels=["Neo4j Graph Database"], scheme=scheme)
    neo4j_auradb = _add_concept(g, "Neo4j_AuraDB", "Neo4j AuraDB Enterprise",
                                alt_labels=["AuraDB"], scheme=scheme)
    neo4j_gds = _add_concept(g, "Neo4j_GDS", "Graph Data Science Library",
                             alt_labels=["GDS", "Neo4j GDS"], scheme=scheme)
    neo4j_cypher = _add_concept(g, "Neo4j_Cypher", "Cypher",
                                alt_labels=["Cypher Query Language"], scheme=scheme)
    neo4j_python = _add_concept(g, "Neo4j_Python", "Python", scheme=scheme)
    neo4j_sap = _add_concept(g, "Neo4j_SAP_ERP", "SAP ERP",
                             alt_labels=["SAP"], scheme=scheme)
    neo4j_wordnet = _add_concept(g, "Neo4j_WordNet", "WordNet", scheme=scheme)
    neo4j_stanford = _add_concept(g, "Neo4j_StanfordParser",
                                  "Stanford Dependency Parser",
                                  alt_labels=["Stanford NLP"], scheme=scheme)

    # Technology → Use Case links
    for tech in [neo4j_tech, neo4j_auradb, neo4j_gds, neo4j_cypher]:
        g.add((tech, SKOS.related, neo4j_knowledge_graph))
    g.add((neo4j_sap, SKOS.related, neo4j_supply_chain))
    g.add((neo4j_wordnet, SKOS.related, neo4j_nlp))
    g.add((neo4j_stanford, SKOS.related, neo4j_nlp))
    g.add((neo4j_python, SKOS.related, neo4j_nlp))

    # ═════════════════════════════════════════════════════════════════════════
    # ORACLE BRANCH — Industry Sectors
    # ═════════════════════════════════════════════════════════════════════════
    oracle_financial = _add_concept(
        g, "Oracle_FinancialServices", "Financial Services",
        alt_labels=["Finance", "Banking"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_FinancialServices"],
    )
    oracle_manufacturing = _add_concept(
        g, "Oracle_Manufacturing", "Manufacturing",
        alt_labels=["Industrial"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_Manufacturing"],
    )
    oracle_government = _add_concept(
        g, "Oracle_Government", "Government",
        alt_labels=["Public Sector"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_Government"],
    )
    oracle_data_reg = _add_concept(
        g, "Oracle_DataRegulation", "Data Regulation and Privacy",
        alt_labels=["Data Privacy", "Compliance"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_DataRegulation"],
    )
    oracle_marketing = _add_concept(
        g, "Oracle_Marketing", "Marketing",
        alt_labels=["Digital Marketing", "Advertising"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_Marketing"],
    )
    oracle_ai_ml = _add_concept(
        g, "Oracle_AIandML", "AI and Machine Learning Research",
        alt_labels=["Artificial Intelligence", "Machine Learning"],
        scheme=scheme,
        same_as=ORACLEG["IndustrySector_AIandML"],
    )

    # ─── Oracle Use Cases (17 total) ─────────────────────────────────────────
    # Financial Services (3)
    oracle_money_laundering = _add_concept(
        g, "Oracle_MoneyLaundering", "Money Laundering", scheme=scheme)
    g.add((oracle_money_laundering, SKOS.broader, oracle_financial))

    oracle_money_mules = _add_concept(
        g, "Oracle_DetectingMoneyMules", "Detecting Money Mules", scheme=scheme)
    g.add((oracle_money_mules, SKOS.broader, oracle_financial))

    oracle_fraud = _add_concept(
        g, "Oracle_RealTimeFraudDetection", "Real-Time Fraud Detection",
        alt_labels=["Fraud Detection"], scheme=scheme)
    g.add((oracle_fraud, SKOS.broader, oracle_financial))

    # Manufacturing (3)
    oracle_bom = _add_concept(
        g, "Oracle_BillOfMaterials", "Bill of Materials",
        alt_labels=["BOM"], scheme=scheme)
    g.add((oracle_bom, SKOS.broader, oracle_manufacturing))

    oracle_traceability = _add_concept(
        g, "Oracle_Traceability", "Traceability", scheme=scheme)
    g.add((oracle_traceability, SKOS.broader, oracle_manufacturing))

    oracle_mdm = _add_concept(
        g, "Oracle_MasterDataManagement", "Master Data Management",
        alt_labels=["MDM"], scheme=scheme)
    g.add((oracle_mdm, SKOS.broader, oracle_manufacturing))

    # Government (3)
    oracle_tax_fraud = _add_concept(
        g, "Oracle_TaxFraud", "Tax Fraud", scheme=scheme)
    g.add((oracle_tax_fraud, SKOS.broader, oracle_government))

    oracle_criminal = _add_concept(
        g, "Oracle_CriminalInvestigation", "Criminal Investigation", scheme=scheme)
    g.add((oracle_criminal, SKOS.broader, oracle_government))

    oracle_contact_tracing = _add_concept(
        g, "Oracle_ContactTracing", "Contact Tracing", scheme=scheme)
    g.add((oracle_contact_tracing, SKOS.broader, oracle_government))

    # Data Regulation and Privacy (3)
    oracle_gdpr = _add_concept(
        g, "Oracle_GDPR", "GDPR",
        alt_labels=["General Data Protection Regulation"], scheme=scheme)
    g.add((oracle_gdpr, SKOS.broader, oracle_data_reg))

    oracle_data_privacy = _add_concept(
        g, "Oracle_DataPrivacy", "Data Privacy", scheme=scheme)
    g.add((oracle_data_privacy, SKOS.broader, oracle_data_reg))

    oracle_cyber = _add_concept(
        g, "Oracle_CyberSecurity", "Cyber Security",
        alt_labels=["Cybersecurity"], scheme=scheme)
    g.add((oracle_cyber, SKOS.broader, oracle_data_reg))

    # Marketing (3)
    oracle_customer360 = _add_concept(
        g, "Oracle_Customer360", "Customer 360-Degree Analysis",
        alt_labels=["Customer 360"], scheme=scheme)
    g.add((oracle_customer360, SKOS.broader, oracle_marketing))

    oracle_recommendations = _add_concept(
        g, "Oracle_ProductRecommendations", "Product Recommendations",
        alt_labels=["Recommendation Engine"], scheme=scheme)
    g.add((oracle_recommendations, SKOS.broader, oracle_marketing))

    oracle_social_media = _add_concept(
        g, "Oracle_SocialMedia", "Social Media", scheme=scheme)
    g.add((oracle_social_media, SKOS.broader, oracle_marketing))

    # AI and Machine Learning Research (2)
    oracle_feature_eng = _add_concept(
        g, "Oracle_FeatureEngineering", "Feature Engineering", scheme=scheme)
    g.add((oracle_feature_eng, SKOS.broader, oracle_ai_ml))

    oracle_gnn = _add_concept(
        g, "Oracle_GraphNeuralNetworks", "Graph Neural Networks",
        alt_labels=["GNN"], scheme=scheme)
    g.add((oracle_gnn, SKOS.broader, oracle_ai_ml))

    # ─── Oracle Algorithms ───────────────────────────────────────────────────
    oracle_pagerank = _add_concept(
        g, "Oracle_PageRank", "PageRank", scheme=scheme)
    oracle_betweenness = _add_concept(
        g, "Oracle_BetweennessCentrality", "Betweenness Centrality",
        alt_labels=["Centrality"], scheme=scheme)
    oracle_dijkstra = _add_concept(
        g, "Oracle_Dijkstra", "Dijkstra",
        alt_labels=["Dijkstra's Algorithm", "Shortest Path"], scheme=scheme)
    oracle_clustering = _add_concept(
        g, "Oracle_Clustering", "Clustering",
        alt_labels=["Community Detection"], scheme=scheme)

    # Algorithm → Use Case links
    g.add((oracle_pagerank, SKOS.related, oracle_money_laundering))
    g.add((oracle_pagerank, SKOS.related, oracle_money_mules))
    g.add((oracle_pagerank, SKOS.related, oracle_customer360))
    g.add((oracle_betweenness, SKOS.related, oracle_criminal))
    g.add((oracle_betweenness, SKOS.related, oracle_money_laundering))
    g.add((oracle_dijkstra, SKOS.related, oracle_traceability))
    g.add((oracle_dijkstra, SKOS.related, oracle_bom))
    g.add((oracle_clustering, SKOS.related, oracle_fraud))
    g.add((oracle_clustering, SKOS.related, oracle_social_media))
    g.add((oracle_clustering, SKOS.related, oracle_gnn))

    # ═════════════════════════════════════════════════════════════════════════
    # CROSS-ONTOLOGY LINKS
    # ═════════════════════════════════════════════════════════════════════════

    # ─── skos:exactMatch — identical concepts across namespaces ──────────────
    g.add((neo4j_manufacturing, SKOS.exactMatch, oracle_manufacturing))

    # ─── skos:related — conceptual bridges across document sets ──────────────
    # Use case cross-links
    g.add((neo4j_supply_chain, SKOS.related, oracle_bom))
    g.add((neo4j_supply_chain, SKOS.related, oracle_traceability))
    g.add((neo4j_knowledge_graph, SKOS.related, oracle_mdm))
    g.add((neo4j_mdm, SKOS.related, oracle_mdm))

    # ═════════════════════════════════════════════════════════════════════════
    # skos:narrower — inverse of skos:broader for full top-down navigation
    # ═════════════════════════════════════════════════════════════════════════

    # Neo4j: Industry → Use Case Types
    g.add((neo4j_manufacturing, SKOS.narrower, neo4j_supply_chain))
    g.add((neo4j_manufacturing, SKOS.narrower, neo4j_nlp))
    g.add((neo4j_it, SKOS.narrower, neo4j_knowledge_graph))
    g.add((neo4j_it, SKOS.narrower, neo4j_mdm))

    # Oracle: Financial Services → Use Cases
    g.add((oracle_financial, SKOS.narrower, oracle_money_laundering))
    g.add((oracle_financial, SKOS.narrower, oracle_money_mules))
    g.add((oracle_financial, SKOS.narrower, oracle_fraud))

    # Oracle: Manufacturing → Use Cases
    g.add((oracle_manufacturing, SKOS.narrower, oracle_bom))
    g.add((oracle_manufacturing, SKOS.narrower, oracle_traceability))
    g.add((oracle_manufacturing, SKOS.narrower, oracle_mdm))

    # Oracle: Government → Use Cases
    g.add((oracle_government, SKOS.narrower, oracle_tax_fraud))
    g.add((oracle_government, SKOS.narrower, oracle_criminal))
    g.add((oracle_government, SKOS.narrower, oracle_contact_tracing))

    # Oracle: Data Regulation → Use Cases
    g.add((oracle_data_reg, SKOS.narrower, oracle_gdpr))
    g.add((oracle_data_reg, SKOS.narrower, oracle_data_privacy))
    g.add((oracle_data_reg, SKOS.narrower, oracle_cyber))

    # Oracle: Marketing → Use Cases
    g.add((oracle_marketing, SKOS.narrower, oracle_customer360))
    g.add((oracle_marketing, SKOS.narrower, oracle_recommendations))
    g.add((oracle_marketing, SKOS.narrower, oracle_social_media))

    # Oracle: AI/ML → Use Cases
    g.add((oracle_ai_ml, SKOS.narrower, oracle_feature_eng))
    g.add((oracle_ai_ml, SKOS.narrower, oracle_gnn))

    # ─── Serialize ───────────────────────────────────────────────────────────
    ttl = g.serialize(format="turtle")
    return ttl, len(g)
