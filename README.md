# Graph RAG Pipeline

A fully automated knowledge graph pipeline that ingests PDF documents from Google Drive, extracts structured entities using GPT-4o, validates them against SHACL constraints, and loads them into a production Ontotext GraphDB instance as RDF triples — with ChromaDB vector embeddings for hybrid RAG retrieval.

## Architecture

```
Google Drive → n8n → FastAPI Sidecar → GraphDB (Staging → SHACL → Production)
                                      → ChromaDB (Vector Embeddings)
                                      → OpenAI GPT-4o (Entity Extraction)
```

### Components

| Component | Role |
|-----------|------|
| **n8n** | Workflow orchestration — file discovery, PDF extraction, branching |
| **FastAPI (python-api)** | Python sidecar — ontology generation, LLM extraction, N-Quad building, SHACL validation, vector embedding |
| **GraphDB** | RDF triple store with SPARQL 1.1, named graph separation for staging/production |
| **ChromaDB** | Persistent vector store for document chunk embeddings |
| **OpenAI GPT-4o** | Structured entity/relationship extraction guided by ontology schema |

## Document Corpus

**5 documents** across **2 structurally distinct types**:

- **Neo4j Case Studies** (4 PDFs): Boston Scientific, Cisco, Japanese Auto Manufacturer, Caterpillar
- **Oracle Ebook** (1 PDF): "17 Use Cases for Graph Databases and Graph Analytics" — 17 use cases across 6 industry sectors

## Semantic Layer

Three complementary W3C standards form the semantic backbone:

| Layer | Standard | Purpose |
|-------|----------|---------|
| Schema | **OWL** | Class/property definitions for both ontologies |
| Validation | **SHACL** | Structural constraint enforcement (required properties, cardinality) |
| Vocabulary | **SKOS** | Synonym resolution, hierarchy traversal, cross-ontology navigation |

### Ontologies

- **Neo4j Case Study Ontology** — 12 classes (CaseStudy, Company, Challenge, Solution, Result, Person, Technology, Metric, etc.) with 16 object properties, inverse declarations, and functional properties
- **Oracle Ebook Ontology** — Hierarchical structure (Section → UseCase → Problem → GraphSolution) with cross-ontology `owl:equivalentClass` alignment
- **SKOS Vocabulary** — Unified concept scheme with `skos:broader`/`skos:narrower` hierarchy, `skos:altLabel` synonyms, and `skos:exactMatch` cross-ontology links

## Pipeline Flow

```
1. Generate & Load Ontologies (Neo4j OWL + Oracle OWL)
2. Generate & Load SKOS Vocabulary
3. For each document:
   a. Download PDF from Google Drive
   b. Extract text
   c. [Parallel] Vector embedding → ChromaDB
   d. [Parallel] GPT-4o entity extraction → Build N-Quads → Load to Staging
4. Validate & Promote (Staging → SHACL → Production)
```

### Staging-to-Production Promotion (9 Steps)

1. Fetch staging graph as Turtle from GraphDB
2. Parse into rdflib Graph
3. Load SHACL shape file (neo4j or oracle)
4. Run pyshacl validation
5. **FAIL** → Log to dead letter, return 422, leave staging for inspection
6. **PASS** → Clear production graph (idempotency)
7. Upload validated Turtle to production
8. Clear staging graph
9. Return response with triple count and timestamp

## ETL Best Practices

- **Idempotency** — `clear_before_load: true` prevents duplicate triples on re-runs.
- **Deterministic Identity** — Entities are uniquely identified using a `Type__Name` slugified pattern (e.g., `company__cisco-systems`). This ensures stable IRIs across multiple documents and prevents "slug hallucinations" by the LLM.
- **Relationship Integrity Validation** — The N-Quad builder verifies that the number of extracted relationships matches the triples successfully added to the graph, logging errors for any missing source/target nodes.
- **Reference Grounding** — The `CaseStudy` entity is grounded in the document title, preventing cross-document node collisions.
- **Provenance** — Dublin Core Terms metadata (`dct:modified`, `dct:title`, `dct:source`, `dct:creator`) on every named graph.
- **Error Handling** — Typed HTTP status codes (503 GraphDB offline, 504 timeout, 502 connection error) with dead letter logging.
- **SHACL Validation Gate** — Blocks LLM hallucinations from reaching production.

## Quick Start

### Prerequisites

- Docker & Docker Compose
- OpenAI API key
- Google Drive with source PDFs
- Ontotext GraphDB instance (local or cloud)

### Setup

```bash
# 1. Clone
git clone https://github.com/broooce1806/Knowledge.Graphs.git
cd Knowledge.Graphs

# 2. Configure environment
cp .env.example .env
# Edit .env with your API keys and GraphDB credentials:
#   OPENAI_API_KEY=sk-...
#   GRAPHDB_URL=http://host.docker.internal:7200
#   GRAPHDB_REPOSITORY=graph-rag
#   GRAPHDB_USERNAME=       (optional, for cloud instances)
#   GRAPHDB_PASSWORD=       (optional, for cloud instances)

# 3. Start
docker compose up -d --build

# 4. Access
# n8n UI:        http://localhost:5678
# Python API:    http://localhost:8000/docs
```

## API Endpoints

### Core Pipeline
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/generate-ontology` | Generate Neo4j OWL ontology |
| POST | `/oracle/generate-ontology` | Generate Oracle OWL ontology |
| POST | `/generate-skos` | Generate unified SKOS vocabulary |
| POST | `/load` | Load Turtle/N-Quads to GraphDB |
| POST | `/load-skos` | Load SKOS vocabulary |
| POST | `/extract` | GPT-4o entity extraction (Neo4j schema) |
| POST | `/oracle/extract` | GPT-4o entity extraction (Oracle schema) |
| POST | `/build-nquads` | Convert entities to N-Quads |
| POST | `/oracle/build-nquads` | Convert Oracle entities to N-Quads |
| POST | `/embed` | Chunk text and store in ChromaDB |
| POST | `/validate-and-promote` | SHACL validate staging → promote to prod |

### Evaluation & Quality
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/eval/dashboard` | View visual RAG quality dashboard |
| POST | `/eval/materialize-kg-embeddings` | Update ChromaDB with natural language triples |
| POST | `/eval/benchmark` | Run full automated triple quality benchmark |

### Monitoring
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API + GraphDB connectivity check |
| GET | `/dead-letters` | View failed pipeline operations |
| GET | `/verify-graphs` | List named graphs with triple counts |
| GET | `/verify-alignment` | Check owl:equivalentClass resolution |
| GET | `/verify-skos` | List SKOS concepts by hierarchy |

## Project Structure

```
├── docker-compose.yml
├── .env.example
├── .gitignore
├── python-api/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── __init__.py
│       ├── main.py                    # FastAPI app — all endpoints
│       ├── ontology_builder.py        # Neo4j OWL ontology (rdflib)
│       ├── oracle_ontology_builder.py # Oracle OWL ontology (rdflib)
│       ├── skos_builder.py            # Unified SKOS vocabulary
│       ├── extractor.py               # Neo4j GPT-4o extraction
│       ├── oracle_extractor.py        # Oracle GPT-4o extraction
│       ├── nquad_builder.py           # Neo4j N-Quad serialiser
│       ├── oracle_nquad_builder.py    # Oracle N-Quad serialiser
│       ├── graphdb_client.py          # GraphDB REST client (httpx + BasicAuth)
│       ├── vector_store.py            # ChromaDB + LangChain embeddings
│       └── shapes/
│           ├── neo4j_shapes.ttl       # SHACL constraints for Neo4j entities
│           └── oracle_shapes.ttl      # SHACL constraints for Oracle entities
```

## Tech Stack

| Category | Technology |
|----------|-----------|
| Orchestration | n8n |
| API Framework | FastAPI + Uvicorn |
| RDF / Ontology | rdflib, OWL, SHACL, SKOS |
| Validation | pyshacl |
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | ChromaDB + LangChain |
| Triple Store | Ontotext GraphDB |
| HTTP Client | httpx |
| Containerisation | Docker Compose |
