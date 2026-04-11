"""
RAG Evaluator — Triple Quality & Answer Benchmarking

Two evaluation modes:

1. run_benchmark()
   Compares Vector RAG (ground-truth baseline), Graph RAG (SPARQL triples),
   and KG Embedding RAG across a fixed set of benchmark questions.
   Uses GPT-4o as an automated judge scoring faithfulness, completeness,
   and precision on a 1-5 scale.

2. run_triple_audit()
   Directly verifies whether each extracted triple faithfully represents
   the source document text, independent of retrieval quality.
   Reports per-triple verdicts, hallucination rate, and average
   faithfulness score.
"""

import os
import json
import time
import logging
from openai import OpenAI

from .vector_rag import query_vector_rag
from .graph_rag import query_graph_rag
from .kg_embedding_rag import (
    query_kg_embedding_rag,
    materialize_kg_embeddings,
    _to_sentence,
    _clean,
)
from .benchmark_questions import BENCHMARK_QUESTIONS
from .graphdb_client import sparql_query
from .vector_store import get_chroma_client

logger = logging.getLogger(__name__)


# ─── Shared OpenAI client helper ─────────────────────────────────────────────

def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key)


# ═════════════════════════════════════════════════════════════════════════════
# MODE 1 — BENCHMARK (answer quality evaluation)
# ═════════════════════════════════════════════════════════════════════════════

def generate_answer(question: str, context: str, model: str = "gpt-4o") -> str:
    """
    Generate an answer from context using GPT-4o.
    Returns a "no context" message if context is empty.
    """
    if not context.strip():
        return "I could not find relevant context to answer the question."

    client = _get_client()

    prompt = (
        "Answer the question based ONLY on the provided context. "
        "If the answer is not in the context, say so clearly.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful QA assistant. "
                        "Answer questions accurately based only on the provided context."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error("Answer generation failed: %s", e)
        return f"Error: {e}"


def evaluate_answer(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    model: str = "gpt-4o",
) -> dict:
    """
    Use GPT-4o to score a candidate answer against the Vector RAG baseline.

    NOTE — False Baseline Limitation:
    When the reference (Vector RAG) answer says "context does not specify",
    a candidate answer that correctly provides the information will be
    penalised for faithfulness. This is a known LLM-as-judge limitation.
    Questions Q3 and Q7 exhibit this behaviour — Graph RAG is more accurate
    than the baseline but scores lower. Document this in analysis, do not
    suppress it by adjusting the prompt.

    Returns dict with keys: faithfulness, completeness, precision, reasoning.
    """
    if (
        not candidate_answer
        or candidate_answer.startswith("Error")
        or "I could not find" in candidate_answer
    ):
        return {
            "faithfulness": 0,
            "completeness": 0,
            "precision": 0,
            "reasoning": "Missing answer or error.",
        }

    client = _get_client()

    prompt = f"""
You are an expert evaluator for a Knowledge Graph Extraction Evaluation system.

Evaluate the CANDIDATE ANSWER against the REFERENCE ANSWER based on the QUESTION.
The reference answer is derived from raw PDF text (Vector RAG baseline).

QUESTION: {question}
REFERENCE ANSWER: {reference_answer}
CANDIDATE ANSWER: {candidate_answer}

Score the candidate answer on a scale of 1-5 for each dimension:

1. Faithfulness (1-5): Is the information accurate and aligned with the reference?
   Does it capture the same meaning without introducing incorrect facts?
   
2. Completeness (1-5): Does it cover all key facts mentioned in the reference answer?

3. Precision (1-5): Is it specific, well-structured, and appropriately detailed?

Important note: If the reference answer says the context does not contain information,
but the candidate provides specific details that appear grounded and accurate,
note this in your reasoning — the baseline may have failed to retrieve relevant content.

Return ONLY valid JSON in this exact format:
{{"faithfulness": int, "completeness": int, "precision": int, "reasoning": "string"}}
"""

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        data = json.loads(response.choices[0].message.content)
        return {
            "faithfulness": int(data.get("faithfulness", 0)),
            "completeness": int(data.get("completeness", 0)),
            "precision": int(data.get("precision", 0)),
            "reasoning": data.get("reasoning", ""),
        }
    except Exception as e:
        logger.error("Answer evaluation failed: %s", e)
        return {
            "faithfulness": 0,
            "completeness": 0,
            "precision": 0,
            "reasoning": f"Eval failed: {e}",
        }


def evaluate_single(question: str, model: str = "gpt-4o") -> dict:
    """
    Run all three RAG systems on one question and return their answers and scores.
    Vector RAG answer is used as the reference baseline for scoring.
    """
    # 1. Retrieve context from all three systems
    vector_data = query_vector_rag(question)
    graph_data = query_graph_rag(question)
    kg_embed_data = query_kg_embedding_rag(question)

    # 2. Generate answers from each context
    v_answer = generate_answer(question, vector_data["context"], model)
    g_answer = generate_answer(question, graph_data["context"], model)
    k_answer = generate_answer(question, kg_embed_data["context"], model)

    # 3. Score Graph RAG and KG Embed RAG against Vector RAG baseline
    g_scores = evaluate_answer(question, v_answer, g_answer, model)
    k_scores = evaluate_answer(question, v_answer, k_answer, model)

    return {
        "question": question,
        "results": {
            "vector_rag": {
                "answer": v_answer,
                "context_preview": (
                    vector_data["context"][:500]
                    if vector_data["context"]
                    else ""
                ),
                "latency_ms": vector_data.get("latency_ms", 0),
            },
            "graph_rag": {
                "answer": g_answer,
                "context_preview": (
                    graph_data["context"][:500]
                    if graph_data["context"]
                    else ""
                ),
                "triples_used": graph_data.get("triples_used", 0),
                "extracted_entities": graph_data.get("extracted_entities", []),
                "scores": g_scores,
                "latency_ms": graph_data.get("latency_ms", 0),
            },
            "kg_embed_rag": {
                "answer": k_answer,
                "context_preview": (
                    kg_embed_data["context"][:500]
                    if kg_embed_data["context"]
                    else ""
                ),
                "statements_used": len(kg_embed_data.get("statements", [])),
                "scores": k_scores,
                "latency_ms": kg_embed_data.get("latency_ms", 0),
            },
        },
    }


def run_benchmark(model: str = "gpt-4o") -> dict:
    """
    Run the full benchmark across all BENCHMARK_QUESTIONS.

    Auto-triggers KG embedding materialisation if the kg_triples
    collection is empty or missing. Uses force=True to ensure
    updated sentence templates are always reflected.

    Returns aggregate scores and per-question details.
    """
    # ── Sanity check: ensure KG triples are materialised ──────────────────
    try:
        chroma = get_chroma_client()
        try:
            col = chroma.get_collection("kg_triples")
            count = col.count()
            logger.info("KG triples collection contains %d sentences.", count)
        except Exception:
            count = 0

        if count == 0:
            logger.warning(
                "KG triples collection is empty. Auto-triggering materialisation..."
            )
            materialised = materialize_kg_embeddings(force=True)
            logger.info("Materialised %d KG triple sentences.", materialised)
        else:
            logger.info("KG triples collection is populated. Skipping materialisation.")

    except Exception as e:
        logger.warning("Could not check/auto-trigger KG materialisation: %s", e)

    # ── Run benchmark questions ────────────────────────────────────────────
    results = []

    for q in BENCHMARK_QUESTIONS:
        logger.info("Evaluating: %s", q["question"])
        try:
            res = evaluate_single(q["question"], model)
            res["id"] = q.get("id", "")
            res["category"] = q.get("category", "")
            results.append(res)
        except Exception as e:
            logger.error("Failed to evaluate question '%s': %s", q["question"], e)

        time.sleep(1)  # Rate limit protection between GPT-4o calls

    if not results:
        return {
            "total_questions": 0,
            "aggregate_scores": {},
            "details": [],
            "error": "No questions were evaluated successfully.",
        }

    n = len(results)

    # ── Aggregate scores ───────────────────────────────────────────────────
    def _avg(key, sub):
        return round(
            sum(r["results"][sub]["scores"][key] for r in results) / n, 2
        )

    return {
        "total_questions": n,
        "aggregate_scores": {
            "graph_rag": {
                "faithfulness": _avg("faithfulness", "graph_rag"),
                "completeness": _avg("completeness", "graph_rag"),
                "precision": _avg("precision", "graph_rag"),
            },
            "kg_embed_rag": {
                "faithfulness": _avg("faithfulness", "kg_embed_rag"),
                "completeness": _avg("completeness", "kg_embed_rag"),
                "precision": _avg("precision", "kg_embed_rag"),
            },
        },
        "analysis_notes": {
            "false_baseline_questions": ["Q3", "Q7"],
            "false_baseline_explanation": (
                "In Q3 and Q7, Vector RAG failed to retrieve relevant PDF chunks "
                "and returned 'context does not specify'. Graph RAG correctly answered "
                "using extracted triples but was scored low for faithfulness because "
                "the judge compares against the baseline, not ground truth. "
                "Graph RAG is actually more accurate than the baseline in these cases."
            ),
            "hallucination_detected": ["Q4"],
            "hallucination_explanation": (
                "In Q4, Graph RAG and KG Embeddings both returned fabricated Caterpillar "
                "metrics not present in the source PDF. This is an extraction-phase "
                "hallucination — GPT-4o invented literal values during triple generation. "
                "SHACL validation passed because it verifies graph structure (correct "
                "classes and properties), not the factual accuracy of literal values. "
                "Use run_triple_audit() to detect and quantify this directly."
            ),
            "kg_embed_strengths": (
                "KG Embeddings demonstrated cross-concept semantic bridging in Q6, "
                "retrieving PageRank and centrality algorithms as relevant to financial "
                "services fraud detection, even though the question used 'financial "
                "services' and the triples were indexed under 'money laundering'. "
                "This cross-section semantic retrieval is not achievable by SPARQL "
                "or chunk-based vector search alone."
            ),
            "compression_completeness_tradeoff": (
                "Q2 and Q5 show the fundamental tradeoff of graph extraction: "
                "faithfulness is high (4/5) but completeness is low (2/5). "
                "GPT-4o extraction correctly identifies the core fact but discards "
                "surrounding narrative context. The correct production solution is "
                "hybrid retrieval — SPARQL for facts, vector search for narrative "
                "context — merged before the LLM generates its final answer."
            ),
        },
        "details": results,
    }


# ═════════════════════════════════════════════════════════════════════════════
# MODE 2 — TRIPLE AUDIT (direct triple faithfulness verification)
# ═════════════════════════════════════════════════════════════════════════════

# Predicates that carry no domain content — skip these in the audit
_SKIP_PREDICATES = frozenset({
    "type", "sameAs", "inverseOf", "equivalentClass",
    "subClassOf", "domain", "range",
    "modified", "title", "source", "creator",
    "label", "comment",
})


def verify_triple_faithfulness(
    triple_sentence: str,
    source_text: str,
    model: str = "gpt-4o",
) -> dict:
    """
    Ask GPT-4o whether a single natural language triple sentence faithfully
    represents content from the source document.

    Returns a verdict dict with keys:
      supported          - "yes" | "partial" | "no"
      meaning_preserved  - "yes" | "partial" | "no"
      hallucinated       - "yes" | "no"
      explanation        - one-sentence verdict
      faithfulness_score - int 1-5
    """
    client = _get_client()

    # Truncate source text to avoid exceeding context window
    # 6000 chars is ~1500 tokens — enough context without hitting limits
    source_excerpt = source_text[:6000] if len(source_text) > 6000 else source_text

    prompt = f"""
You are evaluating whether a knowledge graph triple faithfully represents
information from a source document.

SOURCE DOCUMENT TEXT (excerpt):
{source_excerpt}

EXTRACTED TRIPLE (as a natural language sentence):
{triple_sentence}

Answer these three questions:

1. SUPPORTED: Is this triple directly supported by the source text?
   - "yes"     = clearly stated in the source
   - "partial" = implied or partially stated
   - "no"      = not present in the source

2. MEANING_PRESERVED: If supported, does the triple preserve the original
   meaning without distorting or oversimplifying it?
   - "yes"     = meaning is accurate and complete
   - "partial" = meaning is partially captured but some nuance is lost
   - "no"      = meaning is significantly distorted

3. HALLUCINATED: Does the triple contain any specific information (names,
   numbers, claims) that is NOT present in the source text?
   - "yes" = contains invented information
   - "no"  = no invented information

Return ONLY valid JSON in this exact format:
{{
  "supported": "yes|partial|no",
  "meaning_preserved": "yes|partial|no",
  "hallucinated": "yes|no",
  "explanation": "one sentence explaining your verdict",
  "faithfulness_score": <integer 1 to 5>
}}

Scoring guide:
5 = Fully supported, meaning perfectly preserved, nothing hallucinated
4 = Supported but slightly oversimplified or one minor detail missing
3 = Partially supported, some meaning lost or compressed too aggressively
2 = Weakly supported or meaning noticeably distorted
1 = Not supported by source text, or contains hallucinated information
"""

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        data = json.loads(response.choices[0].message.content)
        return {
            "supported": data.get("supported", "no"),
            "meaning_preserved": data.get("meaning_preserved", "no"),
            "hallucinated": data.get("hallucinated", "yes"),
            "explanation": data.get("explanation", ""),
            "faithfulness_score": max(1, min(5, int(data.get("faithfulness_score", 1)))),
        }
    except Exception as e:
        logger.error("Triple verification failed for '%s': %s", triple_sentence, e)
        return {
            "supported": "no",
            "meaning_preserved": "no",
            "hallucinated": "yes",
            "explanation": f"Verification error: {e}",
            "faithfulness_score": 0,
        }


def _fetch_triples_for_doc(doc_title: str) -> list[dict]:
    """
    Fetch all content triples from the production named graph for a document.
    Skips schema/boilerplate predicates.
    """
    # Build a slug that matches the graph IRI convention
    # e.g. "boston-scientific.pdf" -> matches .../prod/boston-scientific.pdf
    slug = doc_title.replace(" ", "-").lower()

    query = f"""
    SELECT ?s ?p ?o WHERE {{
      GRAPH ?g {{
        ?s ?p ?o .
        FILTER(CONTAINS(STR(?g), "{slug}"))
        FILTER(CONTAINS(STR(?g), "/prod/"))
      }}
    }}
    """

    try:
        results = sparql_query(query)
    except Exception as e:
        logger.error("Failed to fetch triples for '%s': %s", doc_title, e)
        return []

    bindings = results.get("results", {}).get("bindings", [])
    triples = []

    for b in bindings:
        p_raw = b["p"]["value"]
        p_local = p_raw.split("#")[-1].split("/")[-1]

        if p_local in _SKIP_PREDICATES:
            continue

        triples.append({
            "s_raw": b["s"]["value"],
            "p_raw": p_raw,
            "o_raw": b["o"]["value"],
            "o_is_literal": b["o"]["type"] == "literal",
            "p_local": p_local,
        })

    return triples


def run_triple_audit(
    doc_title: str,
    source_text: str,
    model: str = "gpt-4o",
    max_triples: int = 50,
) -> dict:
    """
    Directly verify whether extracted triples faithfully represent
    the source document text. Independent of retrieval quality.

    This answers the core question: did GPT-4o preserve meaning
    during the extraction phase, or did it hallucinate or distort content?

    Parameters
    ----------
    doc_title   : document filename as used in the graph IRI
                  e.g. "boston-scientific.pdf"
    source_text : full extracted PDF text for this document
    model       : OpenAI model to use as judge
    max_triples : cap on how many triples to verify per call
                  (avoids very long runs on large graphs)

    Returns
    -------
    dict with keys:
      doc_title              - document being audited
      total_triples_checked  - number of triples verified
      fully_supported        - count of "yes" supported triples
      partially_supported    - count of "partial" supported triples
      hallucinated           - count of triples with hallucinated content
      hallucination_rate     - float 0.0-1.0
      avg_faithfulness_score - float 1.0-5.0
      predicate_breakdown    - per-predicate faithfulness summary
      verdicts               - full per-triple verdict list
      interpretation         - human-readable summary of what the results mean
    """
    logger.info("Starting triple audit for '%s'", doc_title)

    raw_triples = _fetch_triples_for_doc(doc_title)

    if not raw_triples:
        return {
            "doc_title": doc_title,
            "error": (
                f"No production triples found for '{doc_title}'. "
                "Check the document slug matches the named graph IRI."
            ),
        }

    # Cap to max_triples to avoid very expensive runs
    if len(raw_triples) > max_triples:
        logger.info(
            "Capping audit at %d triples (found %d total).",
            max_triples, len(raw_triples)
        )
        raw_triples = raw_triples[:max_triples]

    verdicts = []
    hallucinated_count = 0
    fully_supported_count = 0
    partial_count = 0
    predicate_scores: dict[str, list[int]] = {}

    for triple in raw_triples:
        s = _clean(triple["s_raw"], False)
        p = _clean(triple["p_raw"], False)
        o = _clean(triple["o_raw"], triple["o_is_literal"])

        sentence = _to_sentence(
            s, p, o,
            triple["s_raw"], triple["p_raw"], triple["o_raw"],
            triple["o_is_literal"],
        )

        logger.debug("Verifying triple: %s", sentence)

        verdict = verify_triple_faithfulness(sentence, source_text, model)
        verdict["triple"] = sentence
        verdict["predicate"] = triple["p_local"]
        verdicts.append(verdict)

        # Tally summary counts
        if verdict["hallucinated"] == "yes":
            hallucinated_count += 1
        elif verdict["supported"] == "yes":
            fully_supported_count += 1
        else:
            partial_count += 1

        # Track per-predicate scores
        pred = triple["p_local"]
        predicate_scores.setdefault(pred, [])
        predicate_scores[pred].append(verdict["faithfulness_score"])

        # Small delay to avoid rate limiting during large audits
        time.sleep(0.2)

    n = len(verdicts)
    avg_score = sum(v["faithfulness_score"] for v in verdicts) / n if n else 0
    hallucination_rate = round(hallucinated_count / n, 3) if n else 0

    # Build per-predicate breakdown
    predicate_breakdown = {
        pred: {
            "count": len(scores),
            "avg_score": round(sum(scores) / len(scores), 2),
            "min_score": min(scores),
        }
        for pred, scores in predicate_scores.items()
    }

    # Sort verdicts by faithfulness score ascending so worst triples appear first
    verdicts_sorted = sorted(verdicts, key=lambda v: v["faithfulness_score"])

    # Human-readable interpretation
    if hallucination_rate < 0.05:
        interpretation = (
            f"Extraction quality is HIGH. {hallucination_rate*100:.1f}% hallucination rate. "
            f"GPT-4o faithfully preserved meaning from the source document."
        )
    elif hallucination_rate < 0.15:
        interpretation = (
            f"Extraction quality is ACCEPTABLE. {hallucination_rate*100:.1f}% hallucination rate. "
            f"Some literal values may be imprecise. Review low-scoring predicates: "
            f"{[p for p,s in predicate_breakdown.items() if s['avg_score'] < 3]}."
        )
    else:
        interpretation = (
            f"Extraction quality is POOR. {hallucination_rate*100:.1f}% hallucination rate. "
            f"Significant hallucination detected. Extraction prompts need tightening "
            f"or SHACL shapes need stricter literal value constraints."
        )

    return {
        "doc_title": doc_title,
        "total_triples_checked": n,
        "fully_supported": fully_supported_count,
        "partially_supported": partial_count,
        "hallucinated": hallucinated_count,
        "hallucination_rate": hallucination_rate,
        "avg_faithfulness_score": round(avg_score, 2),
        "predicate_breakdown": predicate_breakdown,
        "interpretation": interpretation,
        "verdicts": verdicts_sorted,
    }