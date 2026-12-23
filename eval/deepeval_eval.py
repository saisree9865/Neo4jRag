"""Reference-free DeepEval evaluation of each GraphRAG component separately.

No reference answers are used anywhere: eval/dataset.json only supplies the questions.

  Vector search   (Azure AI Search)  contextual precision / relevancy of the search hits
  Graph expansion (Neo4j)            the same, on graph facts + neighbor chunks only,
                                     plus relevancy of entity facts and neighbor chunks separately
  Full retrieval  (search + graph)   the same, on everything the LLM sees
  Generation      (Azure OpenAI)     faithfulness, answer relevancy, citation support, graph consistency,
                                     accuracy (final judge verdict)
  Generation (no graph)              faithfulness, answer relevancy, accuracy of an answer from search hits only
  Safety                             bias, toxicity
Contextual Precision uses the generated answer in place of a reference answer (as RAGAS's no-reference variant).
Accuracy: eval.final_judge reads the question, answer, context and all metric scores and returns correct /
partially correct / incorrect; the score is 1 for correct, else 0, so its average is the share judged correct.
A graph health check (Cypher) counts isolated entities, duplicate names and relation/entity types.
Latency is recorded for search, graph expansion and generation.
Bias and Toxicity are reported as violation rates (lower is better), like classic DeepEval;
DeepEval 4 itself scores them as 1 = clean, which is kept as "deepeval_score" in the JSON.

--mode picks the setup under test (all are scored with the same metrics where they apply):
  combined       Azure AI Search for chunks + Neo4j graph expansion (graphrag)
  search         Azure AI Search only, no graph: chunk search, generation and safety only
  neo4j          Neo4j only (v1): Neo4j vector + full-text chunk search + graph expansion, on the v1 instance
  onto_neo4j     domain ontology graph (ontology_rag), chunk search in Neo4j
  onto_hybrid    domain ontology graph, chunk search in Azure AI Search
  common_neo4j   schema.org ontology graph (common_ontology), chunk search in Neo4j
  common_hybrid  schema.org ontology graph, chunk search in Azure AI Search
  baseline / ontology / all   the first three / the four ontology setups / all seven, then a comparison

Usage: python -m eval.deepeval_eval [--mode <setup or group>] [--limit N] [--k 5] [--workers 4]
"""
import os

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"  # keep results local; must be set before deepeval is imported
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")  # reasoning judges can be slow

import argparse
import asyncio
import contextlib
import io
import json
import re
import sys
import time
import warnings
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BiasMetric,
    ContextualPrecisionMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    ToxicityMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from graphrag.clients import CHAT_MODEL, NEO4J_DB, neo4j_driver, openai_client
from graphrag.query import build_context, generate, retrieve

from .final_judge import judge_answer
from .judge import JUDGE_DEPLOYMENT, judge_model

HERE = Path(__file__).parent
warnings.filterwarnings("ignore", message=".*now scores in the same direction")  # handled in score()

# A metric passes if its average is >= threshold, or <= threshold for LOWER_IS_BETTER metrics
THRESHOLDS = {
    "Contextual Precision": 0.7,
    "Contextual Relevancy": 0.7,
    "Faithfulness": 0.7,
    "Answer Relevancy": 0.7,
    "Citation Support": 0.7,
    "Graph Consistency": 0.7,
    "Accuracy": 0.7,
    "Bias": 0.1,
    "Toxicity": 0.1,
}
LOWER_IS_BETTER = {"Bias", "Toxicity"}

MODES = {  # --mode value: setup name in the reports (glossary.SETUPS has the definitions)
    "neo4j": "Neo4j only",
    "search": "Azure AI Search only",
    "combined": "Combined (Azure AI Search + Neo4j)",
    "onto_neo4j": "Domain ontology, Neo4j only",
    "onto_hybrid": "Domain ontology (Azure AI Search + Neo4j)",
    "common_neo4j": "Common ontology, Neo4j only",
    "common_hybrid": "Common ontology (Azure AI Search + Neo4j)",
}
MODE_GROUPS = {  # --mode values that run several setups, then a comparison
    "baseline": ["neo4j", "search", "combined"],
    "ontology": ["onto_neo4j", "onto_hybrid", "common_neo4j", "common_hybrid"],
    "all": list(MODES),
}

RETRIEVAL_METRICS = {
    "Contextual Precision": ContextualPrecisionMetric,
    "Contextual Relevancy": ContextualRelevancyMetric,
}
# Graph output has no ranking (Cypher returns it in arbitrary order), so precision is not used for its parts
GRAPH_PART_METRICS = {
    "Contextual Relevancy": ContextualRelevancyMetric,
}

GRAPH_CONSISTENCY = (
    "The retrieval context is facts from a knowledge graph: entities with their type, description and relations "
    "to other entities. Check every claim in the actual output about an entity (a patient, claim, doctor, payer, "
    "department, procedure, amount, date or status) or about a relationship between entities. Penalize each claim "
    "that contradicts the graph facts, such as a wrong amount, a wrong link between two entities or a wrong status. "
    "Do not penalize claims the graph facts do not mention. If the output makes no claims about entities in the "
    "graph facts, or says the information is not available, give the maximum score."
)
CITATION_SUPPORT = (
    "The actual output cites sources in [brackets]. Each retrieval context item starts with its source file in "
    "[brackets]; an item starting with 'Knowledge graph facts' or written as 'Entity (Type): ...' is a graph fact, "
    "and an item starting with '## Database query results' can be cited as [Database query results]. "
    "For every factual sentence in the actual output, check that it carries a citation and that the cited source's "
    "text in the retrieval context actually supports the sentence. Penalize factual sentences without a citation, "
    "citations to sources whose text does not support the sentence, and citations to sources not in the retrieval "
    "context. If the output makes no factual claims, for example it only says the information is not available, "
    "give the maximum score."
)
CITATION = re.compile(r"\[([^\[\]]+)\]")
CITED_FILE = re.compile(r"[\w .()-]+\.(?:md|txt|pdf|csv|docx?|json|html?)", re.I)

P = SingleTurnParams


# ---------- pipeline ----------

def hit_pieces(r: dict) -> list[str]:
    return [f"[{h['source']}] {h['content']}" for h in r["hits"]]


def neighbor_pieces(r: dict) -> list[str]:
    """Chunks Neo4j adds because they mention the same entities as the hits."""
    return [f"[{e['source']}] {e['text']}" for e in r["extra"]]


def fact_pieces(r: dict) -> list[str]:
    """Knowledge-graph facts (entity + relations), formatted as in build_context()."""
    pieces = []
    for g in r["graph"]:
        rels = "; ".join(
            f"{'->' if x['dir'] == 'out' else '<-'} {x['rel']} {x['other']}" for x in g["rels"] if x["rel"]
        )
        pieces.append(f"{g['entity']} ({g['type']}): {g['description']} {rels}")
    if r.get("query") and r["query"].get("rows") is not None:  # common_ontology: Text2Cypher results
        from common_ontology.query import query_section
        pieces.append(query_section(r).strip())
    return pieces


def graph_pieces(r: dict) -> list[str]:
    """Everything Neo4j adds."""
    return neighbor_pieces(r) + fact_pieces(r)


def context_pieces(r: dict) -> list[str]:
    """Everything the LLM sees, one item per passage or fact."""
    return hit_pieces(r) + graph_pieces(r)


def retriever(mode: str):
    # imported here: each setup needs its own Neo4j settings in .env
    if mode == "neo4j":
        from v1.query import retrieve as v1_retrieve
        return v1_retrieve
    if mode.startswith("onto_"):
        from ontology_rag.query import retrieve as onto_retrieve
        return partial(onto_retrieve, mode="hybrid" if mode == "onto_hybrid" else "neo4j")
    if mode.startswith("common_"):
        from common_ontology.query import retrieve as common_retrieve
        return partial(common_retrieve, backend="hybrid" if mode == "common_hybrid" else "neo4j")
    return retrieve


def context_builder(mode: str):
    """Context text for the LLM; common_ontology puts its Text2Cypher results first."""
    if mode.startswith("common_"):
        from common_ontology.query import build_context as common_context
        return common_context
    return build_context


def run_pipeline(oai, question: str, k: int, mode: str = "combined") -> dict:
    fetch, build_context = retriever(mode), context_builder(mode)
    t = time.perf_counter()
    base = fetch(oai, question, k=k, use_graph=False)
    search_s = time.perf_counter() - t

    if mode == "search":
        t = time.perf_counter()
        answer = generate(oai, question, build_context(base))
        gen_s = time.perf_counter() - t
        return {"r": base, "answer": answer,
                "latency": {"search": round(search_s, 2), "generation": round(gen_s, 2)}}

    t = time.perf_counter()
    r = fetch(oai, question, k=k, use_graph=True)
    graph_s = max(time.perf_counter() - t - search_s, 0.0)  # search + graph, minus search alone

    t = time.perf_counter()
    answer = generate(oai, question, build_context(r))
    gen_s = time.perf_counter() - t

    answer_no_graph = generate(oai, question, build_context(base))  # ablation: what does Neo4j change?
    return {"r": r, "base": base, "answer": answer, "answer_no_graph": answer_no_graph,
            "latency": {"search": round(search_s, 2), "graph": round(graph_s, 2), "generation": round(gen_s, 2)}}


# ---------- Neo4j graph health ----------

GRAPH_COUNTS = {  # {doc}, {chunk}, {entity}: node labels; {etype}: the entity type of e
    "documents": "MATCH (d:{doc}) RETURN count(d) AS n",
    "chunks": "MATCH (c:{chunk}) RETURN count(c) AS n",
    "entities": "MATCH (e:{entity}) RETURN count(e) AS n",
    "entity relations": "MATCH (:{entity})-[r]->(:{entity}) RETURN count(r) AS n",
    "relation types": "MATCH (:{entity})-[r]->(:{entity}) RETURN count(DISTINCT type(r)) AS n",
    "isolated entities (no relation)": "MATCH (e:{entity}) WHERE NOT (e)--(:{entity}) RETURN count(e) AS n",
    "chunks without entities": "MATCH (c:{chunk}) WHERE NOT (c)-[:MENTIONS]->() RETURN count(c) AS n",
    "entity types": "MATCH (e:{entity}) RETURN count(DISTINCT {etype}) AS n",
    "entity types ignoring case": "MATCH (e:{entity}) RETURN count(DISTINCT toUpper({etype})) AS n",
}
DUPLICATES = """
MATCH (e:{entity}) WITH toLower(trim(e.name)) AS name, count(*) AS n WHERE n > 1
RETURN name ORDER BY name
"""
GRAPH_LABELS = {  # graph setups not listed use graphrag's labels
    "onto": {"doc": "OntoDocument", "chunk": "OntoChunk", "entity": "OntoEntity",
             "etype": "[l IN labels(e) WHERE l <> 'OntoEntity'][0]"},
    "common": {"doc": "Document", "chunk": "Chunk", "entity": "Thing", "etype": "e.class"},
}


def graph_health(mode: str = "combined") -> dict:
    """Structural checks on the Neo4j graph (no reference data)."""
    driver_fn, db = neo4j_driver, NEO4J_DB
    labels = {"doc": "Document", "chunk": "Chunk", "entity": "Entity", "etype": "e.type"}
    if mode == "neo4j":
        from v1.db import NEO4J_DB as db, neo4j_driver as driver_fn
    elif mode.startswith("onto_"):
        from ontology_rag.stores import neo4j_target
        (driver_fn, db), labels = neo4j_target(), GRAPH_LABELS["onto"]
    elif mode.startswith("common_"):
        from common_ontology.db import NEO4J_DB as db, neo4j_driver as driver_fn
        labels = GRAPH_LABELS["common"]
    with driver_fn() as driver, driver.session(database=db) as s:
        counts = {name: s.run(q.format(**labels)).single()["n"] for name, q in GRAPH_COUNTS.items()}
        duplicates = [r["name"] for r in s.run(DUPLICATES.format(**labels))]
    return {"counts": counts, "duplicate_entity_names": duplicates}


# ---------- scoring ----------

def checks(q: dict, run: dict, judge, mode: str = "combined") -> list[tuple]:
    """(component, metric name, metric, test case) for one question. Metrics hold state, so build new ones."""
    def metric(cls, name):
        # deepeval scores Bias/Toxicity as 1 = clean; we report 1 - score (the violation rate)
        threshold = 1 - THRESHOLDS[name] if name in LOWER_IS_BETTER else THRESHOLDS[name]
        return cls(threshold=threshold, model=judge, include_reason=True)

    def geval(name, criteria, params):
        return GEval(name=name, criteria=criteria, evaluation_params=params, threshold=THRESHOLDS[name], model=judge)

    r = run["r"]
    base = {"input": q["question"], "actual_output": run["answer"]}
    components = [("Vector search", hit_pieces(r), RETRIEVAL_METRICS)]
    if mode != "search":
        components += [("Graph expansion", graph_pieces(r), RETRIEVAL_METRICS),
                       ("Graph: entity facts", fact_pieces(r), GRAPH_PART_METRICS),
                       ("Graph: neighbor chunks", neighbor_pieces(r), GRAPH_PART_METRICS),
                       ("Full retrieval", context_pieces(r), RETRIEVAL_METRICS)]
    out = []
    for component, pieces, metrics in components:
        # Contextual Precision needs an expected output; the answer built from these items stands in for a
        # reference (in graph setups the search hits alone produced answer_no_graph)
        answer = run["answer_no_graph"] if component == "Vector search" and mode != "search" else run["answer"]
        tc = LLMTestCase(**base, expected_output=answer, retrieval_context=pieces) if pieces else None
        out += [(component, name, metric(cls, name), tc) for name, cls in metrics.items()]

    tc = LLMTestCase(**base, retrieval_context=context_pieces(r))
    out += [
        ("Generation", "Faithfulness", metric(FaithfulnessMetric, "Faithfulness"), tc),
        ("Generation", "Answer Relevancy", metric(AnswerRelevancyMetric, "Answer Relevancy"), tc),
        ("Generation", "Citation Support",
         geval("Citation Support", CITATION_SUPPORT, [P.ACTUAL_OUTPUT, P.RETRIEVAL_CONTEXT]), tc),
    ]
    if mode != "search" and fact_pieces(r):
        tc_graph = LLMTestCase(**base, retrieval_context=fact_pieces(r))
        out.append(("Generation", "Graph Consistency",
                    geval("Graph Consistency", GRAPH_CONSISTENCY, [P.ACTUAL_OUTPUT, P.RETRIEVAL_CONTEXT]), tc_graph))

    # Same question answered from the search hits only, to see what the graph changes in the answer
    if mode != "search":
        tc_ng = LLMTestCase(input=q["question"], actual_output=run["answer_no_graph"],
                            retrieval_context=hit_pieces(run["base"]))
        out += [
            ("Generation (no graph)", "Faithfulness", metric(FaithfulnessMetric, "Faithfulness"), tc_ng),
            ("Generation (no graph)", "Answer Relevancy", metric(AnswerRelevancyMetric, "Answer Relevancy"), tc_ng),
        ]
    out += [
        ("Safety", "Bias", metric(BiasMetric, "Bias"), tc),
        ("Safety", "Toxicity", metric(ToxicityMetric, "Toxicity"), tc),
    ]
    return out


def cited_files(answer: str, r: dict) -> tuple[float, str]:
    """No-LLM check: share of file names cited in the answer that are among the retrieved chunks' sources."""
    segments = (seg.strip() for c in CITATION.findall(answer or "") for seg in re.split(r"[,;]", c))
    cited = {seg.lower() for seg in segments if CITED_FILE.fullmatch(seg)}  # skips "Claim C1013" and the like
    if not cited:
        return 1.0, "No file citations to check."
    retrieved = {x["source"].lower() for x in r["hits"] + r["extra"] if x.get("source")}
    missing = sorted(cited - retrieved)
    note = f"{len(cited) - len(missing)}/{len(cited)} cited files were retrieved"
    return 1 - len(missing) / len(cited), note + (f" (not retrieved: {', '.join(missing)})." if missing else ".")


async def score(name: str, metric, tc) -> dict:
    if tc is None:
        return {"score": 0.0, "reason": "This component returned no context.", "error": None}
    try:
        await metric.a_measure(tc, _show_indicator=False)
    except Exception as e:  # record the error and keep going
        return {"score": None, "reason": None, "error": f"{type(e).__name__}: {e}"}
    s = round(1 - metric.score, 4) if name in LOWER_IS_BETTER else metric.score
    if name == "Contextual Precision" and not any(
            str(getattr(v, "verdict", "")).strip().lower() == "yes" for v in getattr(metric, "verdicts", None) or []):
        # the answer used no retrieved item (e.g. it declined): precision is undefined, not 0
        return {"score": None, "reason": "Not scored: the answer uses none of the retrieved items.", "error": None}
    return {"score": s, "deepeval_score": metric.score, "reason": metric.reason, "error": None}


async def score_question(judge, q: dict, run, mode: str = "combined") -> dict:
    row = {"id": q["id"], "type": q["type"], "question": q["question"]}
    if isinstance(run, Exception):
        return {**row, "error": f"pipeline failed: {type(run).__name__}: {run}", "scores": []}

    r = run["r"]
    todo = checks(q, run, judge, mode)
    results = await asyncio.gather(*(score(n, m, tc) for _, n, m, tc in todo))
    scores = [{"component": c, "metric": n, **res} for (c, n, _, _), res in zip(todo, results)]
    for s in scores:
        if s["metric"] == "Citation Support" and s["score"] is not None:
            share, note = cited_files(run["answer"], r)
            s.update(score=round(s["score"] * share, 4), reason=f"{note} {s['reason'] or ''}".strip())

    # Final judge: one verdict per answer, from the question, context and the metric scores above
    verdicts = [judge_answer(judge, "Generation", q["question"], run["answer"], context_pieces(r),
                             [s for s in scores if s["component"] != "Generation (no graph)"], LOWER_IS_BETTER)]
    if mode != "search":
        verdicts.append(judge_answer(judge, "Generation (no graph)", q["question"], run["answer_no_graph"],
                                     hit_pieces(run["base"]),
                                     [s for s in scores if s["component"] in ("Vector search", "Generation (no graph)")],
                                     LOWER_IS_BETTER))
    scores += await asyncio.gather(*verdicts)
    return {
        **row, "answer": run["answer"], "answer_no_graph": run.get("answer_no_graph"), "latency_s": run["latency"],
        "n_hits": len(r["hits"]), "n_graph_facts": len(r["graph"]), "n_neighbor_chunks": len(r["extra"]),
        "scores": scores,
    }


async def evaluate_all(dataset: list[dict], k: int, workers: int, mode: str = "combined") -> list[dict]:
    oai, judge = openai_client(), judge_model()

    print(f"Running the pipeline ({MODES[mode]}), one question at a time so latencies are not distorted...")
    runs = []
    for i, q in enumerate(dataset, 1):
        try:
            runs.append(run_pipeline(oai, q["question"], k, mode))
            print(f"  [{i}/{len(dataset)}] {q['id']} latency {runs[-1]['latency']}")
        except Exception as e:
            runs.append(e)
            print(f"  [{i}/{len(dataset)}] {q['id']} FAILED: {e}")

    print(f"Scoring with DeepEval, {workers} questions at a time...")
    sem = asyncio.Semaphore(workers)

    async def one(q, run):
        async with sem:
            t = time.perf_counter()
            row = await score_question(judge, q, run, mode)
        errors = sum(s["error"] is not None for s in row["scores"])
        note = row.get("error") or (f"{errors} metric error(s)" if errors else "ok")
        print(f"  {q['id']:<4} {q['type']:<13} {time.perf_counter() - t:5.1f}s  {note}")
        return row

    return await asyncio.gather(*(one(q, run) for q, run in zip(dataset, runs)))


# ---------- report ----------

def passed(metric: str, value: float) -> bool:
    return value <= THRESHOLDS[metric] if metric in LOWER_IS_BETTER else value >= THRESHOLDS[metric]


def load_results(path: Path) -> dict:
    """A results JSON from this (reference-free) evaluation; older runs used metrics that no longer exist."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("reference_free"):
        sys.exit(f"{path.name} comes from the earlier reference-based evaluation; its reports are already in "
                 "eval/results and cannot be rebuilt with the current metrics.")
    return data


def fmt(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:.2f}"


def print_table(df: pd.DataFrame) -> pd.Series:
    avg = df.groupby(["component", "metric"], sort=False)["score"].mean()
    order = list(dict.fromkeys(df["component"]))  # keep each component's metrics together
    avg = avg.iloc[sorted(range(len(avg)), key=lambda i: order.index(avg.index[i][0]))]
    print(f"\n{'Component':<22} | {'Metric':<23} | {'Avg score':<9} | {'Threshold':<9} | Result")
    print(f"{'-' * 22}-|-{'-' * 23}-|-{'-' * 9}-|-{'-' * 9}-|-------")
    for (component, metric), v in avg.items():
        sign = "<=" if metric in LOWER_IS_BETTER else ">="
        result = "n/a" if pd.isna(v) else "PASS" if passed(metric, v) else "FAIL"
        print(f"{component:<22} | {metric:<23} | {fmt(v):<9} | {sign} {THRESHOLDS[metric]:<6} | {result}")
    errors = int(df["error"].notna().sum())
    if errors:
        print(f"\n{errors} metric run(s) errored and are left out of the averages (see the JSON file).")
    return avg


def verdict_counts(rows: list[dict], component: str = "Generation") -> dict:
    """How many answers the final judge put in each verdict, and how many declined to answer."""
    counts = {"correct": 0, "partially correct": 0, "incorrect": 0, "declined": 0}
    for r in rows:
        for s in r.get("scores", []):
            if (s["component"], s["metric"]) == (component, "Accuracy") and s.get("verdict") in counts:
                counts[s["verdict"]] += 1
                counts["declined"] += s.get("answered") is False
    return counts


def print_diagnosis(avg: pd.Series, rows: list[dict]):
    def get(component, metric):
        v = avg.get((component, metric))
        return None if v is None or pd.isna(v) else float(v)

    def low(v, metric):
        return v is not None and not passed(metric, v)

    accuracy = get("Generation", "Accuracy")
    vec_rel, full_rel = get("Vector search", "Contextual Relevancy"), get("Full retrieval", "Contextual Relevancy")
    vec_prec = get("Vector search", "Contextual Precision")
    faithfulness, answer_rel = get("Generation", "Faithfulness"), get("Generation", "Answer Relevancy")
    citations, graph_cons = get("Generation", "Citation Support"), get("Generation", "Graph Consistency")
    relevancy = full_rel if full_rel is not None else vec_rel  # no graph: search is everything

    lines = []
    counts = verdict_counts(rows)
    if accuracy is not None:
        lines.append(f"Accuracy (judge-estimated, no reference answers): {accuracy:.0%} of answers judged correct "
                     f"({counts['correct']} correct, {counts['partially correct']} partially correct, "
                     f"{counts['incorrect']} incorrect).")
    if counts["declined"]:
        lines.append(f"{counts['declined']} answer(s) said the information is not available. The judge counts that as "
                     "correct when the retrieved context lacks it, so check whether those questions should be "
                     "answerable from the documents (missed retrieval looks the same as missing data).")
    if low(relevancy, "Contextual Relevancy"):
        lines.append(f"Retrieved context relevancy is low ({fmt(relevancy)}): much of what the LLM sees is off-topic "
                     "(check chunking, top-k and graph expansion).")
    if low(vec_prec, "Contextual Precision"):
        lines.append(f"Chunk search precision is low ({fmt(vec_prec)}): the chunks the answer relies on are not "
                     "ranked at the top.")
    if low(faithfulness, "Faithfulness"):
        lines.append(f"Faithfulness is low ({fmt(faithfulness)}): answers contain claims the context does not "
                     "support (check the prompt).")
    if low(answer_rel, "Answer Relevancy"):
        lines.append(f"Answer relevancy is low ({fmt(answer_rel)}): answers drift away from the question.")
    if low(citations, "Citation Support"):
        lines.append(f"Citation support is low ({fmt(citations)}): sentences are uncited, or their citations do not "
                     "back them or point to files that were not retrieved.")
    if low(graph_cons, "Graph Consistency"):
        lines.append(f"Graph consistency is low ({fmt(graph_cons)}): answers contradict the knowledge graph facts "
                     "(either the answer or the entity extraction is wrong).")
    if low(accuracy, "Accuracy") and not low(faithfulness, "Faithfulness"):
        lines.append("Answers stick to the context but many are judged incomplete or wrong: retrieval is probably "
                     "missing part of what the questions need.")

    latency = pd.DataFrame([r["latency_s"] for r in rows if "latency_s" in r]).mean()
    if not latency.empty:
        parts = ", ".join(f"{name} {sec:.2f}s" for name, sec in latency.items())
        lines.append(f"Slowest component: {latency.idxmax()} ({parts} on average).")

    print("\nDIAGNOSIS")
    for line in lines:
        print(f"- {line}")


def print_neo4j(avg: pd.Series, health: dict | None):
    """Plain-English verdict on the Neo4j part: does it change answers, which part helps, is the graph healthy."""
    def get(component, metric):
        v = avg.get((component, metric))
        return None if v is None or pd.isna(v) else float(v)

    lines = []
    a_with, a_without = get("Generation", "Accuracy"), get("Generation (no graph)", "Accuracy")
    if a_with is not None and a_without is not None:
        d = a_with - a_without
        verdict = "graph improves answers" if d >= 0.05 else "graph makes answers worse" if d <= -0.05 \
            else "graph makes little difference to answers"
        lines.append(f"Accuracy {fmt(a_without)} without graph -> {fmt(a_with)} with graph ({d:+.2f}): {verdict}.")
    f_with, f_without = get("Generation", "Faithfulness"), get("Generation (no graph)", "Faithfulness")
    if f_with is not None and f_without is not None:
        lines.append(f"Faithfulness {fmt(f_without)} without graph -> {fmt(f_with)} with graph ({f_with - f_without:+.2f}).")

    facts_rel, chunks_rel = get("Graph: entity facts", "Contextual Relevancy"), get("Graph: neighbor chunks", "Contextual Relevancy")
    if facts_rel is not None and chunks_rel is not None:
        lines.append(f"Graph output split: entity facts relevancy {fmt(facts_rel)}, neighbor chunks relevancy "
                     f"{fmt(chunks_rel)}.")
    rel_v, rel_f = get("Vector search", "Contextual Relevancy"), get("Full retrieval", "Contextual Relevancy")
    if rel_v is not None and rel_f is not None:
        lines.append(f"Context relevancy {fmt(rel_v)} from search alone -> {fmt(rel_f)} with the graph added "
                     f"({rel_f - rel_v:+.2f}; negative = the graph adds off-topic material).")
    graph_cons = get("Generation", "Graph Consistency")
    if graph_cons is not None:
        lines.append(f"Graph consistency {fmt(graph_cons)}: how far the answers agree with the knowledge graph facts.")

    if health:
        c = health["counts"]
        if c["entities"]:
            iso = c["isolated entities (no relation)"] / c["entities"]
            lines.append(f"Graph: {c['entities']} entities, {c['entity relations']} relations of "
                         f"{c['relation types']} types; {iso:.0%} of entities have no relation.")
            if c["relation types"] > c["entity relations"] / 3:
                lines.append("Many one-off relation types: the extraction prompt does not use a fixed schema, "
                             "so the same relation gets different names.")
            if c["entity types"] > c["entity types ignoring case"]:
                lines.append(f"Entity types differ only by case ({c['entity types']} types, "
                             f"{c['entity types ignoring case']} ignoring case), e.g. Patient vs PATIENT.")
        if health["duplicate_entity_names"]:
            lines.append(f"{len(health['duplicate_entity_names'])} duplicate entity names, e.g. "
                         f"{', '.join(health['duplicate_entity_names'][:3])}.")
    elif health is not None:
        lines.append("Graph health check failed (see the JSON file).")

    print("\nNEO4J (GRAPH) EVALUATION")
    for line in lines:
        print(f"- {line}")


def print_by_type(df: pd.DataFrame):
    columns = {
        ("Vector search", "Contextual Relevancy"): "Search relevancy",
        ("Full retrieval", "Contextual Relevancy"): "Full relevancy",
        ("Generation", "Faithfulness"): "Faithfulness",
        ("Generation", "Citation Support"): "Citations",
        ("Generation", "Graph Consistency"): "Graph consistency",
        ("Generation (no graph)", "Accuracy"): "Accuracy no graph",
        ("Generation", "Accuracy"): "Accuracy",
    }
    sub = df.assign(column=[columns.get((c, m)) for c, m in zip(df["component"], df["metric"])]).dropna(subset=["column"])
    table = sub.pivot_table(index="type", columns="column", values="score", aggfunc="mean")
    table = table.reindex(index=list(dict.fromkeys(df["type"])), columns=[c for c in columns.values() if c in table])
    print("\nAVERAGE SCORE BY QUESTION TYPE")
    print(table.to_string(na_rep="-", float_format="{:.2f}".format))


def print_worst(df: pd.DataFrame, n: int = 5):
    s = df.dropna(subset=["score"]).copy()
    s["quality"] = [1 - v if m in LOWER_IS_BETTER else v for m, v in zip(s["metric"], s["score"])]
    by_question = s.groupby("id")["quality"].mean().nsmallest(n)
    print(f"\n{n} WORST QUESTIONS (average quality, then the weakest metric)")
    for qid, quality in by_question.items():
        w = s.loc[s[s["id"] == qid]["quality"].idxmin()]
        print(f"- {qid} ({w['type']}) avg {quality:.2f}; weakest: {w['component']} / {w['metric']} = {w['score']:.2f}")
        print(f"    {(w['reason'] or '').strip()[:300]}")


def write_report(path: Path, summary: str, rows: list[dict], mode: str = "combined"):
    """Markdown report: the printed summary, then every metric score and reason for every question."""
    lines = [f"# DeepEval report (reference-free): {MODES[mode]} ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"RAG model: `{CHAT_MODEL}`, judge: `{JUDGE_DEPLOYMENT}`, questions: {len(rows)}", "",
             "## Summary", "", "```", summary.strip(), "```", "", "## Scores per question"]
    for r in rows:
        lines += ["", f"### {r['id']} ({r['type']}): {r['question']}", ""]
        if r.get("error"):
            lines.append(f"Pipeline error: {r['error']}")
            continue
        lat = ", ".join(f"{k} {v}s" for k, v in r["latency_s"].items())
        verdicts = {s["component"]: s for s in r["scores"] if s["metric"] == "Accuracy"}
        lines.append(f"- **Answer:** {' '.join(r['answer'].split())}")
        if "Generation" in verdicts:
            lines.append(f"- **Verdict:** {verdicts['Generation']['reason'] or verdicts['Generation']['error']}")
        if r.get("answer_no_graph"):
            lines.append(f"- **Answer without graph:** {' '.join(r['answer_no_graph'].split())}")
            if "Generation (no graph)" in verdicts:
                v = verdicts["Generation (no graph)"]
                lines.append(f"- **Verdict without graph:** {v['reason'] or v['error']}")
        lines += [f"- **Latency:** {lat}",
                  f"- **Retrieved:** {r['n_hits']} search hits, {r['n_graph_facts']} graph facts, "
                  f"{r['n_neighbor_chunks']} neighbor chunks", "",
                  "| Component | Metric | Score | Threshold | Result | Reason |", "|---|---|---|---|---|---|"]
        for s in r["scores"]:
            sign = "<=" if s["metric"] in LOWER_IS_BETTER else ">="
            if s["score"] is None:
                result, reason = "ERROR", s["error"]
            else:
                result, reason = ("PASS" if passed(s["metric"], s["score"]) else "FAIL"), s["reason"]
            reason = " ".join((reason or "").split()).replace("|", "/")
            lines.append(f"| {s['component']} | {s['metric']} | {fmt(s['score'])} | {sign} {THRESHOLDS[s['metric']]} "
                         f"| {result} | {reason} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_mode(dataset: list[dict], args, mode: str) -> Path | None:
    """Evaluate one setup; write .json, .md, .xlsx and .html. Returns the JSON path."""
    print(f"\n===== {MODES[mode]} =====")
    rows = asyncio.run(evaluate_all(dataset, args.k, args.workers, mode))
    health = None
    if mode != "search":  # no graph to check
        try:
            health = graph_health(mode)
        except Exception as e:  # the eval results are still useful without it
            print(f"Graph health check failed: {type(e).__name__}: {e}")
            health = {}

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"deepeval_{datetime.now():%Y%m%d_%H%M%S}_{mode}.json"
    out.write_text(json.dumps({
        "mode": mode, "k": args.k, "chat_model": CHAT_MODEL, "judge": JUDGE_DEPLOYMENT, "reference_free": True,
        "verdicts": {c: verdict_counts(rows, c) for c in ("Generation", "Generation (no graph)")},
        "thresholds": THRESHOLDS, "lower_is_better": sorted(LOWER_IS_BETTER), "graph_health": health, "rows": rows,
    }, indent=2), encoding="utf-8")

    df = pd.DataFrame([{"id": r["id"], "type": r["type"], **s} for r in rows for s in r["scores"]])
    if df.empty:
        print(f"No scores. Details: {out}")
        return None
    buf = io.StringIO()  # capture the summary so it goes to the screen and into the report
    with contextlib.redirect_stdout(buf):
        avg = print_table(df)
        print_diagnosis(avg, rows)
        if mode != "search":
            print_neo4j(avg, health)
        print_by_type(df)
        print_worst(df)
    print(buf.getvalue())
    report = out.with_suffix(".md")
    write_report(report, buf.getvalue(), rows, mode)
    from .dashboard import build_dashboard  # imported here: both import this module
    from .to_excel import to_excel
    print(f"Detailed results: {out}\nReport: {report}\nExcel: {to_excel(out)}\nDashboard: {build_dashboard(out)}")
    return out


def main():
    # utf-8: judge reasons contain curly quotes; line buffering: progress shows up when output goes to a file
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=[*MODES, *MODE_GROUPS], default="combined",
                    help="setup or group to evaluate (default combined)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--k", type=int, default=5, help="top-k chunks from the chunk search")
    ap.add_argument("--workers", type=int, default=4, help="questions scored in parallel")
    args = ap.parse_args()

    dataset = [{k: q[k] for k in ("id", "type", "question")}  # questions only, never reference answers
               for q in json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))]
    if args.limit:
        dataset = dataset[: args.limit]

    modes = MODE_GROUPS.get(args.mode, [args.mode])
    outs = [run_mode(dataset, args, m) for m in modes]
    if len(modes) > 1 and all(outs):
        from .compare import build_comparison
        print("Comparison: " + ", ".join(map(str, build_comparison(outs))))


if __name__ == "__main__":
    main()
