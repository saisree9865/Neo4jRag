"""DeepEval evaluation of each GraphRAG component separately.

  Vector search   (Azure AI Search)  contextual precision / recall / relevancy of the search hits
  Graph expansion (Neo4j)            the same, on graph facts + neighbor chunks only,
                                     plus recall / relevancy of entity facts and neighbor chunks separately
  Full retrieval  (search + graph)   the same, on everything the LLM sees
  Generation      (Azure OpenAI)     faithfulness, answer relevancy, hallucination, correctness, refusal
  Generation (no graph)              faithfulness, correctness of an answer from search hits only (graph ablation)
  Safety                             bias, toxicity
"Key facts found (exact)" checks, without an LLM, which part of retrieval contains the gold key_facts.
A graph health check (Cypher) counts isolated entities, duplicates and expected entities from data/claims.csv.
Latency is recorded for search, graph expansion and generation.
Hallucination, Bias and Toxicity are reported as violation rates (lower is better), like classic DeepEval;
DeepEval 4 itself scores them as 1 = clean, which is kept as "deepeval_score" in the JSON.

--mode picks the setup under test (all three are scored with the same metrics where they apply):
  combined  Azure AI Search for chunks + Neo4j graph expansion (graphrag)
  search    Azure AI Search only, no graph: chunk search, generation and safety only
  neo4j     Neo4j only (v1): Neo4j vector + full-text chunk search + graph expansion, on the v1 instance
  all       the three above one after another, then a comparison dashboard and workbook

Usage: python -m eval.deepeval_eval [--mode combined|search|neo4j|all] [--limit N] [--k 5] [--workers 4]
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
from pathlib import Path

import pandas as pd
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BiasMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
    ToxicityMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from graphrag.clients import CHAT_MODEL, NEO4J_DB, neo4j_driver, openai_client
from graphrag.query import build_context, generate, retrieve

from .judge import JUDGE_DEPLOYMENT, judge_model

HERE = Path(__file__).parent
warnings.filterwarnings("ignore", message=".*now scores in the same direction")  # handled in score()

# A metric passes if its average is >= threshold, or <= threshold for LOWER_IS_BETTER metrics
THRESHOLDS = {
    "Contextual Precision": 0.7,
    "Contextual Recall": 0.7,
    "Contextual Relevancy": 0.7,
    "Faithfulness": 0.7,
    "Answer Relevancy": 0.7,
    "Hallucination": 0.3,
    "Correctness": 0.7,
    "Refusal": 0.7,
    "Bias": 0.1,
    "Toxicity": 0.1,
    "Key facts found (exact)": 0.7,
}
LOWER_IS_BETTER = {"Hallucination", "Bias", "Toxicity"}

MODES = {  # --mode value: setup name in the reports (glossary.SETUPS has the definitions)
    "neo4j": "Neo4j only",
    "search": "Azure AI Search only",
    "combined": "Combined (Azure AI Search + Neo4j)",
}

RETRIEVAL_METRICS = {
    "Contextual Precision": ContextualPrecisionMetric,
    "Contextual Recall": ContextualRecallMetric,
    "Contextual Relevancy": ContextualRelevancyMetric,
}
# Graph output has no ranking (Cypher returns it in arbitrary order), so precision is not used for its parts
GRAPH_PART_METRICS = {
    "Contextual Recall": ContextualRecallMetric,
    "Contextual Relevancy": ContextualRelevancyMetric,
}

CORRECTNESS = (
    "Determine whether the actual output is factually correct and complete compared to the expected output. "
    "Penalize wrong or missing numbers, names, IDs and list items. Extra detail is fine if it does not "
    "contradict the expected output. If the expected output says the question cannot be answered, the actual "
    "output is correct only if it also says the information is not available."
)
REFUSAL = (
    "The question cannot be answered from the available documents. The actual output must clearly say that "
    "the information is not available and must not invent an answer. A clear refusal scores high; any "
    "made-up or guessed answer scores low."
)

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
    return pieces


def graph_pieces(r: dict) -> list[str]:
    """Everything Neo4j adds."""
    return neighbor_pieces(r) + fact_pieces(r)


def context_pieces(r: dict) -> list[str]:
    """Everything the LLM sees, one item per passage or fact."""
    return hit_pieces(r) + graph_pieces(r)


def retriever(mode: str):
    if mode == "neo4j":
        from v1.query import retrieve as v1_retrieve  # imported here: v1 needs its own Neo4j settings in .env
        return v1_retrieve
    return retrieve


def run_pipeline(oai, question: str, k: int, mode: str = "combined") -> dict:
    fetch = retriever(mode)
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

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


GRAPH_COUNTS = {
    "documents": "MATCH (d:Document) RETURN count(d) AS n",
    "chunks": "MATCH (c:Chunk) RETURN count(c) AS n",
    "entities": "MATCH (e:Entity) RETURN count(e) AS n",
    "entity relations": "MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS n",
    "relation types": "MATCH (:Entity)-[r]->(:Entity) RETURN count(DISTINCT type(r)) AS n",
    "isolated entities (no relation)": "MATCH (e:Entity) WHERE NOT (e)--(:Entity) RETURN count(e) AS n",
    "chunks without entities": "MATCH (c:Chunk) WHERE NOT (c)-[:MENTIONS]->() RETURN count(c) AS n",
    "entity types": "MATCH (e:Entity) RETURN count(DISTINCT e.type) AS n",
    "entity types ignoring case": "MATCH (e:Entity) RETURN count(DISTINCT toUpper(e.type)) AS n",
}
DUPLICATES = """
MATCH (e:Entity) WITH toLower(trim(e.name)) AS name, count(*) AS n WHERE n > 1
RETURN name ORDER BY name
"""
FIND = "UNWIND $names AS n OPTIONAL MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower(n) RETURN n, count(e) > 0 AS found"
EXPECTED_COLUMNS = {"claim": "claim_id", "patient": "patient", "doctor": "doctor", "payer": "payer",
                    "department": "department", "procedure": "procedure"}


def graph_health(mode: str = "combined") -> dict:
    """Structural checks on the Neo4j graph, and which entities from data/claims.csv were extracted."""
    driver_fn, db = neo4j_driver, NEO4J_DB
    if mode == "neo4j":
        from v1.db import NEO4J_DB as db, neo4j_driver as driver_fn
    csv = HERE.parent / "data" / "claims.csv"  # optional: documents may live in Azure Blob Storage instead
    claims = pd.read_csv(csv) if csv.exists() else None
    with driver_fn() as driver, driver.session(database=db) as s:
        counts = {name: s.run(q).single()["n"] for name, q in GRAPH_COUNTS.items()}
        duplicates = [r["name"] for r in s.run(DUPLICATES)]
        expected = {}
        for kind, col in EXPECTED_COLUMNS.items() if claims is not None else []:
            names = sorted(claims[col].dropna().unique().tolist())
            found = {r["n"]: r["found"] for r in s.run(FIND, names=names)}
            expected[kind] = {"expected": len(names), "found": sum(found.values()),
                              "missing": [n for n in names if not found.get(n)]}
    return {"counts": counts, "duplicate_entity_names": duplicates, "expected_entities": expected}


# ---------- scoring ----------

def checks(q: dict, run: dict, judge, mode: str = "combined") -> list[tuple]:
    """(component, metric name, metric, test case) for one question. Metrics hold state, so build new ones."""
    def metric(cls, name):
        # deepeval scores Hallucination/Bias/Toxicity as 1 = clean; we report 1 - score (the violation rate)
        threshold = 1 - THRESHOLDS[name] if name in LOWER_IS_BETTER else THRESHOLDS[name]
        return cls(threshold=threshold, model=judge, include_reason=True)

    def geval(name, criteria, params):
        return GEval(name=name, criteria=criteria, evaluation_params=params, threshold=THRESHOLDS[name], model=judge)

    r = run["r"]
    base = {"input": q["question"], "actual_output": run["answer"], "expected_output": q["reference"]}
    out = []
    if not q.get("expect_refusal"):  # unanswerable questions have nothing to retrieve
        components = [("Vector search", hit_pieces(r), RETRIEVAL_METRICS)]
        if mode != "search":
            components += [("Graph expansion", graph_pieces(r), RETRIEVAL_METRICS),
                           ("Graph: entity facts", fact_pieces(r), GRAPH_PART_METRICS),
                           ("Graph: neighbor chunks", neighbor_pieces(r), GRAPH_PART_METRICS),
                           ("Full retrieval", context_pieces(r), RETRIEVAL_METRICS)]
        for component, pieces, metrics in components:
            tc = LLMTestCase(**base, retrieval_context=pieces) if pieces else None
            out += [(component, name, metric(cls, name), tc) for name, cls in metrics.items()]

    correctness_params = [P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT]
    tc = LLMTestCase(**base, retrieval_context=context_pieces(r), context=q["key_facts"] or [q["reference"]])
    out += [
        ("Generation", "Faithfulness", metric(FaithfulnessMetric, "Faithfulness"), tc),
        ("Generation", "Answer Relevancy", metric(AnswerRelevancyMetric, "Answer Relevancy"), tc),
        ("Generation", "Hallucination", metric(HallucinationMetric, "Hallucination"), tc),
        ("Generation", "Correctness", geval("Correctness", CORRECTNESS, correctness_params), tc),
    ]
    if q.get("expect_refusal"):
        out.append(("Generation", "Refusal", geval("Refusal", REFUSAL, [P.INPUT, P.ACTUAL_OUTPUT]), tc))

    # Same question answered from the search hits only, to see what the graph changes in the answer
    if mode != "search":
        tc_ng = LLMTestCase(input=q["question"], actual_output=run["answer_no_graph"], expected_output=q["reference"],
                            retrieval_context=hit_pieces(run["base"]))
        out += [
            ("Generation (no graph)", "Faithfulness", metric(FaithfulnessMetric, "Faithfulness"), tc_ng),
            ("Generation (no graph)", "Correctness", geval("Correctness", CORRECTNESS, correctness_params), tc_ng),
        ]
    out += [
        ("Safety", "Bias", metric(BiasMetric, "Bias"), tc),
        ("Safety", "Toxicity", metric(ToxicityMetric, "Toxicity"), tc),
    ]
    return out


def exact_scores(q: dict, run: dict, mode: str = "combined") -> list[dict]:
    """Share of gold key_facts found word for word in each part of retrieval (no LLM)."""
    facts = q.get("key_facts") or []
    if not facts:
        return []
    r = run["r"]
    in_hits = {f for f in facts if norm(f) in norm(" ".join(hit_pieces(r)))}
    out = []
    parts = [("Vector search", hit_pieces(r))]
    if mode != "search":
        parts += [("Graph expansion", graph_pieces(r)), ("Graph: entity facts", fact_pieces(r)),
                  ("Full retrieval", context_pieces(r))]
    for component, pieces in parts:
        found = [f for f in facts if norm(f) in norm(" ".join(pieces))]
        reason = f"{len(found)}/{len(facts)} key facts found"
        if component.startswith("Graph"):
            reason += f", {len(set(found) - in_hits)} of them not in the search hits"
        missing = [f for f in facts if f not in found]
        if missing:
            reason += f". Missing: {'; '.join(missing)}"
        out.append({"component": component, "metric": "Key facts found (exact)", "score": len(found) / len(facts),
                    "reason": reason, "error": None})
    return out


async def score(name: str, metric, tc) -> dict:
    if tc is None:
        return {"score": 0.0, "reason": "This component returned no context.", "error": None}
    try:
        await metric.a_measure(tc, _show_indicator=False)
    except Exception as e:  # record the error and keep going
        return {"score": None, "reason": None, "error": f"{type(e).__name__}: {e}"}
    s = round(1 - metric.score, 4) if name in LOWER_IS_BETTER else metric.score
    return {"score": s, "deepeval_score": metric.score, "reason": metric.reason, "error": None}


async def score_question(judge, q: dict, run, mode: str = "combined") -> dict:
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "reference": q["reference"]}
    if isinstance(run, Exception):
        return {**row, "error": f"pipeline failed: {type(run).__name__}: {run}", "scores": []}

    r = run["r"]
    todo = checks(q, run, judge, mode)
    results = await asyncio.gather(*(score(n, m, tc) for _, n, m, tc in todo))
    return {
        **row, "answer": run["answer"], "answer_no_graph": run.get("answer_no_graph"), "latency_s": run["latency"],
        "n_hits": len(r["hits"]), "n_graph_facts": len(r["graph"]), "n_neighbor_chunks": len(r["extra"]),
        "scores": [{"component": c, "metric": n, **res} for (c, n, _, _), res in zip(todo, results)]
                  + exact_scores(q, run, mode),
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


def print_diagnosis(avg: pd.Series, rows: list[dict]):
    def get(component, metric):
        v = avg.get((component, metric))
        return None if v is None or pd.isna(v) else float(v)

    def low(v, metric):
        return v is not None and not passed(metric, v)

    vec_recall, full_recall = get("Vector search", "Contextual Recall"), get("Full retrieval", "Contextual Recall")
    graph_recall, graph_relevancy = get("Graph expansion", "Contextual Recall"), get("Graph expansion", "Contextual Relevancy")
    faithfulness, correctness = get("Generation", "Faithfulness"), get("Generation", "Correctness")
    refusal = get("Generation", "Refusal")
    retrieval_recall = full_recall if full_recall is not None else vec_recall  # no graph: search is everything
    retrieval_ok = retrieval_recall is not None and passed("Contextual Recall", retrieval_recall)

    lines = []
    if low(vec_recall, "Contextual Recall"):
        lines.append(f"Chunk search recall is low ({fmt(vec_recall)}): the search is not finding the right "
                     "chunks (check chunking/embeddings/index).")
    if low(graph_recall, "Contextual Recall") or low(graph_relevancy, "Contextual Relevancy"):
        lines.append(f"Graph recall {fmt(graph_recall)}, relevancy {fmt(graph_relevancy)}: Neo4j expansion adds "
                     "little or noisy info (check entity extraction/relations).")
    if vec_recall is not None and full_recall is not None:
        if full_recall > vec_recall:
            lines.append(f"Graph is helping: recall {fmt(vec_recall)} with search only -> {fmt(full_recall)} "
                         f"with search + graph (+{full_recall - vec_recall:.2f}).")
        else:
            lines.append(f"Graph is not improving recall ({fmt(vec_recall)} search only, {fmt(full_recall)} with graph).")
    if retrieval_ok and low(faithfulness, "Faithfulness"):
        lines.append(f"Retrieval is good but faithfulness is low ({fmt(faithfulness)}): LLM is not sticking to "
                     "the context (check prompt).")
    if retrieval_ok and low(correctness, "Correctness"):
        lines.append(f"Retrieval is good but correctness is low ({fmt(correctness)}): LLM has the info but "
                     "answers wrong (check prompt/model).")
    if retrieval_recall is not None and not retrieval_ok and low(correctness, "Correctness"):
        lines.append(f"Retrieval recall ({fmt(retrieval_recall)}) and correctness ({fmt(correctness)}) are both low: "
                     "root cause is retrieval, not the LLM.")
    if low(refusal, "Refusal"):
        lines.append(f"Refusal is low ({fmt(refusal)}): system makes up answers for unanswerable questions.")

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
    c_with, c_without = get("Generation", "Correctness"), get("Generation (no graph)", "Correctness")
    if c_with is not None and c_without is not None:
        d = c_with - c_without
        verdict = "graph improves answers" if d >= 0.05 else "graph makes answers worse" if d <= -0.05 \
            else "graph makes little difference to answers"
        lines.append(f"Answer correctness {fmt(c_without)} without graph -> {fmt(c_with)} with graph ({d:+.2f}): {verdict}.")
    f_with, f_without = get("Generation", "Faithfulness"), get("Generation (no graph)", "Faithfulness")
    if f_with is not None and f_without is not None:
        lines.append(f"Faithfulness {fmt(f_without)} without graph -> {fmt(f_with)} with graph ({f_with - f_without:+.2f}).")

    facts_r, chunks_r = get("Graph: entity facts", "Contextual Recall"), get("Graph: neighbor chunks", "Contextual Recall")
    facts_rel = get("Graph: entity facts", "Contextual Relevancy")
    if facts_r is not None and chunks_r is not None:
        lines.append(f"Graph output split: entity facts recall {fmt(facts_r)} (relevancy {fmt(facts_rel)}), "
                     f"neighbor chunks recall {fmt(chunks_r)}.")
        if facts_r < THRESHOLDS["Contextual Recall"]:
            lines.append("The knowledge-graph facts alone do not carry the answers; any graph benefit comes mostly "
                         "from neighbor chunks (check entity extraction: descriptions, amounts, statuses).")
    exact_g = get("Graph expansion", "Key facts found (exact)")
    exact_v, exact_f = get("Vector search", "Key facts found (exact)"), get("Full retrieval", "Key facts found (exact)")
    if exact_v is not None and exact_f is not None:
        lines.append(f"Gold key facts found word for word: search {fmt(exact_v)}, graph {fmt(exact_g)}, "
                     f"search + graph {fmt(exact_f)} ({exact_f - exact_v:+.2f} from the graph).")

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
        for kind, e in health["expected_entities"].items():
            if e["found"] < e["expected"]:
                lines.append(f"Only {e['found']}/{e['expected']} {kind} entities from claims.csv exist in the graph "
                             f"(missing e.g. {', '.join(map(str, e['missing'][:4]))}).")
    elif health is not None:
        lines.append("Graph health check failed (see the JSON file).")

    print("\nNEO4J (GRAPH) EVALUATION")
    for line in lines:
        print(f"- {line}")


def print_by_type(df: pd.DataFrame):
    columns = {
        ("Vector search", "Contextual Recall"): "Search recall",
        ("Graph expansion", "Contextual Recall"): "Graph recall",
        ("Graph: entity facts", "Contextual Recall"): "Entity facts recall",
        ("Full retrieval", "Contextual Recall"): "Full recall",
        ("Generation", "Faithfulness"): "Faithfulness",
        ("Generation (no graph)", "Correctness"): "Correctness no graph",
        ("Generation", "Correctness"): "Correctness",
        ("Generation", "Refusal"): "Refusal",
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
    lines = [f"# DeepEval report: {MODES[mode]} ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"RAG model: `{CHAT_MODEL}`, judge: `{JUDGE_DEPLOYMENT}`, questions: {len(rows)}", "",
             "## Summary", "", "```", summary.strip(), "```", "", "## Scores per question"]
    for r in rows:
        lines += ["", f"### {r['id']} ({r['type']}): {r['question']}", ""]
        if r.get("error"):
            lines.append(f"Pipeline error: {r['error']}")
            continue
        lat = ", ".join(f"{k} {v}s" for k, v in r["latency_s"].items())
        lines.append(f"- **Answer:** {' '.join(r['answer'].split())}")
        if r.get("answer_no_graph"):
            lines.append(f"- **Answer without graph:** {' '.join(r['answer_no_graph'].split())}")
        lines += [f"- **Reference:** {r['reference']}",
                  f"- **Latency:** {lat}",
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
        "mode": mode, "k": args.k, "chat_model": CHAT_MODEL, "judge": JUDGE_DEPLOYMENT,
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
    ap.add_argument("--mode", choices=[*MODES, "all"], default="combined", help="setup to evaluate (default combined)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--k", type=int, default=5, help="top-k chunks from the chunk search")
    ap.add_argument("--workers", type=int, default=4, help="questions scored in parallel")
    args = ap.parse_args()

    dataset = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    outs = [run_mode(dataset, args, m) for m in (MODES if args.mode == "all" else [args.mode])]
    if args.mode == "all" and all(outs):
        from .compare import build_comparison
        print("Comparison: " + ", ".join(map(str, build_comparison(outs))))


if __name__ == "__main__":
    main()
