"""Evaluate retrieval and answer quality: vector-only baseline vs GraphRAG.

Metrics per question:
  context_recall  fraction of gold key_facts present in the retrieved context (deterministic)
  answer_match    fraction of must_include strings present in the answer (deterministic)
  correctness     LLM judge, 0-1, answer vs reference
  faithfulness    LLM judge, 0-1, answer claims supported by the retrieved context
  latency_s       end-to-end seconds (retrieve + generate)

Usage: python -m eval.run_eval [--k 5] [--limit N] [--workers 4]
"""
import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from graphrag.clients import CHAT_MODEL, openai_client
from graphrag.query import build_context, generate, retrieve

HERE = Path(__file__).parent
MODES = {"vector_only": False, "graphrag": True}

JUDGE_PROMPT = """You are a strict evaluator. Return JSON only:
{"correctness": number, "faithfulness": number, "reason": string}
- correctness (0 to 1): does the ANSWER agree with the REFERENCE? 1 = fully correct and complete,
  0.5 = partially correct or incomplete, 0 = wrong or missing. If the REFERENCE says the question cannot be
  answered, a correct answer states that the information is not available.
- faithfulness (0 to 1): fraction of claims in the ANSWER that are supported by the CONTEXT.
  1 = all supported. A refusal that says information is missing counts as 1."""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def judge(oai, q: dict, context: str, ans: str) -> dict:
    resp = oai.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"QUESTION: {q['question']}\nREFERENCE: {q['reference']}\n\n"
                                        f"CONTEXT:\n{context}\n\nANSWER:\n{ans}"},
        ],
    )
    try:
        d = json.loads(resp.choices[0].message.content)
        return {"correctness": float(d["correctness"]), "faithfulness": float(d["faithfulness"]), "reason": d.get("reason", "")}
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return {"correctness": 0.0, "faithfulness": 0.0, "reason": "judge returned invalid JSON"}


def run_one(oai, q: dict, mode: str, k: int) -> dict:
    t0 = time.time()
    r = retrieve(oai, q["question"], k=k, use_graph=MODES[mode])
    context = build_context(r)
    ans = generate(oai, q["question"], context)
    latency = time.time() - t0

    ctx_n, ans_n = norm(context), norm(ans)
    facts, must = q.get("key_facts", []), q.get("must_include", [])
    j = judge(oai, q, context, ans)
    return {
        "id": q["id"], "type": q["type"], "mode": mode, "question": q["question"],
        "answer": ans, "reference": q["reference"],
        "context_recall": sum(norm(f) in ctx_n for f in facts) / len(facts) if facts else None,
        "answer_match": sum(norm(m) in ans_n for m in must) / len(must) if must else None,
        "correctness": j["correctness"], "faithfulness": j["faithfulness"], "judge_reason": j["reason"],
        "latency_s": round(latency, 2),
        "n_hits": len(r["hits"]), "n_graph_facts": len(r["graph"]), "n_neighbor_chunks": len(r["extra"]),
    }


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return statistics.mean(vals) if vals else float("nan")


def fmt(v: float) -> str:
    return "n/a" if v != v else f"{v:.3f}"


def summarize(rows: list[dict]) -> str:
    A, B = "Azure AI Search only", "Azure AI Search + Neo4j"
    metrics = [
        ("Context recall (gold facts retrieved)", "context_recall"),
        ("Answer match (key words present)", "answer_match"),
        ("Correctness (judge)", "correctness"),
        ("Faithfulness (judge)", "faithfulness"),
        ("Latency, seconds (noisy)", "latency_s"),
    ]
    vec = [r for r in rows if r["mode"] == "vector_only"]
    gr = [r for r in rows if r["mode"] == "graphrag"]

    w = 40
    lines = [f"\n{'':<{w}} | {A:<22} | {B:<22}", f"{'-' * w}-|-{'-' * 22}-|-{'-' * 22}"]
    for label, key in metrics:
        lines.append(f"{label:<{w}} | {fmt(mean(vec, key)):<22} | {fmt(mean(gr, key)):<22}")

    lines += ["", "## By question type (correctness)", "",
              f"{'Type':<14} | {'Questions':<9} | {A:<22} | {B:<22}",
              f"{'-' * 14}-|-{'-' * 9}-|-{'-' * 22}-|-{'-' * 22}"]
    for t in dict.fromkeys(r["type"] for r in rows):
        v = [r for r in vec if r["type"] == t]
        g = [r for r in gr if r["type"] == t]
        lines.append(f"{t:<14} | {len(v):<9} | {fmt(mean(v, 'correctness')):<22} | {fmt(mean(g, 'correctness')):<22}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="top-k chunks from Azure AI Search")
    ap.add_argument("--limit", type=int, default=0, help="only first N questions")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dataset = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]
    oai = openai_client()

    jobs = [(q, m) for q in dataset for m in MODES]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda j: run_one(oai, j[0], j[1], args.k), jobs))

    print(summarize(rows))
    print("\nLowest-scoring graphrag answers:")
    for r in sorted((r for r in rows if r["mode"] == "graphrag"), key=lambda r: r["correctness"])[:3]:
        print(f"  {r['id']} correctness={r['correctness']} recall={r['context_recall']} - {r['judge_reason'][:150]}")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"k": args.k, "chat_model": CHAT_MODEL, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nDetailed results: {out}")


if __name__ == "__main__":
    main()
