"""Ask evaluation questions through the common-ontology graph with both backends and save readable results.

Writes common_ontology/results/<YYYY-MM-DD_HHMM>/
    summary.md            one table: every question x both setups (pass/fail, time, tokens, Cypher used)
    neo4j_only/qNN.md     per question: answer, expected answer, query + rows, chunks found, graph facts
    hybrid/qNN.md
    results.json          everything, for later evaluation

"Pass" here is the quick deterministic check from eval/dataset.json (must_include strings appear in the answer);
the full DeepEval scoring is a separate step.

Usage: python -m common_ontology.try_questions [--ids q1,q5,...] [--all] [--backend neo4j|hybrid|both] [--cypher]
  --cypher  also compute counts and totals with Text2Cypher (off by default: graph facts only)
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from neo4j import READ_ACCESS

from graphrag.clients import CHAT_MODEL, openai_client, search_client
from graphrag.query import generate

from .db import NEO4J_DB, neo4j_driver
from .query import BACKENDS, build_context, retrieve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).parent / "results"
DEFAULT_IDS = ["q1", "q2", "q5", "q9", "q14", "q20"]  # 2 single-hop, 2 aggregation, 1 multi-hop, 1 unanswerable
FOLDER = {"neo4j": "neo4j_only", "hybrid": "hybrid"}
REFUSAL = re.compile(r"not (found|contain|include|provide|available|mention)|cannot|can't|insufficient|no information", re.I)


class Meter:
    """Counts the tokens of every chat and embedding call made through one client."""

    def __init__(self, client):
        self.tokens = {"chat_input": 0, "chat_output": 0, "embedding": 0}
        chat_create, emb_create = client.chat.completions.create, client.embeddings.create

        def chat(*a, **kw):
            r = chat_create(*a, **kw)
            self.tokens["chat_input"] += r.usage.prompt_tokens
            self.tokens["chat_output"] += r.usage.completion_tokens
            return r

        def emb(*a, **kw):
            r = emb_create(*a, **kw)
            self.tokens["embedding"] += r.usage.prompt_tokens
            return r

        client.chat.completions.create, client.embeddings.create = chat, emb

    def snapshot(self) -> dict:
        return dict(self.tokens)


def check(q: dict, answer: str) -> str:
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    if q["must_include"]:
        missing = [m for m in q["must_include"] if norm(m) not in norm(answer) and norm(m).replace(",", "")
                   not in norm(answer).replace(",", "")]
        return "PASS" if not missing else "FAIL (missing " + ", ".join(f"'{m}'" for m in missing) + ")"
    if q["type"] == "unanswerable":
        return "PASS (refused)" if REFUSAL.search(answer) else "FAIL (did not refuse)"
    return "n/a"


def hybrid_id_check() -> str:
    """Are the Azure AI Search chunk ids present in this instance? The hybrid setup depends on it."""
    search_ids = {d["id"] for d in search_client().search(search_text="*", select=["id"], top=1000)}
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB, default_access_mode=READ_ACCESS) as s:
        graph_ids = {r["id"] for r in s.run("MATCH (c:Chunk) RETURN c.id AS id")}
    return (f"{len(search_ids & graph_ids)} of {len(search_ids)} Azure AI Search chunk ids exist in the "
            f"common-ontology instance ({len(graph_ids)} chunks there)")


def question_md(q: dict, backend: str, row: dict) -> str:
    r, qr = row["retrieval"], row["retrieval"]["query"]
    lines = [f"# {q['id']} ({q['type']}): {q['question']}", "",
             f"**Setup:** {BACKENDS[backend]} · **Result:** {row['check']} · **Time:** {row['seconds']} s · "
             f"**Tokens:** {row['tokens']['chat_input']} in / {row['tokens']['chat_output']} out", "",
             "## Answer", row["answer"], "", "## Expected (reference)", q["reference"]]
    if q["must_include"]:
        lines.append("\nMust include: " + ", ".join(f"`{m}`" for m in q["must_include"]))
    lines += ["", "## Database query (Text2Cypher)"]
    if not qr or not qr["needs_query"]:
        lines.append(f"Not used. Reason: {qr['reason']}" if qr else "Off (graph facts only; run with --cypher to use it)")
    else:
        lines += [f"Reason: {qr['reason']}", "", "```cypher", qr["cypher"], "```"]
        if qr["error"]:
            lines.append(f"**Error:** {qr['error']}")
        if qr["rows"]:
            cols = list(qr["rows"][0])
            lines += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            lines += ["| " + " | ".join(str(x.get(c)) for c in cols) + " |" for x in qr["rows"]]
        elif qr["rows"] == []:
            lines.append("Rows: none")
    lines += ["", f"## Chunks found ({len(r['hits'])})"]
    for i, h in enumerate(r["hits"], 1):
        lines.append(f"{i}. **{h['source']}**: {' '.join(h['content'].split())[:300]}")
    lines += ["", f"## Graph facts used ({len(r['graph'])} entities)"]
    for g in r["graph"]:
        rels = "; ".join(f"{'->' if x['dir'] == 'out' else '<-'} {x['rel']} {x['other']}" for x in g["rels"])
        lines.append(f"- **{g['entity']}** ({g['type']}{'; ' + g['description'] if g['description'] else ''}) {rels}")
    lines += ["", f"## Neighbour chunks ({len(r['extra'])})"]
    lines += [f"- **{e['source']}**: {' '.join(e['text'].split())[:200]}" for e in r["extra"]]
    return "\n".join(lines) + "\n"


def summary_md(run: dict, questions: list[dict], backends: list[str]) -> str:
    lines = [f"# Common ontology (schema.org): question test, {run['started']}", "",
             f"- RAG model: `{run['chat_model']}`; questions from `eval/dataset.json`",
             "- Counts and totals: " + ("graph facts + Text2Cypher (database queries)" if run["cypher"]
                                         else "graph facts only (no database queries)"),
             f"- Check: `must_include` strings in the answer (unanswerable: the answer refuses). "
             "Full DeepEval scoring is a separate step.",
             f"- Hybrid chunk ids: {run['hybrid_ids']}" if run.get("hybrid_ids") else "", "",
             "| Question | Type | " + " | ".join(BACKENDS[b] for b in backends) + " |",
             "|---|---|" + "---|" * len(backends)]
    for q in questions:
        cells = []
        for b in backends:
            row = run["rows"][b][q["id"]]
            used = " · Cypher" if row["retrieval"]["query"] and row["retrieval"]["query"]["needs_query"] else ""
            cells.append(f"[{row['check']}]({FOLDER[b]}/{q['id']}.md) · {row['seconds']} s{used}")
        lines.append(f"| **{q['id']}** {q['question']} | {q['type']} | " + " | ".join(cells) + " |")
    lines += ["", "| Setup | Passed | Avg time | Avg tokens (in / out) |", "|---|---|---|---|"]
    for b in backends:
        rows = list(run["rows"][b].values())
        ok = sum(r["check"].startswith("PASS") for r in rows)
        avg = lambda f: round(sum(f(r) for r in rows) / len(rows), 1)
        lines.append(f"| {BACKENDS[b]} | {ok} / {len(rows)} | {avg(lambda r: r['seconds'])} s | "
                     f"{avg(lambda r: r['tokens']['chat_input']):.0f} / {avg(lambda r: r['tokens']['chat_output']):.0f} |")
    return "\n".join(line for line in lines if line is not None) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", help="comma-separated question ids, e.g. q1,q5")
    ap.add_argument("--all", action="store_true", help="all questions in eval/dataset.json")
    ap.add_argument("--backend", choices=["neo4j", "hybrid", "both"], default="both")
    ap.add_argument("--cypher", action="store_true", help="also use Text2Cypher for counts and totals")
    args = ap.parse_args()

    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text("utf-8"))
    ids = [q["id"] for q in dataset] if args.all else (args.ids.split(",") if args.ids else DEFAULT_IDS)
    questions = [q for q in dataset if q["id"] in ids]
    backends = ["neo4j", "hybrid"] if args.backend == "both" else [args.backend]

    oai = openai_client()
    meter = Meter(oai)
    run = {"started": datetime.now().strftime("%Y-%m-%d %H:%M"), "chat_model": CHAT_MODEL, "cypher": args.cypher,
           "rows": {}}
    if "hybrid" in backends:
        run["hybrid_ids"] = hybrid_id_check()
        print(run["hybrid_ids"])
    out = RESULTS / (datetime.now().strftime("%Y-%m-%d_%H%M") + ("_cypher" if args.cypher else ""))
    for b in backends:
        (out / FOLDER[b]).mkdir(parents=True, exist_ok=True)
        run["rows"][b] = {}
        for q in questions:
            before, t0 = meter.snapshot(), time.perf_counter()
            r = retrieve(oai, q["question"], backend=b, use_cypher=args.cypher)
            answer = generate(oai, q["question"], build_context(r))
            after = meter.snapshot()
            row = {"answer": answer, "check": check(q, answer), "seconds": round(time.perf_counter() - t0, 1),
                   "tokens": {k: after[k] - before[k] for k in after}, "retrieval": r}
            run["rows"][b][q["id"]] = row
            (out / FOLDER[b] / f"{q['id']}.md").write_text(question_md(q, b, row), "utf-8")
            print(f"{BACKENDS[b]:<42} {q['id']:<4} {row['check']:<40} {row['seconds']} s")
    (out / "summary.md").write_text(summary_md(run, questions, backends), "utf-8")
    (out / "results.json").write_text(json.dumps(run, indent=1, ensure_ascii=False, default=str), "utf-8")
    print(f"\nResults: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
