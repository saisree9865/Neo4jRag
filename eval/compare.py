"""Compare the three setups (Neo4j only, Azure AI Search only, Combined) from their DeepEval results.

Writes one HTML dashboard with a tab per setup, a Comparison tab and a Metric guide tab, and an Excel workbook
with the comparison sheets and the glossary, both next to the newest input as deepeval_<timestamp>_comparison.*

Usage: python -m eval.compare [results.json ...]   (default: the latest run of each setup in eval/results)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font

from .dashboard import BY_TYPE_COLUMNS, TYPE_ORDER, build_data, cell, render_html
from .cost import cost_usd, prices
from .deepeval_eval import HERE, LOWER_IS_BETTER, MODES, THRESHOLDS, load_results, passed
from .to_excel import GREEN, RED, WRAP, glossary_table, size_glossary

SHORT = {"neo4j": ("Neo4j only", "N"), "search": ("Search only", "S"), "combined": ("Combined", "C"),
         "onto_neo4j": ("Domain onto, Neo4j", "DN"), "onto_hybrid": ("Domain onto, hybrid", "DH"),
         "common_neo4j": ("Common onto, Neo4j", "CN"), "common_hybrid": ("Common onto, hybrid", "CH")}
KPIS = [  # (label, glossary term, component, metric)
    ("Accuracy (judge-estimated)", "Accuracy", "Generation", "Accuracy"),
    ("Faithfulness", "Faithfulness", "Generation", "Faithfulness"),
    ("Answer relevancy", "Answer Relevancy", "Generation", "Answer Relevancy"),
    ("Citation support", "Citation Support", "Generation", "Citation Support"),
    ("Graph consistency", "Graph Consistency", "Generation", "Graph Consistency"),
    ("Retrieval relevancy (everything the LLM sees)", "Full retrieval", "Full retrieval", "Contextual Relevancy"),
    ("Retrieval precision (everything the LLM sees)", "Full retrieval", "Full retrieval", "Contextual Precision"),
    ("Chunk search relevancy", "Vector search", "Vector search", "Contextual Relevancy"),
    ("Chunk search precision", "Vector search", "Vector search", "Contextual Precision"),
]
QUESTION_COLUMNS = [  # (label, glossary term, component, metric); component None = average quality
    ("Accuracy", "Accuracy", "Generation", "Accuracy"),
    ("Faithfulness", "Faithfulness", "Generation", "Faithfulness"),
    ("Retrieval relevancy", "Contextual Relevancy", "Full retrieval", "Contextual Relevancy"),
    ("Avg quality", "Avg quality", None, None),
]
NO_GRAPH_NOTE = "no graph: same as chunk search"
BUDGET_TOKENS = 200_000  # yardstick: how many questions each setup can answer within this many tokens
NOISE = 0.05  # each question is judged once, so smaller differences between setups are not meaningful


class Run:
    """One setup's results, with the score lookups the comparison needs."""

    def __init__(self, path: Path):
        self.path = path
        self.data = load_results(path)
        self.mode = self.data.get("mode", "combined")
        self.label = MODES[self.mode]
        self.rows = [r for r in self.data["rows"] if r.get("scores")]
        self.scores = pd.DataFrame([{"id": r["id"], "type": r["type"], **s} for r in self.rows for s in r["scores"]])
        self.has_graph = self.scores["component"].str.startswith("Graph").any()

    def series(self, component: str, metric: str, ids=None) -> tuple[pd.Series, str | None]:
        """Scores for one metric. Without a graph, 'Full retrieval' is the chunk search, so fall back to it."""
        s = self.scores
        if ids is not None:
            s = s[s["id"].isin(ids)]
        sel = s[(s["component"] == component) & (s["metric"] == metric)]["score"]
        if sel.empty and component == "Full retrieval" and not self.has_graph:
            return self.series("Vector search", metric, ids)[0], NO_GRAPH_NOTE
        return sel, None

    def mean(self, component: str, metric: str, ids=None) -> tuple[float | None, str | None]:
        sel, note = self.series(component, metric, ids)
        return (None if sel.dropna().empty else round(float(sel.mean()), 3)), note

    def quality(self, qid: str) -> float | None:
        s = self.scores[(self.scores["id"] == qid)].dropna(subset=["score"])
        if s.empty:
            return None
        return round(float(sum(1 - v if m in LOWER_IS_BETTER else v for m, v in zip(s["metric"], s["score"])) / len(s)), 3)

    def latency(self) -> dict:
        lat = pd.DataFrame([r["latency_s"] for r in self.rows if r.get("latency_s")]).mean()
        return {k: float(v) for k, v in lat.items()}


def best(values: list, lower: bool) -> int | None:
    """Index of the best value; None if fewer than two setups have one or they tie."""
    have = [(v, i) for i, v in enumerate(values) if v is not None]
    if len(have) < 2:
        return None
    v, i = (min if lower else max)(have)
    return None if sum(x == v for x, _ in have) > 1 else i


def cost_data(cost: dict | None, runs: list[Run]) -> dict | None:
    """Per setup: average tokens per question (from python -m eval.cost), questions per BUDGET_TOKENS, USD if priced."""
    if not cost:
        return None
    p, per_run = prices(), []
    for run in runs:
        rows = cost["setups"].get(run.mode)
        if not rows:
            per_run.append(None)
            continue
        avg = {k: sum(r[k] for r in rows) / len(rows) for k in ("embedding", "chat_input", "chat_output", "reasoning")}
        total = avg["embedding"] + avg["chat_input"] + avg["chat_output"]
        usd = cost_usd(avg, p)
        per_run.append({"tokens": {k: round(v) for k, v in avg.items()}, "total": round(total),
                        "per_budget": int(BUDGET_TOKENS // total), "questions": len(rows),
                        "usd_per_question": usd, "usd_per_1000": None if usd is None else round(usd * 1000, 2)})
    return {"runs": per_run, "budget": BUDGET_TOKENS, "prices": p, "file": cost["file"],
            "chat_model": cost["chat_model"], "embedding_model": cost["embedding_model"]}


def compare_data(runs: list[Run], cost: dict | None = None) -> dict:
    # Metrics in the order of the run with the most components (a graph run), then any others
    order = []
    for run in sorted(runs, key=lambda r: -r.scores["component"].nunique()):
        for key in dict.fromkeys(zip(run.scores["component"], run.scores["metric"])):
            if key not in order:
                order.append(key)
    components = list(dict.fromkeys(c for c, _ in order))
    order.sort(key=lambda k: components.index(k[0]))

    metrics = []
    for c, m in order:
        values = []
        for run in runs:
            sel, note = run.series(c, m)
            if sel.dropna().empty:
                values.append(None)
                continue
            v = float(sel.mean())
            values.append({"v": round(v, 3), "pass": bool(passed(m, v)), "l": cell(m, v)["l"], "note": note,
                           "scored": int(sel.notna().sum()), "passed": int(sum(passed(m, x) for x in sel.dropna()))})
        metrics.append({"component": c, "metric": m, "threshold": THRESHOLDS[m], "lower": m in LOWER_IS_BETTER,
                        "values": values, "best": best([x and x["v"] for x in values], m in LOWER_IS_BETTER)})

    kpis = []
    for label, term, c, m in KPIS:
        values = [run.mean(c, m)[0] for run in runs]
        kpis.append({"label": label, "term": term, "values": values, "lower": m in LOWER_IS_BETTER,
                     "best": best(values, m in LOWER_IS_BETTER)})
    raw = [run.latency() for run in runs]
    totals = [round(sum(x.values()), 2) if x else None for x in raw]  # sum before rounding, as the setup tabs do
    latencies = [{k: round(v, 2) for k, v in x.items()} for x in raw]
    kpis.append({"label": "Avg latency per question", "term": "Latency", "values": totals, "unit": "s", "lower": True,
                 "best": best(totals, True)})
    costs = cost_data(cost, runs)
    if costs:
        tokens = [x and x["total"] for x in costs["runs"]]
        fits = [x and x["per_budget"] for x in costs["runs"]]
        usd = [x and x["usd_per_1000"] for x in costs["runs"]]
        kpis += [{"label": "Tokens per question", "term": "Token cost", "values": tokens, "lower": True,
                  "texts": [f"{v:,}" if v else "–" for v in tokens], "best": best(tokens, True)},
                 {"label": f"Questions per {BUDGET_TOKENS:,} tokens", "term": "Token cost", "values": fits, "lower": False,
                  "texts": [f"{v:,}" if v else "–" for v in fits], "best": best(fits, False)}]
        if any(v is not None for v in usd):
            kpis.append({"label": "Cost per 1,000 questions (USD)", "term": "Token cost", "values": usd, "lower": True,
                         "texts": [f"${v:,.2f}" if v is not None else "–" for v in usd], "best": best(usd, True)})

    all_ids = list(dict.fromkeys(r["id"] for run in runs for r in run.rows))
    rows_by_id = {r["id"]: r for run in runs for r in run.rows}
    types = [t for t in TYPE_ORDER if any(rows_by_id[i]["type"] == t for i in all_ids)] + \
            [t for t in dict.fromkeys(rows_by_id[i]["type"] for i in all_ids) if t not in TYPE_ORDER]
    groups = [("All questions", all_ids)] + [(t, [i for i in all_ids if rows_by_id[i]["type"] == t]) for t in types]

    def cells(c, m, ids):
        out = []
        for run in runs:
            v, note = run.mean(c, m, ids)
            out.append({**cell(m, v), "note": note})
        return out

    type_cols = [(c, m, label) for c, m, label in BY_TYPE_COLUMNS
                 if any(run.mean(c, m)[0] is not None for run in runs)]
    by_type = {"columns": [{"label": label, "term": m} for _, m, label in type_cols],
               "rows": [{"type": g, "n": len(ids), "cells": [cells(c, m, ids) for c, m, _ in type_cols]}
                        for g, ids in groups]}

    questions = {"columns": [{"label": label, "term": term} for label, term, _, _ in QUESTION_COLUMNS], "rows": []}
    for qid in sorted(all_ids, key=lambda i: types.index(rows_by_id[i]["type"])):
        r = rows_by_id[qid]
        row_cells = []
        for _, _, c, m in QUESTION_COLUMNS:
            if c is None:  # coloured on the same 0.7 scale as the other quality metrics
                row_cells.append([cell("Faithfulness", run.quality(qid)) for run in runs])
            else:
                row_cells.append(cells(c, m, [qid]))
        answers, reasons, verdicts = [], [], []
        for run in runs:
            rr = next((x for x in run.rows if x["id"] == qid), {})
            answers.append(" ".join((rr.get("answer") or "").split()) or None)
            s = next((s for s in rr.get("scores", []) if (s["component"], s["metric"]) == ("Generation", "Accuracy")), {})
            reasons.append(s.get("reason"))
            verdicts.append(s.get("verdict"))
        questions["rows"].append({"id": qid, "type": r["type"], "q": r["question"],
                                  "cells": row_cells, "answers": answers, "reasons": reasons, "verdicts": verdicts})

    health_runs = [i for i, run in enumerate(runs) if (run.data.get("graph_health") or {}).get("counts")]
    checks = list(dict.fromkeys(k for i in health_runs for k in runs[i].data["graph_health"]["counts"]))
    health_rows = [{"check": k, "values": [runs[i].data["graph_health"]["counts"].get(k) for i in health_runs]}
                   for k in checks]
    if health_runs:
        health_rows.append({"check": "duplicate entity names",
                            "values": [len(runs[i].data["graph_health"].get("duplicate_entity_names", []))
                                       for i in health_runs]})

    return {
        "runs": [{"key": run.mode, "label": run.label, "short": SHORT[run.mode][0], "abbr": SHORT[run.mode][1],
                  "file": run.path.name} for run in runs],
        "findings": findings(runs, metrics, kpis, by_type, latencies, totals, costs),
        "kpis": kpis, "metrics": metrics, "by_type": by_type, "questions": questions,
        "latency": [{**x, "total": t} for x, t in zip(latencies, totals)],
        "health": {"runs": health_runs, "rows": health_rows}, "cost": costs,
    }


def findings(runs, metrics, kpis, by_type, latencies, totals, costs=None) -> list[str]:
    """Plain-English comparison lines, generated from the numbers."""
    names = [run.label for run in runs]
    by_mode = {run.mode: i for i, run in enumerate(runs)}
    lines = []

    def ranked(values, lower, unit=""):
        have = sorted([(v, n) for v, n in zip(values, names) if v is not None], reverse=not lower)
        return ", ".join(f"{n} {v:.2f}{unit}" for v, n in have)

    for k in kpis:
        if k.get("unit") or sum(v is not None for v in k["values"]) < 2:
            continue
        if k["label"] in ("Accuracy (judge-estimated)", "Faithfulness", "Citation support",
                          "Retrieval relevancy (everything the LLM sees)"):
            have = sorted(v for v in k["values"] if v is not None)
            clear = have[-1] - have[-2] >= NOISE if not k["lower"] else have[1] - have[0] >= NOISE
            lead = f"best: {names[k['best']]}" if clear and k["best"] is not None else f"no clear winner, within {NOISE}"
            lines.append(f"{k['label']} ({lead}): {ranked(k['values'], k['lower'])}.")

    def val(mode, component, metric):
        i = by_mode.get(mode)
        return None if i is None else runs[i].mean(component, metric)[0]

    # Chunk search engine: Neo4j indexes vs Azure AI Search (the search-only run is pure Azure AI Search)
    n_r, a_r = val("neo4j", "Vector search", "Contextual Relevancy"), val("search", "Vector search", "Contextual Relevancy")
    n_p, a_p = val("neo4j", "Vector search", "Contextual Precision"), val("search", "Vector search", "Contextual Precision")
    if None not in (n_r, a_r):
        lines.append(f"Chunk search alone, Neo4j vector + full-text vs Azure AI Search: relevancy {n_r:.2f} vs {a_r:.2f}"
                     + (f", precision {n_p:.2f} vs {a_p:.2f}" if None not in (n_p, a_p) else "") + ".")

    # What the graph adds on top of Azure AI Search
    c_comb, c_search = val("combined", "Generation", "Accuracy"), val("search", "Generation", "Accuracy")
    if None not in (c_comb, c_search):
        d = c_comb - c_search
        verdict = "helps" if d >= NOISE else "hurts" if d <= -NOISE else "makes little difference"
        lines.append(f"Adding the Neo4j graph to Azure AI Search {verdict}: accuracy {c_search:.2f} -> {c_comb:.2f} "
                     f"({d:+.2f}).")
    rel_comb, rel_search = val("combined", "Full retrieval", "Contextual Relevancy"), val("search", "Full retrieval", "Contextual Relevancy")
    if None not in (rel_comb, rel_search):
        lines.append(f"The graph also changes how much of the context is on-topic: relevancy {rel_search:.2f} without "
                     f"it, {rel_comb:.2f} with it.")

    # Per question type: which setup answers best
    for row in by_type["rows"][1:]:
        ci = next((i for i, x in enumerate(by_type["columns"]) if x["label"] == "Accuracy"), None)
        if ci is None:
            break
        values = [x["v"] for x in row["cells"][ci]]
        if sum(v is not None for v in values) >= 2:
            lines.append(f"{row['type']} ({row['n']} questions), accuracy: {ranked(values, False)}.")

    # Azure AI Search only and Combined run the same chunk search, so any gap there is judge noise
    s_r, c_r = val("search", "Vector search", "Contextual Relevancy"), val("combined", "Vector search", "Contextual Relevancy")
    if None not in (s_r, c_r):
        lines.append(f"Noise check: Azure AI Search only and Combined use the same chunk search, yet its relevancy was "
                     f"judged {s_r:.2f} vs {c_r:.2f}. Gaps of that size between setups are not meaningful.")

    if sum(t is not None for t in totals) >= 2:
        lines.append(f"Latency per question, fastest first: {ranked(totals, True, ' s')}.")
    if costs:
        have = [(x["total"], x["per_budget"], n) for x, n in zip(costs["runs"], names) if x]
        lines.append(f"Tokens per question, cheapest first: " + ", ".join(
            f"{n} {t:,} ({q:,} questions per {costs['budget']:,} tokens)" for t, q, n in sorted(have)) + ".")
    return lines


def latest_cost() -> dict | None:
    """Newest token measurement from python -m eval.cost, if any."""
    files = sorted((HERE / "results").glob("deepeval_*_cost.json"))
    return {**json.loads(files[-1].read_text(encoding="utf-8")), "file": files[-1].name} if files else None


def latest_runs() -> list[Path]:
    """Newest reference-free results JSON of each setup (file names sort by timestamp)."""
    found = {}
    for p in sorted((HERE / "results").glob("deepeval_*.json")):
        if p.stem.endswith(("_findings", "_cost")):  # not evaluation results
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("reference_free"):  # older runs used reference-based metrics that no longer exist
            found[data.get("mode", "combined")] = p
    return [found[m] for m in MODES if m in found]


def write_excel(c: dict, runs: list[Run], out: Path) -> Path:
    names = [r["label"] for r in c["runs"]]
    fmt = lambda v: None if v is None else round(v, 2)
    sheets = {
        "Runs": pd.DataFrame([{"setup": run.label, "file": run.path.name, "RAG model": run.data["chat_model"],
                               "judge": run.data["judge"], "top-k": run.data["k"], "questions": len(run.rows)}
                              for run in runs]),
        "Findings": pd.DataFrame({"findings": c["findings"]}),
        "Headline": pd.DataFrame([{"measure": k["label"] + (" (lower is better)" if k["lower"] else ""),
                                   **{n: fmt(v) for n, v in zip(names, k["values"])},
                                   "best": names[k["best"]] if k["best"] is not None else ""} for k in c["kpis"]]),
        "All metrics": pd.DataFrame([{"component": x["component"], "metric": x["metric"],
                                      "threshold": ("<= " if x["lower"] else ">= ") + str(x["threshold"]),
                                      **{n: fmt(v and v["v"]) for n, v in zip(names, x["values"])},
                                      **{f"{n}: questions passed": v and f"{v['passed']}/{v['scored']}"
                                         for n, v in zip(names, x["values"])},
                                      "best": names[x["best"]] if x["best"] is not None else ""}
                                     for x in c["metrics"]]),
        "By type": pd.DataFrame([{"type": row["type"], "questions": row["n"], "metric": col["label"],
                                  **{n: v["v"] for n, v in zip(names, row["cells"][ci])}}
                                 for row in c["by_type"]["rows"] for ci, col in enumerate(c["by_type"]["columns"])]),
        "Per question": pd.DataFrame([{"id": q["id"], "type": q["type"], "question": q["q"],
                                       **{f"{n}: {col['label']}": q["cells"][ci][ri]["v"]
                                          for ci, col in enumerate(c["questions"]["columns"]) for ri, n in enumerate(names)},
                                       **{f"{n}: verdict": v for n, v in zip(names, q["verdicts"])},
                                       **{f"{n}: answer": a for n, a in zip(names, q["answers"])}}
                                      for q in c["questions"]["rows"]]),
        "Latency": pd.DataFrame([{"setup": n, **{f"{k} (s)": v for k, v in x.items()}} for n, x in zip(names, c["latency"])]),
    }
    if c["health"]["rows"]:
        sheets["Graph health"] = pd.DataFrame([{"check": r["check"], **{names[i]: v for i, v in zip(c["health"]["runs"], r["values"])}}
                                               for r in c["health"]["rows"]])
    if c["cost"]:
        k = c["cost"]
        sheets["Cost"] = pd.DataFrame([{
            "setup": n, "embedding tokens / question": x["tokens"]["embedding"],
            "chat input tokens / question": x["tokens"]["chat_input"],
            "chat output tokens / question": x["tokens"]["chat_output"],
            "of which reasoning": x["tokens"]["reasoning"], "total tokens / question": x["total"],
            f"questions per {k['budget']:,} tokens": x["per_budget"],
            "USD / question": x["usd_per_question"], "USD / 1,000 questions": x["usd_per_1000"],
            "measured on": f"{x['questions']} questions, {k['file']}",
            "prices (USD per 1M: embedding, chat input, chat output)":
                f"{k['prices']['embedding']}, {k['prices']['chat_input']}, {k['prices']['chat_output']}",
            "price source": k["prices"]["source"],
        } for n, x in zip(names, k["runs"]) if x])
    sheets["Glossary"] = glossary_table()

    with pd.ExcelWriter(out) as xl:
        for name, df in sheets.items():
            df.to_excel(xl, sheet_name=name, index=False)
        for ws in xl.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(v.value or "")) for v in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width, 8) + 2, 70)
            for cells in ws.iter_rows(min_row=1, max_row=1):
                for v in cells:
                    v.font, v.alignment = Font(bold=True), WRAP
        # Pass/fail colours on the per-setup averages
        ws = xl.book["All metrics"]
        for row, x in enumerate(c["metrics"], 2):
            for ci, v in enumerate(x["values"]):
                if v is not None:
                    ws.cell(row, 4 + ci).fill = GREEN if v["pass"] else RED
        for name in ("Findings", "Per question", "Glossary"):
            for cells in xl.book[name].iter_rows(min_row=2):
                for v in cells:
                    v.alignment = WRAP
        xl.book["Findings"].column_dimensions["A"].width = 140
        size_glossary(xl.book["Glossary"])
    return out


def with_cost(data: dict, costs: dict | None, i: int) -> dict:
    """Give a setup tab its own token cost (shown as a KPI tile)."""
    if costs and costs["runs"][i]:
        data["cost"] = {**costs["runs"][i], "budget": costs["budget"]}
    return data


def build_comparison(paths: list[Path]) -> tuple[Path, Path]:
    runs = sorted((Run(p) for p in paths), key=lambda r: list(MODES).index(r.mode))
    c = compare_data(runs, latest_cost())
    stem = f"deepeval_{datetime.now():%Y%m%d_%H%M%S}_comparison"
    out_dir = max(paths, key=lambda p: p.stat().st_mtime).parent
    html = render_html({"title": "RAG setups compared (DeepEval)",
                        "subtitle": " vs ".join(run.label for run in runs), "comparison": c,
                        "runs": [{"key": run.mode, "label": run.label, "data": with_cost(build_data(run.path), c["cost"], i)}
                                 for i, run in enumerate(runs)]},
                       out_dir / f"{stem}.html")
    return html, write_excel(c, runs, out_dir / f"{stem}.xlsx")


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or latest_runs()
    if not paths:
        sys.exit("No results found in eval/results. Run python -m eval.deepeval_eval --mode all first.")
    html, xlsx = build_comparison(paths)
    print(f"Dashboard: {html}\nExcel: {xlsx}")
