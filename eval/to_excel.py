"""Export a DeepEval results JSON to an Excel workbook next to it.

Usage: python -m eval.to_excel [eval/results/deepeval_<timestamp>.json]   (default: the latest)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .deepeval_eval import HERE, LOWER_IS_BETTER, MODES, THRESHOLDS, passed, print_diagnosis, print_neo4j
from .glossary import GLOSSARY


GREEN, RED, GREY = (PatternFill("solid", fgColor=c) for c in ("C6EFCE", "FFC7CE", "EDEDED"))
WRAP = Alignment(wrap_text=True, vertical="top")

NEO4J_COLUMNS = [  # (component, metric) shown on the Neo4j sheet
    ("Graph expansion", "Contextual Recall"), ("Graph expansion", "Contextual Relevancy"),
    ("Graph: entity facts", "Contextual Recall"), ("Graph: entity facts", "Contextual Relevancy"),
    ("Graph: neighbor chunks", "Contextual Recall"), ("Graph: neighbor chunks", "Contextual Relevancy"),
    ("Vector search", "Key facts found (exact)"), ("Graph expansion", "Key facts found (exact)"),
    ("Full retrieval", "Key facts found (exact)"),
    ("Generation (no graph)", "Correctness"), ("Generation", "Correctness"),
    ("Generation (no graph)", "Faithfulness"), ("Generation", "Faithfulness"),
]


def threshold_text(metric: str) -> str:
    return ("<= " if metric in LOWER_IS_BETTER else ">= ") + str(THRESHOLDS[metric])


def health_table(health: dict) -> pd.DataFrame:
    rows = [{"check": k, "value": v} for k, v in health.get("counts", {}).items()]
    dupes = health.get("duplicate_entity_names", [])
    rows.append({"check": "duplicate entity names", "value": len(dupes), "details": ", ".join(dupes)})
    for kind, e in health.get("expected_entities", {}).items():
        rows.append({"check": f"{kind} entities from claims.csv found", "value": f"{e['found']}/{e['expected']}",
                     "details": "missing: " + ", ".join(map(str, e["missing"])) if e["missing"] else ""})
    return pd.DataFrame(rows)


def not_scored(metric: str, r: dict) -> str:
    if r.get("error"):
        return r["error"]
    if metric == "Refusal":
        return "Only scored for unanswerable questions."
    if metric == "Key facts found (exact)":
        return "This question has no gold key facts."
    return "Not scored for unanswerable questions (nothing to retrieve)."


def write_by_question(ws, rows: list[dict], columns: list[tuple]):
    """One row per question; under each component, a score column and a reason column for every metric."""
    for i, h in enumerate(["id", "type", "question"], 1):
        ws.cell(2, i, h)
    col = 4
    for comp in dict.fromkeys(c for c, _ in columns):
        metrics = [m for c, m in columns if c == comp]
        ws.cell(1, col, comp)
        ws.merge_cells(start_row=1, start_column=col, end_row=1, end_column=col + 2 * len(metrics) - 1)
        for m in metrics:
            ws.cell(2, col, f"{m} ({threshold_text(m)})")
            ws.cell(2, col + 1, f"{m}: reason")
            ws.column_dimensions[get_column_letter(col)].width = 16
            ws.column_dimensions[get_column_letter(col + 1)].width = 60
            col += 2

    for row, r in enumerate(rows, 3):
        by_metric = {(s["component"], s["metric"]): s for s in r["scores"]}
        for i, v in enumerate([r["id"], r["type"], r["question"]], 1):
            ws.cell(row, i, v)
        col = 4
        for c, m in columns:
            s = by_metric.get((c, m))
            if s is None:
                score, reason, fill = "n/a", not_scored(m, r), GREY
            elif s["score"] is None:
                score, reason, fill = "ERROR", s["error"], RED
            else:
                score, reason = round(s["score"], 2), s["reason"]
                fill = GREEN if passed(m, s["score"]) else RED
            ws.cell(row, col, score).fill = fill
            ws.cell(row, col + 1, reason)
            col += 2

    for cells in ws.iter_rows(min_row=1, max_row=2):
        for cell in cells:
            cell.font, cell.alignment = Font(bold=True), WRAP
    for cells in ws.iter_rows(min_row=3):
        for cell in cells:
            cell.alignment = WRAP
    ws.column_dimensions["C"].width = 45
    ws.freeze_panes = "D3"  # id, type and question stay visible while scrolling right


def to_excel(path: Path) -> Path:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    scores = pd.DataFrame([{"id": r["id"], "type": r["type"], "question": r["question"], **s}
                           for r in rows for s in r["scores"]])
    scores["threshold"] = [threshold_text(m) for m in scores["metric"]]
    scores["result"] = ["ERROR" if pd.isna(v) else "PASS" if passed(m, v) else "FAIL"
                        for m, v in zip(scores["metric"], scores["score"])]

    order = list(dict.fromkeys(scores["component"]))
    avg = scores.groupby(["component", "metric"], sort=False)["score"].mean()
    avg = avg.iloc[sorted(range(len(avg)), key=lambda i: order.index(avg.index[i][0]))]
    # Overall result per metric for the whole system (all questions together)
    summary = avg.round(2).rename("avg score").reset_index()
    summary["threshold"] = [threshold_text(m) for m in summary["metric"]]
    summary["result"] = ["PASS" if passed(m, v) else "FAIL" for m, v in zip(summary["metric"], summary["avg score"])]
    groups = scores.groupby(["component", "metric"], sort=False)
    stats = pd.DataFrame({
        "min": groups["score"].min().round(2), "max": groups["score"].max().round(2),
        "questions scored": groups["score"].count(),
        "questions passed": groups["result"].apply(lambda s: int((s == "PASS").sum())),
        "errors": groups["result"].apply(lambda s: int((s == "ERROR").sum())),
    }).reset_index()
    summary = summary.merge(stats, on=["component", "metric"], how="left")
    summary["pass rate"] = (summary["questions passed"] / summary["questions scored"]).round(2)

    health = data.get("graph_health")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_diagnosis(avg, rows)
        print_neo4j(avg, health)
    diagnosis = pd.DataFrame({"diagnosis": [l[2:] if l.startswith("- ") else l
                                            for l in buf.getvalue().splitlines() if l.strip()]})

    # One row per question, one column per component / metric
    scores["name"] = scores["component"] + " / " + scores["metric"]
    wide = scores.pivot_table(index="id", columns="name", values="score", aggfunc="first", sort=False).round(2)
    wide = wide[[f"{c} / {m}" for c, m in avg.index if f"{c} / {m}" in wide]]
    info = pd.DataFrame([{"id": r["id"], "type": r["type"], "question": r["question"]} for r in rows]).set_index("id")

    by_type = scores.pivot_table(index="type", columns="name", values="score", aggfunc="mean", sort=False).round(2)

    neo4j = info.copy()
    neo4j["graph facts"] = [r.get("n_graph_facts") for r in rows]
    neo4j["neighbor chunks"] = [r.get("n_neighbor_chunks") for r in rows]
    neo4j["graph latency (s)"] = [r.get("latency_s", {}).get("graph") for r in rows]
    for c, m in NEO4J_COLUMNS:
        if f"{c} / {m}" in wide:
            neo4j[f"{c} / {m}"] = wide[f"{c} / {m}"]
    if {"Generation / Correctness", "Generation (no graph) / Correctness"} <= set(wide):
        neo4j["correctness change from graph"] = wide["Generation / Correctness"] - wide["Generation (no graph) / Correctness"]

    questions = pd.DataFrame([{
        "id": r["id"], "type": r["type"], "question": r["question"], "reference": r["reference"],
        "answer": r.get("answer"), "answer without graph": r.get("answer_no_graph"), "error": r.get("error"),
        **{f"latency {k} (s)": v for k, v in r.get("latency_s", {}).items()},
        "hits": r.get("n_hits"), "graph facts": r.get("n_graph_facts"), "neighbor chunks": r.get("n_neighbor_chunks"),
    } for r in rows])

    # All questions, worst first (the console shows the top 5); quality flips lower-is-better metrics
    s = scores.dropna(subset=["score"]).copy()
    s["quality"] = [1 - v if m in LOWER_IS_BETTER else v for m, v in zip(s["metric"], s["score"])]
    ranking = []
    for qid, g in s.groupby("id", sort=False):
        w = g.loc[g["quality"].idxmin()]
        ranking.append({"id": qid, "type": w["type"], "question": w["question"],
                        "avg quality": round(g["quality"].mean(), 2),
                        "metrics failed": f"{int((g['result'] == 'FAIL').sum())}/{len(g)}",
                        "weakest component": w["component"], "weakest metric": w["metric"],
                        "weakest score": round(w["score"], 2), "reason": w["reason"]})
    ranking = pd.DataFrame(ranking).sort_values("avg quality").reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))

    # Optional hand-written analysis for this run, next to the JSON: <name>_findings.json with
    # {"components": {component: {"verdict": str, "why": str}}, "findings": [str]}
    findings_file = path.with_name(path.stem + "_findings.json")
    notes = json.loads(findings_file.read_text(encoding="utf-8")) if findings_file.exists() else {}
    findings = pd.DataFrame({"findings": notes["findings"]}) if notes.get("findings") else None

    component_rows = []
    for comp in order:
        metrics = [(m, v) for (c, m), v in avg.items() if c == comp]
        failed = sum(not passed(m, v) for m, v in metrics)
        component_rows.append({"component": comp,
                               "key scores": ", ".join(f"{m} {v:.2f}" for m, v in metrics),
                               "metrics failed": f"{failed}/{len(metrics)}",
                               **notes.get("components", {}).get(comp, {})})
    latency = pd.DataFrame([r["latency_s"] for r in rows if "latency_s" in r]).mean()
    if not latency.empty:
        component_rows.append({"component": "Latency (s per question)",
                               "key scores": ", ".join(f"{k} {v:.2f}" for k, v in latency.items()),
                               **notes.get("components", {}).get("Latency", {})})
    component_summary = pd.DataFrame(component_rows)

    out = path.with_suffix(".xlsx")
    has_graph = any(c.startswith("Graph") for c in order)
    with pd.ExcelWriter(out) as xl:
        pd.DataFrame({
            "setting": ["setup", "RAG model", "judge", "top-k", "questions", "note"],
            "value": [MODES[data.get("mode", "combined")], data["chat_model"], data["judge"], data["k"], len(rows),
                      "Hallucination, Bias and Toxicity are shown as violation rates (lower is better). "
                      "Their reasons quote DeepEval's own score, where 1 = clean. Definitions: Glossary sheet."],
        }).to_excel(xl, sheet_name="Run", index=False)
        if findings is not None:
            findings.to_excel(xl, sheet_name="Findings", index=False)
        component_summary.to_excel(xl, sheet_name="Component summary", index=False)
        summary.to_excel(xl, sheet_name="Summary", index=False)
        diagnosis.to_excel(xl, sheet_name="Diagnosis", index=False)
        ranking.to_excel(xl, sheet_name="Question ranking", index=False)
        if has_graph:
            neo4j.to_excel(xl, sheet_name="Neo4j")
        if health:
            health_table(health).to_excel(xl, sheet_name="Graph health", index=False)
        by_type.to_excel(xl, sheet_name="By type")
        scores[["id", "type", "question", "component", "metric", "score", "threshold", "result", "reason", "error"]] \
            .to_excel(xl, sheet_name="All scores", index=False)
        questions.to_excel(xl, sheet_name="Questions", index=False)
        glossary_table().to_excel(xl, sheet_name="Glossary", index=False)
        for ws in xl.book.worksheets:  # readable column widths, header row frozen
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width, 8) + 2, 80)
        ws = xl.book.create_sheet("Scores by question", xl.book.sheetnames.index("Summary") + 1)
        write_by_question(ws, rows, list(avg.index))
        for name in ("Findings", "Component summary", "Diagnosis", "Question ranking", "Glossary"):  # wrap long text
            if name in xl.book.sheetnames:
                for cells in xl.book[name].iter_rows(min_row=2):
                    for cell in cells:
                        cell.alignment = WRAP
        if findings is not None:
            xl.book["Findings"].column_dimensions["A"].width = 140
        for col, width in zip("ABCDE", (24, 60, 10, 40, 80)):
            xl.book["Component summary"].column_dimensions[col].width = width
        size_glossary(xl.book["Glossary"])
    return out


def glossary_table() -> pd.DataFrame:
    return pd.DataFrame([{"name": k, "kind": v["kind"], "what it is": v["what"], "formula": v["formula"],
                          "how it is measured here": v["how"]} for k, v in GLOSSARY.items()])


def size_glossary(ws):
    for col, width in zip("ABCDE", (32, 16, 70, 60, 60)):
        ws.column_dimensions[col].width = width


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
        p for p in (HERE / "results").glob("deepeval_*.json") if not p.stem.endswith(("_findings", "_cost")))
    print(f"Excel report: {to_excel(src)}")
