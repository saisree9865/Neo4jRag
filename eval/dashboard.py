"""Build a self-contained HTML dashboard from a DeepEval results JSON (opens offline, nothing is sent anywhere).

Usage: python -m eval.dashboard [eval/results/deepeval_<timestamp>.json]   (default: the latest)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

from .deepeval_eval import HERE, LOWER_IS_BETTER, MODES, THRESHOLDS, load_results, passed, print_diagnosis, print_neo4j
from .glossary import GLOSSARY

TYPE_ORDER = ["single-hop", "multi-hop", "aggregation", "unanswerable"]
RETRIEVAL = ["Vector search", "Graph expansion", "Graph: entity facts", "Graph: neighbor chunks", "Full retrieval"]
RETRIEVAL_METRICS = ["Contextual Relevancy", "Contextual Precision"]
BY_TYPE_COLUMNS = [
    ("Vector search", "Contextual Relevancy", "Search relevancy"),
    ("Graph expansion", "Contextual Relevancy", "Graph relevancy"),
    ("Full retrieval", "Contextual Relevancy", "Full relevancy"),
    ("Generation", "Faithfulness", "Faithfulness"),
    ("Generation", "Answer Relevancy", "Answer relevancy"),
    ("Generation", "Citation Support", "Citation support"),
    ("Generation", "Graph Consistency", "Graph consistency"),
    ("Generation (no graph)", "Accuracy", "Accuracy (no graph)"),
    ("Generation", "Accuracy", "Accuracy"),
]


def level(metric: str, value) -> int | None:
    """Diverging bin around the metric's threshold: -3..-1 below (worse), 1..3 at or above (better)."""
    if value is None or pd.isna(value):
        return None
    q = 1 - value if metric in LOWER_IS_BETTER else value  # quality: higher is always better
    qt = 1 - THRESHOLDS[metric] if metric in LOWER_IS_BETTER else THRESHOLDS[metric]
    if q >= qt:
        return 1 + min(2, int((q - qt) / (1 - qt) * 3)) if qt < 1 else 3
    return -(1 + min(2, int((qt - q) / qt * 3)))


def cell(metric: str, value) -> dict:
    return {"v": None if value is None or pd.isna(value) else round(float(value), 2), "l": level(metric, value)}


def build_data(path: Path) -> dict:
    data = load_results(path)
    rows = [r for r in data["rows"] if r.get("scores")]
    scores = pd.DataFrame([{"id": r["id"], "type": r["type"], **s} for r in rows for s in r["scores"]])
    scores["result"] = ["ERROR" if pd.isna(v) else "PASS" if passed(m, v) else "FAIL"
                        for m, v in zip(scores["metric"], scores["score"])]
    order = list(dict.fromkeys(scores["component"]))
    avg = scores.groupby(["component", "metric"], sort=False)["score"].mean()
    avg = avg.iloc[sorted(range(len(avg)), key=lambda i: order.index(avg.index[i][0]))]
    get = lambda c, m: None if (c, m) not in avg or pd.isna(avg[(c, m)]) else float(avg[(c, m)])

    metrics = []
    for (c, m), v in avg.items():
        g = scores[(scores["component"] == c) & (scores["metric"] == m)]
        metrics.append({"component": c, "metric": m, "avg": round(v, 3), "threshold": THRESHOLDS[m],
                        "lower": m in LOWER_IS_BETTER, "pass": bool(passed(m, v)),
                        "scored": int(g["score"].notna().sum()), "passed": int((g["result"] == "PASS").sum())})

    def mean_for(ids, c, m):
        s = scores[(scores["id"].isin(ids)) & (scores["component"] == c) & (scores["metric"] == m)]["score"]
        return None if s.dropna().empty else round(float(s.mean()), 3)

    types = [t for t in TYPE_ORDER if t in set(scores["type"])] + \
            [t for t in dict.fromkeys(scores["type"]) if t not in TYPE_ORDER]
    groups = [("All questions", [r["id"] for r in rows])] + \
             [(t, [r["id"] for r in rows if r["type"] == t]) for t in types]
    compare = [{"group": g, "n": len(ids),
                "accuracy": [mean_for(ids, "Generation (no graph)", "Accuracy"), mean_for(ids, "Generation", "Accuracy")],
                "faithfulness": [mean_for(ids, "Generation (no graph)", "Faithfulness"), mean_for(ids, "Generation", "Faithfulness")]}
               for g, ids in groups]

    retrieval = [{"metric": m, "threshold": THRESHOLDS[m],
                  "bars": [{"component": c, "value": get(c, m)} for c in RETRIEVAL if get(c, m) is not None]}
                 for m in RETRIEVAL_METRICS]

    type_columns = [x for x in BY_TYPE_COLUMNS if get(x[0], x[1]) is not None]  # e.g. no graph columns without a graph
    by_type = {"columns": [label for _, _, label in type_columns],
               "metrics": [m for _, m, _ in type_columns],
               "rows": [{"type": g, "n": len(ids),
                         "cells": [cell(m, mean_for(ids, c, m)) for c, m, _ in type_columns]} for g, ids in groups]}

    by_id = {r["id"]: {(s["component"], s["metric"]): s for s in r["scores"]} for r in rows}
    ordered = sorted(rows, key=lambda r: types.index(r["type"]))
    heat_rows = [{"component": c, "metric": m, "threshold": THRESHOLDS[m], "lower": m in LOWER_IS_BETTER}
                 for c, m in avg.index]
    heat_cells = []
    for c, m in avg.index:
        line = []
        for r in ordered:
            s = by_id[r["id"]].get((c, m))
            if s is None:
                line.append(None)
            else:
                line.append({**cell(m, s["score"]), "r": s.get("reason") or s.get("error") or "",
                             "err": s["score"] is None})
        heat_cells.append(line)
    heatmap = {"rows": heat_rows, "cells": heat_cells,
               "questions": [{"id": r["id"], "type": r["type"], "q": r["question"]} for r in ordered]}

    latency = [{"id": r["id"], "type": r["type"], **r["latency_s"]} for r in ordered if r.get("latency_s")]
    lat = pd.DataFrame([{k: v for k, v in x.items() if k not in ("id", "type")} for x in latency]).mean()

    s = scores.dropna(subset=["score"]).copy()
    s["quality"] = [1 - v if m in LOWER_IS_BETTER else v for m, v in zip(s["metric"], s["score"])]
    q_text = {r["id"]: r["question"] for r in rows}
    ranking = []
    for qid, g in s.groupby("id", sort=False):
        w = g.loc[g["quality"].idxmin()]
        ranking.append({"id": qid, "type": w["type"], "question": q_text[qid], "quality": round(g["quality"].mean(), 2),
                        "failed": int((g["result"] == "FAIL").sum()), "total": len(g),
                        "weakest": f"{w['component']} / {w['metric']}", "score": round(w["score"], 2),
                        "reason": w["reason"] or ""})
    ranking.sort(key=lambda x: x["quality"])

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_diagnosis(avg, rows)
        print_neo4j(avg, data.get("graph_health"))
    diagnosis = [l[2:] for l in buf.getvalue().splitlines() if l.startswith("- ")]
    findings_file = path.with_name(path.stem + "_findings.json")
    notes = json.loads(findings_file.read_text(encoding="utf-8")) if findings_file.exists() else {}

    a_with, a_without = get("Generation", "Accuracy"), get("Generation (no graph)", "Accuracy")
    rel_full, rel_vec = get("Full retrieval", "Contextual Relevancy"), get("Vector search", "Contextual Relevancy")
    has_graph = any(c.startswith("Graph") for c in order)
    verdicts = data.get("verdicts", {}).get("Generation")
    kpis = [
        {"label": "Accuracy (judge-estimated)", "term": "Accuracy", "value": a_with,
         "delta": None if a_with is None or a_without is None else a_with - a_without, "vs": "vs. no graph",
         "note": verdicts and f"{verdicts['correct']} correct · {verdicts['partially correct']} partial · "
                              f"{verdicts['incorrect']} incorrect"
                              + (f" · {verdicts['declined']} declined" if verdicts.get("declined") else "")},
        {"label": "Faithfulness", "term": "Faithfulness", "value": get("Generation", "Faithfulness")},
        {"label": "Context relevancy (search + graph)" if has_graph else "Context relevancy (search only)",
         "term": "Contextual Relevancy", "value": rel_full if has_graph else rel_vec,
         "delta": None if rel_full is None or rel_vec is None else rel_full - rel_vec, "vs": "vs. search only"},
        {"label": "Citation support", "term": "Citation Support", "value": get("Generation", "Citation Support")},
        {"label": "Metrics passing", "term": "Threshold and PASS/FAIL",
         "text": f"{sum(m['pass'] for m in metrics)} of {len(metrics)}"},
        {"label": "Avg latency per question", "term": "Latency", "text": f"{lat.sum():.1f} s" if not lat.empty else "n/a"},
    ]
    mode = data.get("mode", "combined")  # runs from before --mode existed are combined
    return {
        "meta": {"file": path.name, "chat_model": data["chat_model"], "judge": data["judge"], "k": data["k"],
                 "questions": len(rows), "mode": mode, "setup": MODES[mode], "has_graph": has_graph},
        "kpis": kpis, "metrics": metrics, "compare": compare, "retrieval": retrieval, "by_type": by_type,
        "heatmap": heatmap, "latency": latency, "health": data.get("graph_health") or {}, "ranking": ranking,
        "diagnosis": diagnosis, "findings": notes.get("findings", []), "components": notes.get("components", {}),
    }


def render_html(payload: dict, out: Path) -> Path:
    """payload: title, subtitle, runs [{key, label, data: build_data()}], comparison (or None)."""
    payload = {**payload, "glossary": GLOSSARY}
    out.write_text(TEMPLATE.replace("__DATA__", json.dumps(payload).replace("</", "<\\/")),  # safe inside <script>
                   encoding="utf-8")
    return out


def build_dashboard(path: Path) -> Path:
    d = build_data(path)
    return render_html({"title": "GraphRAG evaluation dashboard", "subtitle": d["meta"]["setup"], "comparison": None,
                        "runs": [{"key": d["meta"]["mode"], "label": d["meta"]["setup"], "data": d}]},
                       path.with_suffix(".html"))


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG DeepEval dashboard</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f7; --surface-1: #fcfcfb;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #8a5cd1; --s5: #c2407f; --s6: #a07a14; --s7: #5f6b7a;
  --seq-light: #86b6ef; --seq-track: #cde2fb; --seq-dark: #1c5cab;
  --div-pos: #2a78d6; --div-neg: #e34948; --div-mid: #f0efec; --on-strong: #ffffff;
  --good: #0ca30c; --critical: #d03b3b; --delta-good: #006300;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #9d77e0; --s5: #d9609a; --s6: #c49a2e; --s7: #8d98a6;
    --seq-light: #5598e7; --seq-track: #184f95; --seq-dark: #9ec5f4;
    --div-pos: #3987e5; --div-neg: #e66767; --div-mid: #383835; --on-strong: #0b0b0b;
    --delta-good: #0ca30c;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #1a1a19;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #9d77e0; --s5: #d9609a; --s6: #c49a2e; --s7: #8d98a6;
  --seq-light: #5598e7; --seq-track: #184f95; --seq-dark: #9ec5f4;
  --div-pos: #3987e5; --div-neg: #e66767; --div-mid: #383835; --on-strong: #0b0b0b;
  --delta-good: #0ca30c;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 24px; }
.wrap { max-width: 1400px; margin: 0 auto; display: grid; gap: 16px; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
h1 { font-size: 22px; margin: 0 0 4px; font-weight: 600; }
h2 { font-size: 16px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--text-secondary); margin: 0 0 14px; }
.muted { color: var(--text-muted); }
button.theme { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 6px 12px; cursor: pointer; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 20px; min-width: 0; }
.row2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(560px, 100%), 1fr)); gap: 16px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; }
.kpi { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
.kpi .label { color: var(--text-secondary); font-size: 13px; }
.kpi .value { font-size: 30px; font-weight: 600; margin-top: 2px; }
.kpi .delta { font-size: 13px; color: var(--text-secondary); }
.kpi .delta.up { color: var(--delta-good); }
.kpi .note { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
ul.notes { margin: 0; padding-left: 18px; color: var(--text-primary); }
ul.notes li { margin: 4px 0; }
details { margin-top: 12px; }
summary { cursor: pointer; color: var(--text-secondary); }
table.data { border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 13px; }
table.data th, table.data td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
table.data th { color: var(--text-secondary); font-weight: 600; }
table.data td.num { font-variant-numeric: tabular-nums; text-align: right; }
.scroll { max-height: 520px; overflow: auto; }

/* bar rows: metric label | track | value | status */
.axis, .brow { display: grid; grid-template-columns: var(--lab, 230px) 1fr 52px var(--stat, 120px); gap: 10px; align-items: center; }
.axis { color: var(--text-muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.ticks { position: relative; height: 16px; }
.ticks span { position: absolute; transform: translateX(-50%); }
.ticks span:first-child { transform: none; } .ticks span:last-child { transform: translateX(-100%); }
.comp { font-weight: 600; margin: 14px 0 4px; padding-top: 10px; border-top: 1px solid var(--grid); }
.comp:first-of-type { border-top: 0; }
.brow { min-height: 28px; }
.brow .lab { color: var(--text-primary); overflow-wrap: anywhere; }
.brow .lab small { color: var(--text-muted); }
.track { position: relative; height: 24px; border-left: 1px solid var(--axis); border-right: 1px solid var(--grid);
  background-image: linear-gradient(to right, var(--grid) 1px, transparent 1px); background-size: 25% 100%; }
.bar { position: absolute; left: 0; top: 6px; height: 12px; background: var(--s1); border-radius: 0 4px 4px 0; }
.thr { position: absolute; top: 1px; width: 2px; height: 22px; background: var(--text-primary); transform: translateX(-1px); }
.val { font-variant-numeric: tabular-nums; text-align: right; }
.stat { display: flex; align-items: center; gap: 6px; font-size: 13px; white-space: nowrap; }
.stat .icon { display: inline-grid; place-items: center; width: 16px; height: 16px; border-radius: 50%; color: #fff;
  font-size: 11px; font-weight: 700; }
.stat .icon.ok { background: var(--good); } .stat .icon.bad { background: var(--critical); }
.hit { cursor: default; outline-offset: 2px; }
.hit:hover .bar, .hit:focus .bar { filter: brightness(1.12); }

/* legend */
.legend { display: flex; gap: 16px; flex-wrap: wrap; color: var(--text-secondary); font-size: 13px; margin: 6px 0 10px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }

/* dumbbell */
.db { display: grid; grid-template-columns: 150px 1fr 1fr; gap: 14px; align-items: center; min-height: 34px; }
.db .lab small { color: var(--text-muted); }
.dbt { position: relative; height: 26px; border-left: 1px solid var(--axis);
  background-image: linear-gradient(to right, var(--grid) 1px, transparent 1px); background-size: 25% 100%; }
.dbt .link { position: absolute; top: 12px; height: 2px; background: var(--axis); }
.dbt .pt { position: absolute; top: 7px; width: 12px; height: 12px; border-radius: 50%; transform: translateX(-6px);
  box-shadow: 0 0 0 2px var(--surface-1); }
.dbt .pt::after { content: ""; position: absolute; inset: -6px; } /* bigger hit target */
.pt.before { background: var(--seq-light); } .pt.after { background: var(--seq-dark); }
.dbt .dl { position: absolute; top: 4px; font-size: 12px; color: var(--text-secondary); font-variant-numeric: tabular-nums; }
.dbh { display: grid; grid-template-columns: 150px 1fr 1fr; gap: 14px; color: var(--text-secondary); font-size: 13px; font-weight: 600; }

/* small multiples */
.sm { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 18px 24px; }
.sm .brow, .sm .axis { --lab: 140px; --stat: 0px; grid-template-columns: var(--lab) 1fr 40px; }
.sm h3 { font-size: 14px; margin: 0 0 4px; font-weight: 600; }

/* heatmaps */
.hm { border-collapse: separate; border-spacing: 2px; font-size: 12px; }
.hm th { font-weight: 600; color: var(--text-secondary); padding: 2px 4px; text-align: center; }
.hm th.rl { text-align: left; white-space: nowrap; font-weight: 400; color: var(--text-primary); position: sticky; left: 0;
  background: var(--surface-1); z-index: 1; }
.hm th.grp { text-align: left; color: var(--text-primary); font-weight: 600; padding-top: 10px; position: sticky; left: 0; background: var(--surface-1); }
.hm td { width: 30px; min-width: 30px; height: 22px; border-radius: 3px; text-align: center; font-variant-numeric: tabular-nums; }
.hm td.na { color: var(--text-muted); }
.hm td:focus { outline: 2px solid var(--text-primary); outline-offset: 1px; }
.hm.big td { cursor: pointer; }
.bt td { width: 92px; min-width: 92px; height: 34px; font-size: 13px; }
.lv-3 { background: var(--div-neg); color: var(--on-strong); font-weight: 600; }
.lv-2 { background: color-mix(in oklab, var(--div-neg) 66%, var(--div-mid)); }
.lv-1 { background: color-mix(in oklab, var(--div-neg) 33%, var(--div-mid)); }
.lv1 { background: color-mix(in oklab, var(--div-pos) 33%, var(--div-mid)); }
.lv2 { background: color-mix(in oklab, var(--div-pos) 66%, var(--div-mid)); }
.lv3 { background: var(--div-pos); color: var(--on-strong); font-weight: 600; }
.scale { display: flex; align-items: center; gap: 2px; font-size: 12px; color: var(--text-secondary); margin: 6px 0 10px; flex-wrap: wrap; }
.scale i { width: 26px; height: 14px; border-radius: 3px; display: inline-block; }
.scale b { font-weight: 400; margin: 0 8px; }
.hmwrap { overflow-x: auto; }
.detail { margin-top: 12px; padding: 12px 14px; border: 1px solid var(--border); border-radius: 8px; min-height: 84px; }
.detail .dq { color: var(--text-secondary); }
.detail .ds { font-size: 15px; margin: 4px 0; }
.detail .dr { color: var(--text-primary); }

/* latency */
.lat { display: grid; grid-template-columns: 150px 1fr 52px; gap: 10px; align-items: center; min-height: 22px; }
.stack { display: flex; gap: 2px; height: 12px; }
.stack div { height: 12px; }
.stack div:last-child { border-radius: 0 4px 4px 0; }
.stack div:hover, .stack div:focus { filter: brightness(1.15); }

/* health */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(130px, 100%), 1fr)); gap: 10px; }
.tile { border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.tile .label { color: var(--text-secondary); font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; }
.tile .note { color: var(--text-muted); font-size: 12px; }
.meter { display: grid; grid-template-columns: 110px 1fr 56px; gap: 10px; align-items: center; margin: 6px 0; }
.meter .mt { height: 10px; border-radius: 5px; background: var(--seq-track); overflow: hidden; }
.meter .mf { height: 10px; background: var(--seq-dark); border-radius: 5px; }

@media (max-width: 760px) {
  .viz-root { padding: 12px; }
  .card { padding: 14px; }
  .axis, .brow { --lab: 120px; --stat: 22px; gap: 6px; }
  .stat span:last-child { display: none; }  /* icon only; PASS/FAIL stays in the tooltip and table */
  .db, .dbh { grid-template-columns: 90px 1fr 1fr; gap: 8px; }
  .lat { grid-template-columns: 96px 1fr 44px; gap: 6px; }
  .lat .muted { display: none; }
  .kpi .value { font-size: 24px; }
}
#tip { position: fixed; pointer-events: none; z-index: 10; max-width: 420px; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; box-shadow: 0 4px 16px rgba(0,0,0,.15); font-size: 13px; }
#tip strong { font-size: 15px; display: block; }
#tip .tl { color: var(--text-secondary); }
#tip .tn { color: var(--text-muted); margin-top: 4px; }
#tip .tk { color: var(--text-muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }

/* tabs */
.tabs { display: flex; gap: 2px; flex-wrap: wrap; border-bottom: 1px solid var(--border); }
.tab { font: inherit; color: var(--text-secondary); background: none; border: 0; border-bottom: 2px solid transparent;
  margin-bottom: -1px; padding: 8px 14px; cursor: pointer; }
.tab:hover { color: var(--text-primary); }
.tab[aria-selected="true"] { color: var(--text-primary); border-bottom-color: var(--s1); font-weight: 600; }
.tab:focus-visible { outline: 2px solid var(--s1); outline-offset: -2px; border-radius: 6px 6px 0 0; }
.panel { display: grid; gap: 16px; min-width: 0; }
.panel[hidden] { display: none; }

/* glossary terms: dotted underline, definition on hover/focus */
.term { text-decoration: underline dotted var(--text-muted); text-underline-offset: 3px; cursor: help; }
.formula { display: block; font: 12px/1.5 ui-monospace, Consolas, monospace; white-space: pre-wrap; background: var(--page);
  border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; margin-top: 6px; color: var(--text-primary); }
.glgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: 0 28px; }
.gl { padding: 12px 0; border-top: 1px solid var(--grid); }
.gl h3 { font-size: 14px; margin: 0 0 4px; font-weight: 600; }
.gl p { margin: 4px 0; }

/* comparison */
table.data td.best { font-weight: 700; }
table.data .sw, .hm .sw { vertical-align: -1px; margin-right: 4px; }
.axis.cmprow, .brow.cmprow { grid-template-columns: var(--lab, 230px) 1fr 140px 110px; }
.track.multi .bar { top: auto; height: 5px; }
.hm.cmp td { width: 44px; min-width: 44px; height: 28px; font-size: 12px; }
.hm.cmp td.gs { box-shadow: -4px 0 0 var(--surface-1); }
.hm.cmp th.sh { font-weight: 400; color: var(--text-muted); font-size: 11px; }
.hm.cmp tr.qr { cursor: pointer; }
.hm.cmp tr.qr:focus { outline: 2px solid var(--text-primary); outline-offset: -1px; }
.answers { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 12px; margin-top: 8px; }
.answers > div { border-left: 3px solid var(--grid); padding-left: 10px; }
@media (max-width: 760px) {
  .axis.cmprow, .brow.cmprow { grid-template-columns: 110px 1fr 110px; }
  .cmprow > :nth-child(4) { display: none; }
}
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap" id="app"></div>
<div id="tip" hidden></div>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
(() => {
const P = JSON.parse(document.getElementById('data').textContent);
const G = P.glossary;
const app = document.getElementById('app');
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const f2 = v => v == null ? '–' : Number(v).toFixed(2);
const pct = v => Math.max(0, Math.min(1, v)) * 100 + '%';
const sign = d => (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(2);

// ---------- tooltip (values lead, labels follow; textContent only) ----------
const tip = document.getElementById('tip');
function placeTip(x, y) {
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + 'px';
  tip.style.top = (y + h + 20 > innerHeight ? Math.max(8, y - h - 10) : y + 14) + 'px';
}
function showTip(x, y, value, label, note) {
  tip.replaceChildren(el('strong', null, value), el('div', 'tl', label));
  if (note) tip.append(el('div', 'tn', note));
  placeTip(x, y);
}
function bindTip(node, fn) {
  node.tabIndex = node.tabIndex >= 0 ? node.tabIndex : 0;
  node.addEventListener('pointermove', e => showTip(e.clientX, e.clientY, ...fn()));
  node.addEventListener('pointerleave', () => tip.hidden = true);
  node.addEventListener('focus', () => { const r = node.getBoundingClientRect(); showTip(r.right, r.top, ...fn()); });
  node.addEventListener('blur', () => tip.hidden = true);
}
// Glossary term: dotted underline; hover or focus shows what it is, the formula and how it is measured here
function showTerm(x, y, name) {
  const g = G[name];
  tip.replaceChildren(el('div', 'tk', g.kind), el('strong', null, name), el('div', 'tl', g.what));
  if (g.formula) tip.append(el('span', 'formula', g.formula));
  if (g.how) tip.append(el('div', 'tn', g.how));
  placeTip(x, y);
}
function term(node, name) {
  if (!G[name]) return node;
  node.classList.add('term');
  if (node.tabIndex < 0) node.tabIndex = 0;
  node.addEventListener('pointermove', e => { e.stopPropagation(); showTerm(e.clientX, e.clientY, name); });
  node.addEventListener('pointerleave', () => tip.hidden = true);
  node.addEventListener('focus', e => { e.stopPropagation(); const r = node.getBoundingClientRect(); showTerm(r.left, r.bottom, name); });
  node.addEventListener('blur', () => tip.hidden = true);
  return node;
}
const span = (text, name) => term(el('span', null, text), name ?? text);
function card(title, subtitle) {
  const c = el('section', 'card'); c.append(el('h2', null, title));
  if (subtitle) c.append(el('p', 'sub', subtitle));
  return c;
}
function tableView(headers, rows, label = 'Show as table') {
  const d = el('details'); d.append(el('summary', null, label));
  const wrap = el('div', 'scroll'); const t = el('table', 'data');
  const tr = el('tr'); headers.forEach(h => tr.append(el('th', null, h))); t.append(tr);
  rows.forEach(r => { const row = el('tr'); r.forEach(v => row.append(el('td', typeof v === 'number' ? 'num' : null, typeof v === 'number' ? f2(v) : (v ?? '–')))); t.append(row); });
  wrap.append(t); d.append(wrap); return d;
}
function axis(cols) {
  const a = el('div', 'axis'); a.append(el('div'));
  const t = el('div', 'ticks'); ['0', '0.25', '0.5', '0.75', '1'].forEach((s, i) => { const sp = el('span', null, s); sp.style.left = i * 25 + '%'; t.append(sp); });
  a.append(t); for (let i = 0; i < cols; i++) a.append(el('div')); return a;
}
function statusChip(ok, text) {
  const s = el('span', 'stat'); s.append(el('span', 'icon ' + (ok ? 'ok' : 'bad'), ok ? '✓' : '✕'), el('span', null, text)); return s;
}
function barRow(label, sublabel, value, threshold, tipFn, status) {
  const r = el('div', 'brow hit');
  const lab = el('div', 'lab'); lab.append(span(label)); if (sublabel) { lab.append(' '); lab.append(el('small', null, sublabel)); }
  const tr = el('div', 'track'); const b = el('div', 'bar'); b.style.width = pct(value ?? 0); tr.append(b);
  const t = el('div', 'thr'); t.style.left = pct(threshold); tr.append(t);
  r.append(lab, tr, el('div', 'val', f2(value)));
  if (status) r.append(status);
  bindTip(r, tipFn); return r;
}

function scaleLegend() {
  const s = el('div', 'scale'); s.append(term(el('b', null, 'Below threshold'), 'Colour scale'));
  [-3, -2, -1, 1, 2, 3].forEach(l => s.append(el('i', 'lv' + l)));
  s.append(el('b', null, 'At or above threshold')); return s;
}

// ---------- header + tabs ----------
const head = el('header');
const ht = el('div'); ht.append(el('h1', null, P.title));
ht.append(el('p', 'sub', `${P.subtitle} · hover a dotted-underlined word for its definition and formula, or open the Metric guide tab`));
const tb = el('button', 'theme', 'Toggle dark / light');
tb.addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
});
head.append(ht, tb); app.append(head);

const tabs = P.runs.map(r => ({ id: r.key, label: r.label, render: root => renderRun(r.data, root) }));
if (P.comparison) tabs.push({ id: 'comparison', label: 'Comparison', render: root => renderComparison(P.comparison, root) });
tabs.push({ id: 'guide', label: 'Metric guide', render: renderGuide });
const bar = el('div', 'tabs'); bar.setAttribute('role', 'tablist'); app.append(bar);
tabs.forEach((t, i) => {
  t.button = el('button', 'tab', t.label); t.button.id = 'tab-' + t.id;
  t.button.setAttribute('role', 'tab'); t.button.setAttribute('aria-controls', 'panel-' + t.id);
  t.button.addEventListener('click', () => select(t.id));
  t.button.addEventListener('keydown', e => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length]; select(next.id); next.button.focus();
  });
  bar.append(t.button);
  t.panel = el('div', 'panel'); t.panel.id = 'panel-' + t.id; t.panel.hidden = true;
  t.panel.setAttribute('role', 'tabpanel'); t.panel.setAttribute('aria-labelledby', t.button.id);
  app.append(t.panel);
});
function select(id) {
  const chosen = tabs.find(t => t.id === id) || tabs[0];
  tabs.forEach(t => {
    const on = t === chosen;
    t.button.setAttribute('aria-selected', on); t.button.tabIndex = on ? 0 : -1; t.panel.hidden = !on;
    if (on && !t.done) { t.render(t.panel); t.done = true; }  // render on first view
  });
  history.replaceState(null, '', '#' + chosen.id);
  tip.hidden = true;
}

// ---------- one setup ----------
function renderRun(D, root) {
const m = D.meta;
const sub = el('p', 'sub'); sub.append(span(m.setup), ` · RAG model ${m.chat_model} · judge ${m.judge} · top-k ${m.k} · ${m.questions} questions, each scored once · ${m.file}`);
root.append(sub);

// ---------- KPI row ----------
const kp = el('div', 'kpis');
D.kpis.forEach(k => {
  const t = el('div', 'kpi'); const lab = el('div', 'label'); lab.append(span(k.label, k.term));
  t.append(lab, el('div', 'value', k.text ?? f2(k.value)));
  if (k.delta != null) t.append(el('div', 'delta' + (k.delta > 0 ? ' up' : ''), `${k.delta > 0 ? '▲' : k.delta < 0 ? '▼' : '■'} ${sign(k.delta)} ${k.vs}`));
  if (k.note) t.append(el('div', 'note', k.note));
  kp.append(t);
});
if (D.cost) {  // only when built by eval.compare after python -m eval.cost
  const x = D.cost, t = el('div', 'kpi'); const lab = el('div', 'label'); lab.append(span('Tokens per question', 'Token cost'));
  t.append(lab, el('div', 'value', x.total.toLocaleString('en-US')),
    el('div', 'delta', `${x.per_budget.toLocaleString('en-US')} questions per ${x.budget.toLocaleString('en-US')} tokens`
      + (x.usd_per_1000 != null ? ` · $${x.usd_per_1000.toFixed(2)} per 1,000` : '')));
  kp.append(t);
}
root.append(kp);

// ---------- findings ----------
if (D.findings.length || D.diagnosis.length) {
  const c = card('Key findings', D.findings.length ? 'Written analysis of this run, then the automatic diagnosis rules.' : 'Automatic diagnosis rules.');
  const ul = el('ul', 'notes'); (D.findings.length ? D.findings : D.diagnosis).forEach(f => ul.append(el('li', null, f)));
  c.append(ul);
  if (D.findings.length) c.append(tableView(['Automatic diagnosis'], D.diagnosis.map(d => [d]), 'Show automatic diagnosis'));
  root.append(c);
}

// ---------- scorecard ----------
{
  const c = card('Metric scorecard', 'Average over all questions. Bar = score, black tick = threshold. Bias and Toxicity are violation rates: lower is better.');
  c.append(axis(2));
  let comp = null;
  D.metrics.forEach(x => {
    if (x.component !== comp) {
      comp = x.component; const h = el('div', 'comp'); h.append(span(comp));
      const why = D.components[comp]; if (why && why.verdict) { h.append(' '); h.append(el('span', 'muted', '— ' + why.verdict)); }
      c.append(h);
    }
    const br = barRow(x.metric, x.lower ? '(lower is better)' : null, x.avg, x.threshold,
      () => [f2(x.avg), `${x.component} · ${x.metric}`, `threshold ${x.lower ? '≤' : '≥'} ${x.threshold} · ${x.passed}/${x.scored} questions pass`],
      statusChip(x.pass, `${x.pass ? 'PASS' : 'FAIL'} · ${x.passed}/${x.scored}`));
    c.append(br);
  });
  c.append(tableView(['Component', 'Metric', 'Average', 'Threshold', 'Result', 'Questions passed'],
    D.metrics.map(x => [x.component, x.metric, x.avg, (x.lower ? '≤ ' : '≥ ') + x.threshold, x.pass ? 'PASS' : 'FAIL', `${x.passed}/${x.scored}`])));
  root.append(c);
}

// ---------- with vs without graph + retrieval components ----------
const row = el('div', 'row2'); root.append(row);
if (m.has_graph) {
  const c = card('Does the Neo4j graph help the answers?', 'Same questions answered from search hits only vs. search + graph.');
  term(c.firstChild, 'Change from graph');
  const lg = el('div', 'legend');
  const a = el('span'); a.append(el('span', 'dot pt before'), 'Without graph');
  const b = el('span'); b.append(el('span', 'dot pt after'), 'With graph');
  [a, b].forEach(s => s.firstChild.style.background = s === a ? 'var(--seq-light)' : 'var(--seq-dark)');
  lg.append(a, b); c.append(lg);
  const hd = el('div', 'dbh'); const hc = el('div'), hf = el('div'); hc.append(span('Accuracy')); hf.append(span('Faithfulness'));
  hd.append(el('div'), hc, hf); c.append(hd);
  const track = (pair, name, group) => {
    const t = el('div', 'dbt'); const [x0, x1] = pair;
    if (x0 == null || x1 == null) { t.append(el('span', 'dl', 'n/a')); return t; }
    const ln = el('div', 'link'); ln.style.left = pct(Math.min(x0, x1)); ln.style.width = (Math.abs(x1 - x0) * 100) + '%'; t.append(ln);
    [[x0, 'before', 'without graph'], [x1, 'after', 'with graph']].forEach(([v, cls, lab]) => {
      const p = el('div', 'pt ' + cls); p.style.left = pct(v); bindTip(p, () => [f2(v), `${name} ${lab}`, group]); t.append(p);
    });
    const d = el('span', 'dl', sign(x1 - x0)); const right = Math.max(x0, x1);
    if (right > 0.8) { d.style.right = (100 - Math.min(x0, x1) * 100 + 3) + '%'; } else { d.style.left = `calc(${pct(right)} + 12px)`; }
    t.append(d); return t;
  };
  D.compare.forEach(g => {
    const r = el('div', 'db'); const lab = el('div', 'lab', g.group); lab.append(' '); lab.append(el('small', null, `(${g.n})`));
    r.append(lab, track(g.accuracy, 'Accuracy', g.group), track(g.faithfulness, 'Faithfulness', g.group)); c.append(r);
  });
  c.append(tableView(['Questions', 'Accuracy without graph', 'Accuracy with graph', 'Faithfulness without graph', 'Faithfulness with graph'],
    D.compare.map(g => [g.group, g.accuracy[0], g.accuracy[1], g.faithfulness[0], g.faithfulness[1]])));
  row.append(c);
}
{
  const c = card(m.has_graph ? 'Retrieval components compared' : 'Chunk search scores', 'Each retrieval part scored on its own. Black tick = threshold.');
  const sm = el('div', 'sm');
  D.retrieval.forEach(p => {
    const box = el('div'); const h3 = el('h3'); h3.append(span(p.metric)); box.append(h3, axis(1));
    p.bars.forEach(b => box.append(barRow(b.component, null, b.value, p.threshold,
      () => [f2(b.value), `${b.component} · ${p.metric}`, `threshold ≥ ${p.threshold}`])));
    sm.append(box);
  });
  c.append(sm);
  c.append(tableView(['Metric', 'Component', 'Average'], D.retrieval.flatMap(p => p.bars.map(b => [p.metric, b.component, b.value]))));
  row.append(c);
}

// ---------- by question type ----------
{
  const c = card('Scores by question type', 'Average per type. Colour shows distance from the threshold: red = below, blue = at or above (darker = further).');
  term(c.firstChild, 'Question types');
  c.append(scaleLegend());
  const wrap = el('div', 'hmwrap'); const t = el('table', 'hm bt');
  const hr = el('tr'); hr.append(el('th')); D.by_type.columns.forEach((h, i) => hr.append(term(el('th', null, h), D.by_type.metrics[i]))); t.append(hr);
  D.by_type.rows.forEach(r => {
    const tr = el('tr'); const th = el('th', 'rl', r.type); th.append(el('span', 'muted', ` (${r.n})`)); tr.append(th);
    r.cells.forEach((x, i) => {
      const td = el('td', x.v == null ? 'na' : 'lv' + x.l, x.v == null ? '–' : f2(x.v));
      if (x.v != null) bindTip(td, () => [f2(x.v), `${r.type} · ${D.by_type.columns[i]}`, null]);
      tr.append(td);
    });
    t.append(tr);
  });
  wrap.append(t); c.append(wrap);
  c.append(tableView(['Type', ...D.by_type.columns], D.by_type.rows.map(r => [r.type, ...r.cells.map(x => x.v)])));
  root.append(c);
}

// ---------- every question x every metric ----------
{
  const H = D.heatmap;
  const c = card('Every question × every metric', 'Hover, focus (arrow keys) or click a cell to read the judge’s reason. “–” = not scored for that question type.');
  c.append(scaleLegend());
  const wrap = el('div', 'hmwrap'); const t = el('table', 'hm big');
  const tr0 = el('tr'); tr0.append(el('th'));
  let i = 0; while (i < H.questions.length) { let j = i; while (j < H.questions.length && H.questions[j].type === H.questions[i].type) j++; const th = el('th', null, H.questions[i].type); th.colSpan = j - i; tr0.append(th); i = j; }
  const tr1 = el('tr'); tr1.append(el('th')); H.questions.forEach(q => tr1.append(el('th', null, q.id)));
  t.append(tr0, tr1);
  const detail = el('div', 'detail'); detail.append(el('div', 'muted', 'Select a cell to see the question, score and reason here.'));
  let pinned = null; const grid = [];
  const show = (ri, qi) => {
    const r = H.rows[ri], q = H.questions[qi], x = H.cells[ri][qi];
    const dq = el('div', 'dq', `${q.id} · ${q.type} — ${q.q}`);
    const ok = x && !x.err && (r.lower ? x.v <= r.threshold : x.v >= r.threshold);
    const ds = el('div', 'ds'); ds.append(el('strong', null, x ? (x.err ? 'ERROR' : f2(x.v)) : 'not scored'), ` ${r.component} · ${r.metric} (threshold ${r.lower ? '≤' : '≥'} ${r.threshold})`);
    if (x && !x.err) { ds.append(' '); ds.append(statusChip(ok, ok ? 'PASS' : 'FAIL')); }
    detail.replaceChildren(dq, ds, el('div', 'dr', x ? x.r : 'This metric does not apply to this question type.'));
  };
  H.rows.forEach((r, ri) => {
    if (ri === 0 || H.rows[ri - 1].component !== r.component) { const g = el('tr'); const th = el('th', 'grp'); th.append(span(r.component)); th.colSpan = H.questions.length + 1; g.append(th); t.append(g); }
    const tr = el('tr'); const th = el('th', 'rl'); th.append(span(r.metric)); if (r.lower) th.append(' ↓'); tr.append(th);
    grid[ri] = [];
    H.cells[ri].forEach((x, qi) => {
      const td = el('td', x == null ? 'na' : x.err ? 'lv-3' : 'lv' + x.l, x == null ? '–' : '');
      td.tabIndex = ri === 0 && qi === 0 ? 0 : -1;
      const q = H.questions[qi];
      td.addEventListener('pointermove', e => { if (pinned == null) show(ri, qi); showTip(e.clientX, e.clientY, x == null ? 'not scored' : x.err ? 'ERROR' : f2(x.v), `${q.id} · ${r.component} · ${r.metric}`, 'click to pin the reason below'); });
      td.addEventListener('pointerleave', () => tip.hidden = true);
      td.addEventListener('click', () => { pinned = [ri, qi]; show(ri, qi); });
      td.addEventListener('focus', () => { show(ri, qi); });
      td.addEventListener('keydown', e => {
        const mv = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key]; if (!mv) return;
        e.preventDefault(); const nr = Math.max(0, Math.min(H.rows.length - 1, ri + mv[0])), nq = Math.max(0, Math.min(H.questions.length - 1, qi + mv[1]));
        td.tabIndex = -1; grid[nr][nq].tabIndex = 0; grid[nr][nq].focus();
      });
      grid[ri][qi] = td; tr.append(td);
    });
    t.append(tr);
  });
  wrap.append(t); c.append(wrap, detail);
  c.append(tableView(['Question', 'Component', 'Metric', 'Score', 'Reason'],
    H.rows.flatMap((r, ri) => H.cells[ri].map((x, qi) => x ? [H.questions[qi].id, r.component, r.metric, x.err ? 'ERROR' : x.v, x.r] : null).filter(Boolean)),
    'Show every score and reason as a table'));
  root.append(c);
}

// ---------- latency + graph health ----------
const row3 = el('div', 'row2'); root.append(row3);
{
  const c = card('Latency per question', m.has_graph
    ? 'Seconds, stacked: search, graph expansion, answer generation. Graph time is approximate (full retrieve minus a search-only call).'
    : 'Seconds, stacked: search, answer generation.');
  term(c.firstChild, 'Latency');
  const series = [['search', 'Search', 'var(--s1)'], ['graph', 'Graph expansion', 'var(--s2)'], ['generation', 'Generation', 'var(--s3)']]
    .filter(([k]) => D.latency.some(r => r[k] != null));
  const lg = el('div', 'legend');
  series.forEach(([k, name, col]) => {
    const avg = D.latency.reduce((a, r) => a + (r[k] || 0), 0) / Math.max(1, D.latency.length);
    const s = el('span'); const sw = el('span', 'sw'); sw.style.background = col; s.append(sw, `${name} (avg ${avg.toFixed(2)} s)`); lg.append(s);
  });
  c.append(lg);
  const max = Math.max(...D.latency.map(r => series.reduce((a, [k]) => a + (r[k] || 0), 0)));
  D.latency.forEach(r => {
    const total = series.reduce((a, [k]) => a + (r[k] || 0), 0);
    const line = el('div', 'lat'); const lab = el('div', null, r.id); lab.append(el('span', 'muted', ' ' + r.type));
    const st = el('div', 'stack'); st.style.width = (total / max * 100) + '%';
    series.forEach(([k, name, col]) => {
      if (!r[k]) return; const seg = el('div'); seg.style.flex = r[k] + ' 0 0'; seg.style.background = col;
      bindTip(seg, () => [r[k].toFixed(2) + ' s', `${r.id} · ${name}`, `total ${total.toFixed(2)} s`]); st.append(seg);
    });
    line.append(lab, st, el('div', 'val', total.toFixed(1) + ' s')); c.append(line);
  });
  c.append(tableView(['Question', 'Type', ...series.map(([, name]) => name + ' (s)')], D.latency.map(r => [r.id, r.type, ...series.map(([k]) => r[k])])));
  row3.append(c);
}
if (m.has_graph) {
  const h = D.health; const c = card('Neo4j graph health', 'Structure of the knowledge graph (Cypher checks at the end of the run).');
  term(c.firstChild, 'Graph health');
  if (!h.counts) { c.append(el('p', 'muted', 'No graph health data in this run.')); }
  else {
    const k = h.counts; const tiles = el('div', 'tiles');
    const tile = (label, value, note) => { const t = el('div', 'tile'); t.append(el('div', 'label', label), el('div', 'value', String(value))); if (note) t.append(el('div', 'note', note)); tiles.append(t); };
    tile('Documents', k['documents']); tile('Chunks', k['chunks'], `${k['chunks without entities']} without entities`);
    tile('Entities', k['entities'], `${k['isolated entities (no relation)']} with no relation (${Math.round(k['isolated entities (no relation)'] / k['entities'] * 100)}%)`);
    tile('Entity relations', k['entity relations']);
    tile('Relation types', k['relation types'], `${(k['entity relations'] / k['relation types']).toFixed(1)} relations per type — no fixed schema`);
    tile('Entity types', k['entity types'], `${k['entity types ignoring case']} ignoring case`);
    tile('Duplicate names', (h.duplicate_entity_names || []).length);
    c.append(tiles);
  }
  row3.append(c);
}

// ---------- ranking ----------
{
  const c = card('Questions ranked, worst first', 'Average quality over all metrics (lower-is-better metrics flipped), with the weakest metric and the judge’s reason.');
  const wrap = el('div', 'scroll'); const t = el('table', 'data');
  const hr = el('tr'); ['#', 'Question', 'Type', 'Avg quality', 'Failed', 'Weakest metric', 'Score', 'Reason'].forEach(x => hr.append(term(el('th', null, x), x))); t.append(hr);
  D.ranking.forEach((r, i) => {
    const tr = el('tr'); const q = el('td'); q.append(el('strong', null, r.id + ' '), r.question);
    tr.append(el('td', 'num', String(i + 1)), q, el('td', null, r.type), el('td', 'num', f2(r.quality)), el('td', 'num', `${r.failed}/${r.total}`),
      el('td', null, r.weakest), el('td', 'num', f2(r.score)), el('td', null, r.reason));
    t.append(tr);
  });
  wrap.append(t); c.append(wrap); root.append(c);
}
}

// ---------- all setups side by side ----------
function renderComparison(C, root) {
  const runs = C.runs, col = i => `var(--s${i + 1})`;
  const swatch = i => { const s = el('span', 'sw'); s.style.background = col(i); return s; };
  const legend = () => { const lg = el('div', 'legend'); runs.forEach((r, i) => { const s = el('span'); s.append(swatch(i), r.label); lg.append(s); }); return lg; };
  const sub = el('p', 'sub', 'Same questions and judge; each setup evaluated in its own run. ');
  runs.forEach((r, i) => { sub.append(span(r.label), ` ${r.file}${i < runs.length - 1 ? ' · ' : ''}`); });
  root.append(sub);

  if (C.findings.length) {
    const c = card('What the comparison shows', 'Generated from the scores. Each question is scored once by an LLM judge, so differences under about 0.05 are within noise.');
    const ul = el('ul', 'notes'); C.findings.forEach(f => ul.append(el('li', null, f))); c.append(ul); root.append(c);
  }

  { // headline numbers
    const c = card('Headline numbers', 'Best setup per row in bold. ↓ = lower is better.');
    const wrap = el('div', 'hmwrap'); const t = el('table', 'data');
    const hr = el('tr'); hr.append(el('th'));
    runs.forEach((r, i) => { const th = el('th'); th.append(swatch(i), r.label); hr.append(th); }); t.append(hr);
    C.kpis.forEach(k => {
      const tr = el('tr'); const th = el('th'); th.append(span(k.label, k.term)); if (k.lower) th.append(' ↓'); tr.append(th);
      k.values.forEach((v, i) => tr.append(el('td', 'num' + (i === k.best ? ' best' : ''),
        k.texts ? k.texts[i] : v == null ? '–' : k.unit ? `${v.toFixed(1)} ${k.unit}` : f2(v))));
      t.append(tr);
    });
    wrap.append(t); c.append(wrap); root.append(c);
  }

  { // every metric
    const c = card('Every metric, setups side by side', 'One bar per setup, black tick = threshold. “–” = does not apply to that setup (Azure AI Search only has no graph parts).');
    c.append(legend());
    const ax = axis(2); ax.classList.add('cmprow'); c.append(ax);
    let comp = null;
    C.metrics.forEach(x => {
      if (x.component !== comp) { comp = x.component; const h = el('div', 'comp'); h.append(span(comp)); c.append(h); }
      const r = el('div', 'brow hit cmprow');
      const lab = el('div', 'lab'); lab.append(span(x.metric)); if (x.lower) { lab.append(' '); lab.append(el('small', null, '(lower is better)')); }
      const tr = el('div', 'track multi'); if (runs.length > 3) tr.style.height = (8 + runs.length * 6) + 'px';
      x.values.forEach((v, i) => { if (!v) return; const b = el('div', 'bar'); b.style.width = pct(v.v); b.style.top = (4 + i * 6) + 'px'; b.style.background = col(i); tr.append(b); });
      const th = el('div', 'thr'); th.style.left = pct(x.threshold); tr.append(th);
      r.append(lab, tr, el('div', 'val', x.values.map(v => v ? f2(v.v) : '–').join(' · ')), el('div', 'stat', x.best != null ? 'best: ' + runs[x.best].short : ''));
      const detail = [`threshold ${x.lower ? '≤' : '≥'} ${x.threshold}`,
        ...x.values.map((v, i) => v ? `${runs[i].short} ${v.passed}/${v.scored} questions pass${v.note ? ' (' + v.note + ')' : ''}` : null).filter(Boolean)];
      bindTip(r, () => [x.values.map((v, i) => `${runs[i].short} ${v ? f2(v.v) : '–'}`).join(' · '), `${x.component} · ${x.metric}`, detail.join(' · ')]);
      c.append(r);
    });
    c.append(tableView(['Component', 'Metric', 'Threshold', ...runs.map(r => r.label), 'Best'],
      C.metrics.map(x => [x.component, x.metric, (x.lower ? '≤ ' : '≥ ') + x.threshold,
        ...x.values.map(v => v ? `${f2(v.v)} (${v.passed}/${v.scored} pass)` : '–'), x.best != null ? runs[x.best].label : '–'])));
    root.append(c);
  }

  // heat table: one row per item, one column per (metric, setup); cells = {v, l}
  const heatTable = (columns, rows, rowHead, onRow) => {
    const wrap = el('div', 'hmwrap'); const t = el('table', 'hm cmp');
    const h1 = el('tr'), h2 = el('tr'); h1.append(el('th')); h2.append(el('th'));
    columns.forEach(x => {
      const th = el('th'); th.append(span(x.label, x.term)); th.colSpan = runs.length; h1.append(th);
      runs.forEach((r, i) => { const s = el('th', 'sh'); s.append(swatch(i), r.abbr); h2.append(s); });
    });
    t.append(h1, h2);
    rows.forEach(row => {
      const tr = el('tr'); tr.append(rowHead(row));
      row.cells.forEach((per, ci) => per.forEach((x, ri) => {
        const td = el('td', (x.v == null ? 'na' : 'lv' + x.l) + (ri === 0 ? ' gs' : ''), x.v == null ? '–' : f2(x.v));
        td.addEventListener('pointermove', e => showTip(e.clientX, e.clientY, x.v == null ? 'not scored' : f2(x.v),
          `${columns[ci].label} · ${runs[ri].label}`, x.note || row.q || null));
        td.addEventListener('pointerleave', () => tip.hidden = true);
        tr.append(td);
      }));
      if (onRow) onRow(tr, row);
      t.append(tr);
    });
    wrap.append(t); return wrap;
  };

  { // by question type
    const B = C.by_type;
    const c = card('Scores by question type, per setup', 'One column per setup under each metric. Colour = distance from the threshold.');
    term(c.firstChild, 'Question types');
    c.append(legend(), scaleLegend());
    c.append(heatTable(B.columns, B.rows, row => { const th = el('th', 'rl', row.type); th.append(el('span', 'muted', ` (${row.n})`)); return th; }));
    c.append(tableView(['Type', 'Metric', ...runs.map(r => r.label)],
      B.rows.flatMap(row => B.columns.map((x, ci) => [row.type, x.label, ...row.cells[ci].map(v => v.v)]))));
    root.append(c);
  }

  { // every question
    const Q = C.questions;
    const c = card('Every question, per setup', 'Click a row (or focus it and press Enter) to read each setup’s answer and the final judge’s verdict.');
    c.append(legend(), scaleLegend());
    const detail = el('div', 'detail'); detail.append(el('div', 'muted', 'Select a question to compare the answers here.'));
    const show = q => {
      const ans = el('div', 'answers');
      runs.forEach((r, i) => {
        const d = el('div'); d.style.borderLeftColor = col(i);
        d.append(el('strong', null, r.label), el('div', 'ds', `Verdict: ${q.verdicts[i] ?? 'n/a'}`), el('div', null, q.answers[i] ?? '–'));
        if (q.reasons[i]) d.append(el('div', 'muted', 'Judge: ' + q.reasons[i]));
        ans.append(d);
      });
      detail.replaceChildren(el('div', 'dq', `${q.id} · ${q.type} — ${q.q}`), ans);
    };
    c.append(heatTable(Q.columns, Q.rows, q => { const th = el('th', 'rl', q.id); th.append(el('span', 'muted', ' ' + q.type)); return th; },
      (tr, q) => {
        tr.classList.add('qr'); tr.tabIndex = 0;
        tr.addEventListener('click', () => show(q));
        tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); show(q); } });
      }), detail);
    c.append(tableView(['Question', 'Type', 'Metric', ...runs.map(r => r.label)],
      Q.rows.flatMap(q => Q.columns.map((x, ci) => [q.id, q.type, x.label, ...q.cells[ci].map(v => v.v)]))));
    root.append(c);
  }

  const row = el('div', 'row2'); root.append(row);
  { // latency
    const c = card('Latency per setup', 'Average seconds per question (search + graph expansion + answer generation). Hover a bar for the split.');
    term(c.firstChild, 'Latency');
    const max = Math.max(0.001, ...C.latency.map(x => x.total ?? 0));
    C.latency.forEach((x, i) => {
      const line = el('div', 'lat'); const st = el('div', 'stack'); const b = el('div'); b.style.flex = '1 0 0'; b.style.background = col(i);
      st.append(b); st.style.width = pct((x.total ?? 0) / max);
      bindTip(st, () => [x.total == null ? 'n/a' : x.total.toFixed(2) + ' s', runs[i].label,
        ['search', 'graph', 'generation'].filter(k => x[k] != null).map(k => `${k} ${x[k].toFixed(2)} s`).join(' · ')]);
      line.append(el('div', null, runs[i].short), st, el('div', 'val', x.total == null ? 'n/a' : x.total.toFixed(1) + ' s'));
      c.append(line);
    });
    c.append(tableView(['Setup', 'Search (s)', 'Graph (s)', 'Generation (s)', 'Total (s)'],
      C.latency.map((x, i) => [runs[i].label, x.search, x.graph, x.generation, x.total])));
    row.append(c);
  }
  if (C.health.rows.length) {
    const c = card('Neo4j graph health per instance', 'The setups with a graph use different Neo4j instances, each built by its own ingest (entity extraction is an LLM call, so the graphs differ).');
    term(c.firstChild, 'Graph health');
    const t = el('table', 'data'); const hr = el('tr'); hr.append(el('th', null, 'Check'));
    C.health.runs.forEach(i => { const th = el('th'); th.append(swatch(i), runs[i].label); hr.append(th); }); t.append(hr);
    C.health.rows.forEach(r => { const tr = el('tr'); tr.append(el('td', null, r.check)); r.values.forEach(v => tr.append(el('td', 'num', v == null ? '–' : String(v)))); t.append(tr); });
    c.append(t); row.append(c);
  }
  if (C.cost) { // tokens and cost per question
    const K = C.cost, n = v => v == null ? '–' : Math.round(v).toLocaleString('en-US');
    const priced = K.runs.some(x => x && x.usd_per_1000 != null);
    const c = card('Tokens and cost per question', `Azure OpenAI tokens to answer one question (embedding + answer call), averaged over ${K.runs.find(Boolean).questions} questions. `
      + (priced ? `Prices per 1M tokens: embedding $${K.prices.embedding}, input $${K.prices.chat_input}, output $${K.prices.chat_output}.`
                : 'No chat price set: add PRICE_CHAT_INPUT_PER_1M and PRICE_CHAT_OUTPUT_PER_1M to .env and re-run python -m eval.compare for dollar figures.'));
    term(c.firstChild, 'Token cost');
    const series = [['chat_input', 'Answer input (prompt + retrieved context)', 'var(--seq-dark)'], ['chat_output', 'Answer output (incl. reasoning)', 'var(--seq-light)'],
                    ['embedding', 'Question embedding', 'var(--axis)']];
    const lg = el('div', 'legend'); series.forEach(([, name, colr]) => { const s = el('span'); const sw = el('span', 'sw'); sw.style.background = colr; s.append(sw, name); lg.append(s); }); c.append(lg);
    const max = Math.max(1, ...K.runs.map(x => x ? x.total : 0));
    K.runs.forEach((x, i) => {
      if (!x) return;
      const line = el('div', 'lat'); const lab = el('div'); lab.append(swatch(i), runs[i].short);
      const st = el('div', 'stack'); st.style.width = pct(x.total / max);
      series.forEach(([k, name, colr]) => {
        if (!x.tokens[k]) return; const seg = el('div'); seg.style.flex = x.tokens[k] + ' 0 0'; seg.style.background = colr;
        bindTip(seg, () => [n(x.tokens[k]) + ' tokens', `${runs[i].label} · ${name}`, k === 'chat_output' ? `of which reasoning ${n(x.tokens.reasoning)}` : null]); st.append(seg);
      });
      line.append(lab, st, el('div', 'val', n(x.total))); c.append(line);
    });
    c.append(tableView(['Setup', 'Embedding', 'Answer input', 'Answer output', 'of which reasoning', 'Total tokens', `Questions per ${n(K.budget)} tokens`, 'USD per 1,000 questions'],
      K.runs.map((x, i) => x ? [runs[i].label, n(x.tokens.embedding), n(x.tokens.chat_input), n(x.tokens.chat_output), n(x.tokens.reasoning), n(x.total), n(x.per_budget),
        x.usd_per_1000 == null ? 'price not set' : '$' + x.usd_per_1000.toFixed(2)] : [runs[i].label, '–', '–', '–', '–', '–', '–', '–']), 'Show as table'));
    c.append(el('p', 'muted', `Measured with python -m eval.cost (${K.file}), answer pipeline only. Prices: ${K.prices.source}. Cached-input discounts are not applied, so this is an upper bound. Not included: Azure AI Search and Neo4j hosting, which are billed per hour, not per token.`));
    root.append(c);
  }
}

// ---------- definitions and formulas ----------
function renderGuide(root) {
  const intro = card('How to read these reports');
  const ul = el('ul', 'notes');
  ['Every setup answers the same questions from eval/dataset.json, which holds only the questions: no reference answers are used anywhere. An LLM judge (DeepEval) scores each part of the pipeline separately, so you can see where an answer goes wrong: finding the chunks, the graph, or writing the answer.',
   'Accuracy is the headline number: a final LLM judge reads the question, answer, retrieved context and all metric scores and marks each answer correct, partially correct or incorrect. Accuracy = share judged correct. It is judge-estimated, not checked against known answers.',
   'Scores run from 0 to 1. Higher is better, except Bias and Toxicity, which are violation rates (lower is better, marked ↓).',
   'A metric passes when its average over the questions meets the threshold: ≥ 0.7 for most, ≤ 0.1 for Bias and Toxicity.',
   'Retrieval metrics (Contextual Relevancy, Contextual Precision) judge the retrieved text. Generation metrics (Faithfulness, Answer Relevancy, Citation Support, Graph Consistency, Accuracy) judge the answer.',
   'Each question is scored once by an LLM judge, so averages can move a few points between runs; treat differences under about 0.05 as noise.',
   'Dotted-underlined words on every tab show the definitions below when you hover or focus them.'].forEach(s => ul.append(el('li', null, s)));
  intro.append(ul); root.append(intro);
  [['Setup', 'The three setups'], ['Component', 'Components: which part of the pipeline is scored'], ['Metric', 'Metrics'],
   ['How it is scored', 'Scoring and other terms']].forEach(([kind, title]) => {
    const c = card(title); const grid = el('div', 'glgrid');
    Object.entries(G).filter(([, g]) => g.kind === kind).forEach(([name, g]) => {
      const d = el('div', 'gl'); d.append(el('h3', null, name), el('p', null, g.what));
      if (g.formula) d.append(el('span', 'formula', g.formula));
      if (g.how) d.append(el('p', 'muted', g.how));
      grid.append(d);
    });
    c.append(grid); root.append(c);
  });
}

select(location.hash.slice(1));
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
        p for p in (HERE / "results").glob("deepeval_*.json") if not p.stem.endswith(("_findings", "_cost")))
    print(f"Dashboard: {build_dashboard(src)}")
