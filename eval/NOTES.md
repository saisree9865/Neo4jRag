# Evaluation notes

Hand-over notes for the DeepEval evaluation: what was built, the decisions behind it, the latest results and
what is still open. Setup and run commands are in the [README](../README.md#deepeval-per-component).

## What was built

| File | Purpose |
|---|---|
| `eval/deepeval_eval.py` | Runs the pipeline for every question in `eval/dataset.json`, scores each component with DeepEval, prints a table + diagnosis, saves `.json`, `.md`, `.xlsx` and `.html` to `eval/results/` |
| `eval/judge.py` | DeepEval judge on Azure OpenAI, configured from `.env` |
| `eval/to_excel.py` | Builds the Excel workbook from a results JSON (`python -m eval.to_excel [file]`) |
| `eval/dashboard.py` | Builds an offline HTML dashboard from a results JSON (`python -m eval.dashboard [file]`) |
| `eval/results/deepeval_<ts>_findings.json` | Optional hand-written analysis for one run (verdict/why per component + findings); shown in the Excel and the dashboard |

Components and metrics (each question is run and scored **once** per evaluation):

| Component | Metrics |
|---|---|
| Vector search (Azure AI Search hits only) | Contextual Precision, Recall, Relevancy; Key facts found (exact) |
| Graph expansion (Neo4j facts + neighbor chunks) | Contextual Precision, Recall, Relevancy; Key facts found (exact) |
| Graph: entity facts / neighbor chunks (each alone) | Contextual Recall, Relevancy (+ Key facts for entity facts) |
| Full retrieval (everything the LLM sees) | Contextual Precision, Recall, Relevancy; Key facts found (exact) |
| Generation | Faithfulness, Answer Relevancy, Hallucination, GEval Correctness, GEval Refusal (unanswerable only) |
| Generation (no graph) | Faithfulness, GEval Correctness on an answer from search hits only (graph ablation) |
| Safety | Bias, Toxicity |
| Neo4j graph health (Cypher, once per run) | counts, isolated entities, relation/entity types, duplicates, expected entities from `data/claims.csv` (skipped if the file is missing) |

Thresholds are in `THRESHOLDS` at the top of `eval/deepeval_eval.py`: 0.7 for everything, Hallucination <= 0.3,
Bias/Toxicity <= 0.1.

## Decisions and why

- **Models:** answers from `AZURE_OPENAI_CHAT_DEPLOYMENT` (gpt-5.6-sol); judge from `DEEPEVAL_JUDGE_DEPLOYMENT`
  (gpt-4o). With gpt-5.6-sol as judge, scoring took ~5 min per question and some metrics timed out; gpt-4o takes
  ~25 s per question.
- **Results stay local:** `DEEPEVAL_TELEMETRY_OPT_OUT=YES` is set before DeepEval is imported; no Confident AI.
- **`graphrag/*` is not modified.** Consequences:
  - `context_pieces()` used by the eval is defined in `eval/deepeval_eval.py` (one item per passage and per graph
    fact), not the newer `graphrag.query.context_pieces` (which puts all graph facts in one item).
  - Search and graph latency cannot be timed separately inside `retrieve()`. Search time = `retrieve(use_graph=False)`;
    graph time = `retrieve(use_graph=True)` minus that, so it is approximate (can show 0.0).
- **Hallucination, Bias, Toxicity** are reported as violation rates (lower is better), as in classic DeepEval.
  DeepEval 4 scores them as 1 = clean; the original value is kept as `deepeval_score` in the JSON, and the judge's
  reason text quotes that original value.
- **Retrieval metrics are skipped for unanswerable questions** (nothing to retrieve); Refusal is scored only for them.
- **Contextual Precision is not used for the graph parts**: graph output comes back in arbitrary order, so a
  rank-based metric says little. It is kept for "Graph expansion" because the original spec asked for it.
- **A component that returns nothing scores 0** with the reason "This component returned no context."
- **A metric that errors is recorded** (`error` field, shown as ERROR) and left out of the averages; the run continues.

## Latest results (run `deepeval_20261217_183334`, 21 questions)

- Single-hop and multi-hop questions work well (correctness 0.93 and 0.76).
- **Aggregation questions are the main failure** (correctness 0.22; all 5 worst questions). Totals and counts need
  every claim, and top-5 retrieval cannot supply them; the model correctly says it cannot compute the answer.
- **Neo4j helps a little:** correctness 0.51 without graph -> 0.54 with graph (+0.09 on multi-hop, +0.05 single-hop,
  0 on aggregation); faithfulness 0.92 -> 0.98. The useful part is the entity facts (recall 0.95), not the neighbor
  chunks (0.28). The graph is noisy: ~9% of its output is relevant, and adding it lowers retrieval precision 0.70 -> 0.49.
- **Graph health:** all expected entities exist, no duplicates, but 326 relations use 95 relation types and there are
  59 entity types (5 differ only by case): extraction has no fixed schema.
- Refusal 0.93, Bias/Toxicity 0, latency ~7 s per question (generation slowest).

Full detail: `eval/results/deepeval_20261217_183334.xlsx` / `.html` / `.md`.

## Known limitations and open to-dos

1. **Misleading diagnosis line.** "Retrieval is good but correctness is low: LLM answers wrong" fires because average
   recall looks fine, but the real cause is aggregation questions lacking data. The rule should look per question type.
2. **Hallucination is unreliable for questions without `key_facts`** (8 aggregation questions): it is judged against
   the short reference answer, so an honest "I cannot compute this" counts as hallucinating. Option: skip it for
   those questions, or judge against the retrieved context.
3. **The dashboard was checked in a headless Edge render only** (all sections draw, no script errors); not yet
   reviewed in dark mode or at narrow widths.
4. **Graph-health expected entities need `data/claims.csv`,** which was removed from the repo when documents moved to
   Azure Blob Storage. The check is skipped without it; it could read the CSV from Blob instead.
5. **Not yet re-run after the upstream changes** (Blob ingestion, new chunking, real relation types). Re-ingest, then
   re-run the eval to compare with the numbers above.
6. **`pip install -r requirements-eval.txt`** has not been tested as a single command on a clean machine.
7. Suggested extra metrics not yet added: exact `must_include` answer check (free), false-refusal rate on answerable
   questions, PII leakage (patient data), citation checks, token cost.
8. Only 21 questions (3 single-hop); each scored once with an LLM judge, so scores can move a few points between runs.
9. Possible fix for aggregation (needs a change in `graphrag/`): answer totals/counts with Cypher over the graph
   instead of retrieved text.
