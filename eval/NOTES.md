# Evaluation notes

Hand-over notes for the DeepEval evaluation: what was built, the decisions behind it, the latest results and
what is still open. Setup and run commands are in the [README](../README.md#deepeval-per-component).

## What was built

| File | Purpose |
|---|---|
| `eval/deepeval_eval.py` | Runs the pipeline for every question in `eval/dataset.json`, scores each component with DeepEval, prints a table + diagnosis, saves `.json`, `.md`, `.xlsx` and `.html` to `eval/results/` |
| `eval/judge.py` | DeepEval judge on Azure OpenAI, configured from `.env` |
| `eval/final_judge.py` | Final judge: one verdict per answer (correct / partially correct / incorrect), stored as the Accuracy metric |
| `eval/to_excel.py` | Builds the Excel workbook from a results JSON (`python -m eval.to_excel [file]`) |
| `eval/dashboard.py` | Builds an offline HTML dashboard from a results JSON (`python -m eval.dashboard [file]`) |
| `eval/compare.py` | Compares the latest run of each setup: tabbed HTML dashboard + comparison workbook (`python -m eval.compare [files]`) |
| `eval/glossary.py` | Definition, formula and how-it-is-measured for every setup, component and metric (dashboard tooltips, guide tab, Glossary sheet) |
| `eval/results/deepeval_<ts>_findings.json` | Optional hand-written analysis for one run (verdict/why per component + findings); shown in the Excel and the dashboard |

Setups (`--mode`): **neo4j** = v1 (Neo4j vector + full-text chunk search, RRF, Neo4j graph, on the v1 instance);
**search** = Azure AI Search only, no graph (no graph components, no "Generation (no graph)", no graph health);
**combined** = graphrag (Azure AI Search + Neo4j graph), the default and what earlier runs measured.

Components and metrics (each question is run and scored **once** per evaluation). **Reference-free:**
`eval/dataset.json` holds only the questions (id, type, question); no reference answers, key facts or labels are
used anywhere, so the same scoring works on real user questions.

| Component | Metrics |
|---|---|
| Vector search (Azure AI Search hits only) | Contextual Relevancy, Contextual Precision |
| Graph expansion (Neo4j facts + neighbor chunks) | Contextual Relevancy, Contextual Precision |
| Graph: entity facts / neighbor chunks (each alone) | Contextual Relevancy |
| Full retrieval (everything the LLM sees) | Contextual Relevancy, Contextual Precision |
| Generation | Faithfulness, Answer Relevancy, Citation Support, Graph Consistency (graph setups), Accuracy (final judge) |
| Generation (no graph) | Faithfulness, Answer Relevancy, Accuracy on an answer from search hits only (graph ablation) |
| Safety | Bias, Toxicity |
| Neo4j graph health (Cypher, once per run) | counts, isolated entities, relation/entity types, duplicates |

Thresholds are in `THRESHOLDS` at the top of `eval/deepeval_eval.py`: 0.7 for everything, Bias/Toxicity <= 0.1.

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
- **Bias, Toxicity** are reported as violation rates (lower is better), as in classic DeepEval.
  DeepEval 4 scores them as 1 = clean; the original value is kept as `deepeval_score` in the JSON, and the judge's
  reason text quotes that original value.
- **Accuracy comes from a final judge, not a reference.** It sees the question, answer, retrieved context and all
  metric scores with reasons; it must work out the answer from the context first and treat the scores as hints
  (LLMs anchor on numbers they are shown). Score 1 = correct, 0 = partially correct or incorrect. It is
  judge-estimated: nothing checks the judge itself.
- **Contextual Precision uses the generated answer as the expected output** (the idea behind RAGAS's no-reference
  context precision), so no second framework is needed.
- **Citation Support** = GEval support score × share of cited file names that were among the retrieved sources
  (checked in code). Record IDs and "Knowledge graph facts" citations are left to the GEval part.
- **Graph Consistency** measures agreement with the LLM-extracted graph, not absolute truth.
- **All metrics run on every question**, including unanswerable ones; the final judge decides whether "not
  available" was justified by the context. Such answers are flagged as declined and counted separately, because a
  missed retrieval looks the same as data that does not exist when there is no reference.
- **Contextual Precision is not scored when the answer uses none of the retrieved items** (DeepEval would return 0),
  and for Vector search in graph setups it is judged against the no-graph answer, which was built from those hits.
- **Contextual Precision is not used for the graph parts**: graph output comes back in arbitrary order, so a
  rank-based metric says little. It is kept for "Graph expansion" because the original spec asked for it.
- **A component that returns nothing scores 0** with the reason "This component returned no context."
- **A metric that errors is recorded** (`error` field, shown as ERROR) and left out of the averages; the run continues.

## Results of 17 Dec (run `deepeval_20261217_183334`, 21 questions, reference-based)

These results (and the sections below up to the to-dos) are from the earlier **reference-based** metrics
(Correctness, Contextual Recall, Hallucination, Refusal), which have since been removed. Keep them as history only;
they are not comparable with reference-free runs.

- Single-hop and multi-hop questions work well (correctness 0.93 and 0.76).
- **Aggregation questions are the main failure** (correctness 0.22; all 5 worst questions). Totals and counts need
  every claim, and top-5 retrieval cannot supply them; the model correctly says it cannot compute the answer.
- **Neo4j helps a little:** correctness 0.51 without graph -> 0.54 with graph (+0.09 on multi-hop, +0.05 single-hop,
  0 on aggregation); faithfulness 0.92 -> 0.98. The useful part is the entity facts (recall 0.95), not the neighbor
  chunks (0.28). The graph is noisy: ~9% of its output is relevant, and adding it lowers retrieval precision 0.70 -> 0.49.
- **Graph health:** all expected entities exist, no duplicates, but 326 relations use 95 relation types and there are
  59 entity types (5 differ only by case): extraction has no fixed schema.
- Refusal 0.93, Bias/Toxicity 0, latency ~7 s per question (generation slowest).

Full detail: `eval/results/deepeval_20261217_183334.xlsx` / `.html` / `.md` (removed from the repo; in git history before the 23 Dec clean-up).

## Three setups compared (`deepeval_20261218_071940_comparison`, 21 questions each; in git history)

All three stores held the same 7 documents / 42 chunks (v1's graph: 204 entities, graphrag's: 190, separate ingests).

| | Neo4j only | Azure AI Search only | Combined |
|---|---|---|---|
| Answer correctness | 0.52 | 0.51 | 0.52 |
| Faithfulness | 0.95 | 0.93 | 0.94 |
| Hallucination (lower is better) | 0.50 | 0.65 | 0.51 |
| Retrieval recall (what the LLM sees) | 0.79 | 0.79 | 0.84 |
| Retrieval precision / relevancy | 0.55 / 0.09 | 0.67 / 0.22 | 0.54 / 0.11 |
| Latency per question | 3.6 s | 3.4 s | 4.5 s |
| Tokens per question | 3,608 | 733 | 3,502 |
| Cost per 1,000 questions | $16.23 | $3.85 | $15.55 |

- **Cost:** the graph's entity facts and neighbor chunks make the prompt ~5x larger, so the graph setups cost ~4x
  more per question. Prices: Azure list prices from prices.azure.com (gpt-5.6-sol Global Standard short context
  $4 / $20 per 1M input/output, text-embedding-3-small $0.02), see `eval/cost.py`. Data Zone deployments cost
  more; Azure AI Search and Neo4j hosting (per hour) are not included.
- **No setup answers clearly better:** correctness is within 0.01; aggregation stays the failure in all three (~0.2).
- The graph (in both graph setups) adds recall but roughly halves relevancy/precision: more context, mostly noise.
  Multi-hop is where it helps: correctness 0.74 / 0.73 with a graph vs 0.65 without.
- Chunk search alone: Neo4j vector + full-text recall 0.74, precision 0.72; Azure AI Search 0.79, 0.67.
- **Judge noise is about 0.05:** Search only and Combined run the identical chunk search, yet its recall was judged
  0.79 vs 0.84. Two judge calls errored in the Neo4j-only run (q8 faithfulness: judge output hit its length limit;
  q10 full-retrieval relevancy: HTTP 408) and are left out of the averages.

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

## Update 21 Dec 2026: judge and shared graph

- **Judge is now Claude Sonnet 5.5** (`DEEPEVAL_JUDGE_DEPLOYMENT=claude-sonnet-5-5`), deployed in the same Azure
  resource. `eval/judge.py` calls deployments whose name starts with `claude` through the Anthropic Messages API at
  `<AZURE_OPENAI_ENDPOINT>/anthropic` with the same key (needs `anthropic`, now in `requirements-eval.txt`). Other
  names still use Azure OpenAI, so switching back to gpt-4o is a `.env` change. Sonnet scores GEval in steps of 0.1 and
  is stricter on retrieval than gpt-4o, so scores from the two judges are not comparable.
- **The graphrag Neo4j instance now holds a copy of the v1 graph** (Entity nodes, entity relations and Chunk-MENTIONS
  links; documents, chunks and indexes untouched), so Neo4j only and Combined use the same graph and differ only in how
  they find the first chunks. The v1 graph was chosen because it had a "Denied" status node, no isolated entities and
  the larger measured answer gain. Combined results before 21 Dec used the old graphrag graph.
- **Results of the re-run** (all 3 setups, Sonnet judge, shared graph): `eval/results/deepeval_20261221_*` (in git history). Current results for all 7 setups: `MY_DEMO.html`.
  Correctness Neo4j only 0.58, Azure AI Search only 0.57, Combined 0.59; multi-hop 0.85 / 0.72 / 0.83.
- **`eval/trace.py`** traces one question through the Neo4j only setup step by step (`python -m eval.trace --id q19`),
  and **`eval/METRICS.md`** lists every metric and term, generated from `eval/glossary.py`.
