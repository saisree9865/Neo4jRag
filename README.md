# GraphRAG: Neo4j + Azure AI Search + Azure OpenAI

**Ingest:** files → chunks → Azure OpenAI extracts entities/relations → Neo4j graph (`Document-[:HAS_CHUNK]->Chunk-[:MENTIONS]->Entity-[:RELATED]->Entity`) and Azure AI Search index (text + vector + entity list).

**Query:** hybrid (BM25 + vector) search in Azure AI Search → expand hit chunks through Neo4j (entity facts, relations, neighbouring chunks) → Azure OpenAI answers with that context.

## Setup
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # fill in values
```
Neo4j (cloud): create a free instance at https://console.neo4j.io (AuraDB Free), download the credentials file shown once at creation, and copy the URI (`neo4j+s://...`) and password into `.env`. A local Neo4j Desktop also works (`neo4j://localhost:7687`).
If `*_API_KEY` is blank, `DefaultAzureCredential` is used (needs `Cognitive Services OpenAI User` and `Search Index Data Contributor` / `Search Service Contributor` roles).

## Run
```powershell
# put .pdf/.txt/.md files in .\data
python -m graphrag.ingest
python -m graphrag.query "Which teams depend on the billing service?"
```
Explore the graph in Neo4j Browser: `MATCH p=(:Entity)-[:RELATED]->(:Entity) RETURN p LIMIT 50`.

## Ontology-based KG-RAG (`ontology_rag/`)
Same documents, but the graph follows a fixed domain ontology (hospital billing and claims) instead of free-form extraction. [ontology_rag/ontology.py](ontology_rag/ontology.py) defines 9 entity types (Claim, Patient, Doctor, Department, Payer, Procedure, Diagnosis, DenialReason, Hospital), their typed properties (amounts, dates, status) and the 10 allowed relations. It drives the extraction prompt, validation (unknown types dropped, wrong relation names or directions repaired) and the Neo4j labels and relationship types. Nodes carry their type as a label (`:Claim`, `:Doctor`, ...) and use canonical ids (claim number, patient id, procedure and ICD codes, normalised names), so the same entity from different files becomes one node.

```powershell
python -m ontology_rag.ingest                  # chunk embeddings to Neo4j and Azure AI Search (--store neo4j|azure|both)
python -m ontology_rag.query --mode neo4j  --debug "Which doctors had claims denied for missing prior authorization?"
python -m ontology_rag.query --mode hybrid "..."   # chunk search in Azure AI Search instead of Neo4j
python -m ontology_rag.reset --yes             # removes only the ontology graph and its search index
python -m unittest tests.test_ontology         # ontology validation tests
```
At query time the question is linked to ontology entities (exact name or id, then a full-text name search), the graph is expanded from them and from the entities of the retrieved chunks, and typed facts such as `Claim C1004 (Claim): billed=1800.0, status=Denied -> BILLED_BY Dr. Anita Rao (Doctor)` are added to the context. `retrieve()` has the same `{hits, graph, extra}` shape as the other setups. Ontology nodes use their own labels (`OntoChunk`, `OntoEntity`, ...) and Azure index (`graphrag-onto-chunks`), so they sit next to the v1/v2 data in the same Neo4j instance (the second Aura instance by default; `ONTO_NEO4J=v2` for the main one). To change domain, replace `ENTITY_TYPES` and `RELATIONS`.

## Evaluation

### DeepEval (per component)
```powershell
pip install -r requirements.txt -r requirements-eval.txt
python -m eval.deepeval_eval --limit 3          # quick check
python -m eval.deepeval_eval                    # all questions, Combined setup (Azure AI Search + Neo4j)
python -m eval.deepeval_eval --mode baseline    # Neo4j only, Azure AI Search only and Combined, then a comparison
python -m eval.deepeval_eval --mode ontology    # the 4 ontology setups (domain and common, each Neo4j only and hybrid)
python -m eval.deepeval_eval --mode all         # all 7 setups, then a comparison
python -m eval.compare                     # rebuild the comparison from the latest run of each setup
python -m eval.cost                        # measure tokens per question for each setup, then rebuild the comparison
```
Token cost: `eval.cost` runs only the answer pipeline (no judge) and records the tokens Azure OpenAI reports. The comparison then shows tokens per question and questions per 200,000 tokens; set `PRICE_CHAT_INPUT_PER_1M` and `PRICE_CHAT_OUTPUT_PER_1M` (USD per 1M tokens, and optionally `PRICE_EMBEDDING_PER_1M`, default 0.02) in `.env` to also get dollars.
`--mode neo4j|search|combined|onto_neo4j|onto_hybrid|common_neo4j|common_hybrid` picks one setup. Running a group, or `python -m eval.compare` afterwards (it takes the latest run of each setup), also writes `deepeval_<timestamp>_comparison.html` / `.xlsx`: one tab per setup, a Comparison tab (every metric side by side, by question type, per question with each setup's answer, latency, graph health) and a Metric guide tab with the definition and formula of every setup, component and metric (also shown when you hover a dotted-underlined word, and in the Glossary sheet). Definitions live in [eval/glossary.py](eval/glossary.py).

Scores each part of the pipeline separately with [DeepEval](https://deepeval.com) and an LLM judge from `.env`. **No reference answers are used:** [eval/dataset.json](eval/dataset.json) holds only the questions (id, type, question), so the same scoring works on real user questions.

| Component | What is scored | Metrics |
|---|---|---|
| Vector search (Azure AI Search) | search hits only | Contextual Relevancy, Contextual Precision |
| Graph expansion (Neo4j) | graph facts + neighbor chunks only | Contextual Relevancy, Contextual Precision |
| Graph: entity facts / neighbor chunks | each part of the graph output alone | Contextual Relevancy |
| Full retrieval | everything the LLM sees | Contextual Relevancy, Contextual Precision |
| Generation (Azure OpenAI) | the answer | Faithfulness, Answer Relevancy, Citation Support, Graph Consistency (graph setups), **Accuracy** |
| Generation (no graph) | an answer from search hits only | Faithfulness, Answer Relevancy, Accuracy (shows what the graph changes) |
| Safety | the answer | Bias, Toxicity |

**Accuracy** is the headline number: a final judge ([eval/final_judge.py](eval/final_judge.py)) reads the question, the answer, the retrieved context and every metric score with its reason, and marks the answer correct, partially correct or incorrect. Accuracy = share of answers judged correct (judge-estimated). Contextual Precision uses the generated answer in place of a reference answer. Citation Support checks in code that cited files were retrieved, and a GEval criterion judges whether the cited text backs each sentence. Graph Consistency (GEval) checks the answer against the Neo4j entity facts. Cypher graph-health checks (relation and entity types, isolated entities, duplicates) run too.

It prints a pass/fail table (thresholds in `THRESHOLDS` at the top of [eval/deepeval_eval.py](eval/deepeval_eval.py)), a plain-English diagnosis (which component is the weak link, whether the graph helps, slowest component), averages per question type and the 5 worst questions. Every score and reason is saved to `eval/results/deepeval_<timestamp>.json`, a Markdown report (`.md`) and an Excel workbook (`.xlsx`: component summary, one row per question with every score and reason, question ranking, Neo4j and graph-health sheets). `python -m eval.to_excel [results.json]` rebuilds the Excel file. An offline HTML dashboard (`.html`: scorecard vs thresholds, with vs without graph, retrieval components, per-type and per-question heatmaps with the judge's reasons, latency, Neo4j graph health) is written too; `python -m eval.dashboard [results.json]` rebuilds it. See [eval/NOTES.md](eval/NOTES.md) for decisions, latest results and open to-dos.
- Optional `.env` settings: `DEEPEVAL_JUDGE_DEPLOYMENT` (judge deployment, default the chat deployment), `DEEPEVAL_JUDGE_MODEL` (its model name, e.g. `gpt-4o`, if the deployment name is not a model name).
- Bias and Toxicity are shown as violation rates (lower is better).
- Search and graph latency come from timing `retrieve()` without and with the graph.
- Telemetry is turned off (`DEEPEVAL_TELEMETRY_OPT_OUT=YES`) and nothing is sent to Confident AI.
- A full run makes many judge calls (several minutes with a reasoning model). Use `--workers` to change how many questions are scored at once.
