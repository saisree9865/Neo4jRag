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

## Evaluation
```powershell
python -m eval.run_eval            # all questions, both modes
python -m eval.run_eval --limit 3  # quick check
```
Compares a **vector_only** baseline (Azure AI Search hybrid) against **graphrag** (plus Neo4j expansion) on [eval/dataset.json](eval/dataset.json) (single-hop, multi-hop, aggregation, unanswerable). Metrics:
- `context_recall`: share of gold `key_facts` found in the retrieved context (deterministic, measures retrieval).
- `answer_match`: share of `must_include` strings found in the answer (deterministic).
- `correctness` / `faithfulness`: LLM-judge scores from 0 to 1 (answer vs reference; answer vs context).
- `latency_s`: seconds for retrieve + generate.

Per-question results are saved in `eval/results/`.

**RAGAS (optional):** `python -m eval.run_eval --ragas` adds a second table scored by [RAGAS](https://docs.ragas.io): faithfulness, context recall, context precision, factual correctness and response relevancy, for both modes. It uses your Azure OpenAI chat deployment as judge (override with `RAGAS_JUDGE_DEPLOYMENT`, ideally a non-reasoning model) and the embedding deployment. It makes many model calls, so try `--limit 3` first. Add your own questions to the dataset; use the exact wording from your documents in `key_facts`. Faithfulness and correctness come from the same model as the answers, so treat them as indicative. Latency is noisy when run in parallel.
