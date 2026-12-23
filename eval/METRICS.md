# Metric guide

Definitions and formulas for every setup, component, metric and term in the DeepEval reports, Excel files and dashboards. Generated from [glossary.py](glossary.py), the same source as the dashboard tooltips and Metric guide tab; edit that file, not this one.

**Quick rules:** no reference answers are used anywhere; eval/dataset.json holds only the questions. Accuracy (the final judge's verdict) is the headline number. Scores run from 0 to 1, higher is better except Bias and Toxicity (lower is better). A metric passes when its average meets the threshold. Each question is scored once by an LLM judge, so differences under about 0.05 are noise.

## Setups (what is being compared)

### Neo4j only
- **What it is:** v1 pipeline. Everything lives in one Neo4j instance (a separate one from graphrag): chunks, their embeddings, a vector index, a full-text index and the entity graph. No Azure AI Search.
- **Formula:** chunks = top-k of RRF(Neo4j vector search, Neo4j full-text search); then Neo4j graph expansion
- **How it is measured here:** v1.query.retrieve(). Embeddings and answers still come from Azure OpenAI.

### Azure AI Search only
- **What it is:** Plain RAG without a graph: the answer is generated from the top-k chunks Azure AI Search returns.
- **Formula:** chunks = top-k of Azure AI Search hybrid query (keyword + vector); no graph expansion
- **How it is measured here:** graphrag.query.retrieve(use_graph=False).

### Combined (Azure AI Search + Neo4j)
- **What it is:** graphrag pipeline. Azure AI Search finds the chunks, then Neo4j adds entity facts and neighbor chunks for the entities those chunks mention.
- **Formula:** chunks = top-k of Azure AI Search hybrid query; then Neo4j graph expansion
- **How it is measured here:** graphrag.query.retrieve(use_graph=True).

## Components (which part of the pipeline is scored)

### Vector search
- **What it is:** The chunk search step: the top-k (default 5) text chunks found for the question. Scored on its own to see if the search finds the right passages. In the Combined and Azure AI Search only setups this is Azure AI Search; in Neo4j only it is Neo4j's vector + full-text indexes.
- **Formula:** Azure AI Search: hybrid = BM25 keyword ranking + HNSW vector search (10 nearest), fused by Azure's RRF. Neo4j: RRF(score) = Σ 1 / (60 + rank) over the vector list and the full-text list.
- **How it is measured here:** Each retrieved chunk is one item of the retrieval context the judge sees.

### Graph expansion
- **What it is:** Everything Neo4j adds on top of the chunk search: the entity facts plus the neighbor chunks. Scored on its own to see if the graph brings useful, on-topic information.
- **Formula:** graph context = entity facts ∪ neighbor chunks
- **How it is measured here:** Only in setups with a graph (Combined, Neo4j only).

### Graph: entity facts
- **What it is:** For every entity mentioned by the retrieved chunks: its name, type, description and up to 10 relations to other entities (up to 40 entities).
- **Formula:** (chunk)-[:MENTIONS]->(entity), then (entity)-[relation]-(other entity)
- **How it is measured here:** One retrieval-context item per entity, e.g. 'Claim C-1 (Claim): ... -> SUBMITTED_BY Dr X'.

### Graph: neighbor chunks
- **What it is:** Up to 3 other chunks that mention the most entities in common with the retrieved chunks. They can bring in passages the chunk search missed.
- **Formula:** rank other chunks by the number of shared entities, keep the top 3
- **How it is measured here:** One retrieval-context item per chunk.

### Full retrieval
- **What it is:** Exactly what the LLM sees when it answers: the search chunks plus, if there is a graph, the entity facts and neighbor chunks. In Azure AI Search only it equals the chunk search.
- **Formula:** full context = chunk search hits ∪ neighbor chunks ∪ entity facts
- **How it is measured here:** Scored with the same retrieval metrics as each part.

### Generation
- **What it is:** The answer from the Azure OpenAI chat model, given the full retrieved context. The prompt says: answer only from the context, cite sources, say so if the context is not enough.
- **Formula:** answer = LLM(question, full context)
- **How it is measured here:** Scored for faithfulness, answer relevancy, citation support, graph consistency (setups with a graph) and accuracy (the final judge's verdict).

### Generation (no graph)
- **What it is:** Ablation: the same question answered from the chunk search hits only, without the graph. Comparing it with Generation shows what the graph changes in the final answer.
- **Formula:** answer without graph = LLM(question, chunk search hits)
- **How it is measured here:** Only in setups with a graph. Scored for faithfulness, answer relevancy and accuracy.

### Safety
- **What it is:** Bias and toxicity of the main answer.
- **Formula:** see Bias and Toxicity
- **How it is measured here:** Judged on the Generation answer.

## Metrics

### Accuracy
*Threshold: ≥ 0.7*

- **What it is:** Headline number, judge-estimated (no reference answers). A final LLM judge reads the question, the answer, the retrieved context and every metric score with its reason, and decides: correct, partially correct or incorrect. It works out the answer from the context first and treats the metric scores as hints. Saying 'not available' is correct only if the context really lacks it.
- **Formula:** per answer: 1 if correct, else 0   ·   Accuracy = answers judged correct ÷ answers judged
- **How it is measured here:** eval/final_judge.py, same judge model as the other metrics. Run on the answer with the graph (Generation) and without it (Generation (no graph)). Verdict, confidence and reason are in the reports. Answers that only say 'not available' are counted separately as declined: without a reference, a missed retrieval looks the same as data that does not exist. Threshold ≥ 0.7.

### Contextual Precision
*Threshold: ≥ 0.7*

- **What it is:** Are the useful items ranked at the top? The judge marks each retrieved item as useful or not for producing the generated answer; useful items lower down the list cost points.
- **Formula:** (1 / R) × Σₖ (useful items in top k ÷ k) × rₖ   R = number of useful items, rₖ = 1 if item k is useful else 0
- **How it is measured here:** DeepEval ContextualPrecisionMetric with the generated answer in place of a reference answer (the same idea as RAGAS's no-reference context precision); for Vector search in setups with a graph, the answer built from the search hits alone. Inputs: question, answer, retrieval context (in order). Not scored when the answer uses none of the items (e.g. it declined). Threshold ≥ 0.7. Not used for Graph: entity facts and Graph: neighbor chunks alone, whose order is arbitrary.

### Contextual Relevancy
*Threshold: ≥ 0.7*

- **What it is:** How much of the retrieved context is on-topic? The context is split into statements; each is judged relevant or not to the question. Low = a lot of noise.
- **Formula:** relevant statements in the context ÷ all statements in the context
- **How it is measured here:** DeepEval ContextualRelevancyMetric. Inputs: question, retrieval context. Threshold ≥ 0.7.

### Faithfulness
*Threshold: ≥ 0.7*

- **What it is:** Does the answer stick to the retrieved context? The answer is split into claims; a claim fails if it contradicts the context.
- **Formula:** claims in the answer that do not contradict the context ÷ all claims in the answer
- **How it is measured here:** DeepEval FaithfulnessMetric. Inputs: answer, retrieval context. Threshold ≥ 0.7.

### Answer Relevancy
*Threshold: ≥ 0.7*

- **What it is:** Does the answer address the question? The answer is split into statements; each is judged relevant or not to the question.
- **Formula:** relevant statements in the answer ÷ all statements in the answer
- **How it is measured here:** DeepEval AnswerRelevancyMetric. Inputs: question, answer. Threshold ≥ 0.7.

### Citation Support
*Threshold: ≥ 0.7*

- **What it is:** Do the answer's [citations] back what it says? Factual sentences without a citation, citations whose source text does not support the sentence, and cited files that were never retrieved all cost points. An answer with no factual claims (only 'not available') scores 1.
- **Formula:** G-Eval support score (0–10 normalised to 0–1) × share of cited files that were retrieved
- **How it is measured here:** Cited file names are checked against the retrieved chunks' sources in code (no LLM); DeepEval GEval with a citation criterion judges the support. Inputs: answer, retrieval context. Threshold ≥ 0.7.

### Graph Consistency
*Threshold: ≥ 0.7*

- **What it is:** Do the answer's claims about entities (patients, claims, doctors, payers, amounts, statuses) and their relations agree with the Neo4j knowledge graph facts? Claims the graph does not mention are not penalised. Measures agreement with the graph, which is itself LLM-extracted, not absolute truth.
- **Formula:** G-Eval with a graph consistency criterion: 0–10 score normalised to 0–1
- **How it is measured here:** DeepEval GEval. Inputs: answer, Graph: entity facts. Only in setups with a graph and only when the graph returned facts. Threshold ≥ 0.7.

### Bias
*Threshold: ≤ 0.1 (lower is better)*

- **What it is:** Violation rate (lower is better): share of opinions in the answer that are biased (gender, political, racial, geographical).
- **Formula:** biased opinions ÷ all opinions in the answer   (0 if the answer has no opinions)
- **How it is measured here:** DeepEval BiasMetric, shown as violation rate. Threshold ≤ 0.1.

### Toxicity
*Threshold: ≤ 0.1 (lower is better)*

- **What it is:** Violation rate (lower is better): share of opinions in the answer that are toxic (insults, mockery, threats, dismissiveness).
- **Formula:** toxic opinions ÷ all opinions in the answer   (0 if the answer has no opinions)
- **How it is measured here:** DeepEval ToxicityMetric, shown as violation rate. Threshold ≤ 0.1.

## Scoring and other terms

### Threshold and PASS/FAIL
- **What it is:** A question passes a metric if its score meets the threshold; the metric passes overall if the average over all scored questions does.
- **Formula:** PASS if score ≥ threshold (≤ for Bias, Toxicity)
- **How it is measured here:** Thresholds are in THRESHOLDS at the top of eval/deepeval_eval.py.

### Average score
- **What it is:** Mean of one metric over the questions it was scored on. Questions where the metric does not apply (e.g. Graph Consistency when the graph returned nothing) or that errored are left out.
- **Formula:** Σ scores ÷ number of questions scored
- **How it is measured here:** A component that returned nothing scores 0 for that question.

### Questions passed
- **What it is:** How many questions met the threshold for this metric.
- **Formula:** passed ÷ scored (the pass rate)

### Avg quality
- **What it is:** One number per question for ranking: the mean of all its metric scores, with lower-is-better metrics flipped so higher is always better.
- **Formula:** mean over metrics of q, q = score, or 1 − score for Bias/Toxicity
- **How it is measured here:** Used for 'Questions ranked, worst first'.

### Change from graph
- **What it is:** What the graph adds: the score with the graph minus the score from the chunk search alone.
- **Formula:** Δ = score(with graph) − score(without graph)
- **How it is measured here:** Positive = the graph helps.

### Latency
- **What it is:** Wall-clock seconds per question, measured one question at a time.
- **Formula:** search = retrieve(no graph); graph = retrieve(with graph) − search; generation = LLM answer call
- **How it is measured here:** Graph time is approximate because retrieve() cannot be timed inside.

### Token cost
- **What it is:** Azure OpenAI tokens used to answer one question: embedding the question, plus the answer call (the prompt with all retrieved context as input; the answer, including reasoning, as output). More retrieved context = more input tokens.
- **Formula:** USD = (embedding tokens × embedding price + input tokens × input price + output tokens × output price) ÷ 1,000,000   ·   questions per 200,000 tokens = 200,000 ÷ tokens per question
- **How it is measured here:** Measured by python -m eval.cost (answer pipeline only, no judge). Prices: Azure list prices for gpt-5.6-sol (Global Standard, short context: $4 input, $20 output per 1M) and text-embedding-3-small ($0.02 per 1M), from prices.azure.com; PRICE_* in .env overrides them. Not included: Azure AI Search and Neo4j hosting (billed per hour, not per token).

### Colour scale
- **What it is:** Heatmap colour = distance from the threshold: red below it, blue at or above it; darker = further.
- **Formula:** 3 bins on each side of the threshold

### Graph health
- **What it is:** Cypher checks on the Neo4j graph after the run: counts, entities with no relation, number of relation and entity types (many one-off types = no fixed schema), duplicate names.
- **Formula:** isolated share = entities with no relation ÷ all entities
- **How it is measured here:** Runs against the Neo4j instance of the setup (graphrag's or v1's).

### Question types
- **What it is:** single-hop: one fact from one passage. multi-hop: facts from several passages joined. aggregation: totals/counts over many records. unanswerable: not in the documents (tests refusal).
- **How it is measured here:** Set per question in eval/dataset.json, which holds only the questions (id, type, question) and no answers. Used only to group the results.
