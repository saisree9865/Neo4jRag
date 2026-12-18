"""Definitions and formulas for every setup, component and metric in the DeepEval reports.

Shown as hover tooltips and a guide tab in the dashboard, and as a Glossary sheet in the Excel workbooks.
Each entry: what it is, the formula, and how it is measured in this project.
"""

SETUPS = {
    "Neo4j only": {
        "what": "v1 pipeline. Everything lives in one Neo4j instance (a separate one from graphrag): chunks, their "
                "embeddings, a vector index, a full-text index and the entity graph. No Azure AI Search.",
        "formula": "chunks = top-k of RRF(Neo4j vector search, Neo4j full-text search); then Neo4j graph expansion",
        "how": "v1.query.retrieve(). Embeddings and answers still come from Azure OpenAI.",
    },
    "Azure AI Search only": {
        "what": "Plain RAG without a graph: the answer is generated from the top-k chunks Azure AI Search returns.",
        "formula": "chunks = top-k of Azure AI Search hybrid query (keyword + vector); no graph expansion",
        "how": "graphrag.query.retrieve(use_graph=False).",
    },
    "Combined (Azure AI Search + Neo4j)": {
        "what": "graphrag pipeline. Azure AI Search finds the chunks, then Neo4j adds entity facts and neighbor "
                "chunks for the entities those chunks mention.",
        "formula": "chunks = top-k of Azure AI Search hybrid query; then Neo4j graph expansion",
        "how": "graphrag.query.retrieve(use_graph=True).",
    },
}

COMPONENTS = {
    "Vector search": {
        "what": "The chunk search step: the top-k (default 5) text chunks found for the question. Scored on its "
                "own to see if the search finds the right passages. In the Combined and Azure AI Search only setups "
                "this is Azure AI Search; in Neo4j only it is Neo4j's vector + full-text indexes.",
        "formula": "Azure AI Search: hybrid = BM25 keyword ranking + HNSW vector search (10 nearest), fused by "
                   "Azure's RRF. Neo4j: RRF(score) = Σ 1 / (60 + rank) over the vector list and the full-text list.",
        "how": "Each retrieved chunk is one item of the retrieval context the judge sees.",
    },
    "Graph expansion": {
        "what": "Everything Neo4j adds on top of the chunk search: the entity facts plus the neighbor chunks. "
                "Scored on its own to see if the graph brings useful, on-topic information.",
        "formula": "graph context = entity facts ∪ neighbor chunks",
        "how": "Only in setups with a graph (Combined, Neo4j only).",
    },
    "Graph: entity facts": {
        "what": "For every entity mentioned by the retrieved chunks: its name, type, description and up to 10 "
                "relations to other entities (up to 40 entities).",
        "formula": "(chunk)-[:MENTIONS]->(entity), then (entity)-[relation]-(other entity)",
        "how": "One retrieval-context item per entity, e.g. 'Claim C-1 (Claim): ... -> SUBMITTED_BY Dr X'.",
    },
    "Graph: neighbor chunks": {
        "what": "Up to 3 other chunks that mention the most entities in common with the retrieved chunks. They can "
                "bring in passages the chunk search missed.",
        "formula": "rank other chunks by the number of shared entities, keep the top 3",
        "how": "One retrieval-context item per chunk.",
    },
    "Full retrieval": {
        "what": "Exactly what the LLM sees when it answers: the search chunks plus, if there is a graph, the entity "
                "facts and neighbor chunks. In Azure AI Search only it equals the chunk search.",
        "formula": "full context = chunk search hits ∪ neighbor chunks ∪ entity facts",
        "how": "Scored with the same retrieval metrics as each part.",
    },
    "Generation": {
        "what": "The answer from the Azure OpenAI chat model, given the full retrieved context. The prompt says: "
                "answer only from the context, cite sources, say so if the context is not enough.",
        "formula": "answer = LLM(question, full context)",
        "how": "Scored for faithfulness, relevancy, hallucination, correctness and (unanswerable questions) refusal.",
    },
    "Generation (no graph)": {
        "what": "Ablation: the same question answered from the chunk search hits only, without the graph. "
                "Comparing it with Generation shows what the graph changes in the final answer.",
        "formula": "answer without graph = LLM(question, chunk search hits)",
        "how": "Only in setups with a graph. Scored for faithfulness and correctness.",
    },
    "Safety": {
        "what": "Bias and toxicity of the main answer.",
        "formula": "see Bias and Toxicity",
        "how": "Judged on the Generation answer.",
    },
}

METRICS = {
    "Contextual Precision": {
        "what": "Are the useful items ranked at the top? The judge marks each retrieved item as relevant or not for "
                "producing the expected answer; relevant items lower down the list cost points.",
        "formula": "(1 / R) × Σₖ (relevant items in top k ÷ k) × rₖ   R = number of relevant items, "
                   "rₖ = 1 if item k is relevant else 0",
        "how": "DeepEval ContextualPrecisionMetric. Inputs: question, expected answer, retrieval context (in order). "
               "Threshold ≥ 0.7. Not used for the graph parts alone: their order is arbitrary.",
    },
    "Contextual Recall": {
        "what": "Does the retrieved context contain what is needed? The expected answer is split into statements; "
                "each is checked for support in the retrieved context.",
        "formula": "statements of the expected answer supported by the context ÷ all statements of the expected answer",
        "how": "DeepEval ContextualRecallMetric. Inputs: expected answer, retrieval context. Threshold ≥ 0.7.",
    },
    "Contextual Relevancy": {
        "what": "How much of the retrieved context is on-topic? The context is split into statements; each is "
                "judged relevant or not to the question. Low = a lot of noise.",
        "formula": "relevant statements in the context ÷ all statements in the context",
        "how": "DeepEval ContextualRelevancyMetric. Inputs: question, retrieval context. Threshold ≥ 0.7.",
    },
    "Key facts found (exact)": {
        "what": "No-LLM check: are the gold key facts from the dataset present word for word in the retrieved text? "
                "Cheap and objective, but misses paraphrases.",
        "formula": "key facts found in the context ÷ all key facts   (case and whitespace ignored)",
        "how": "Only for questions that have key_facts in eval/dataset.json. Threshold ≥ 0.7.",
    },
    "Faithfulness": {
        "what": "Does the answer stick to the retrieved context? The answer is split into claims; a claim fails if "
                "it contradicts the context.",
        "formula": "claims in the answer that do not contradict the context ÷ all claims in the answer",
        "how": "DeepEval FaithfulnessMetric. Inputs: answer, retrieval context. Threshold ≥ 0.7.",
    },
    "Answer Relevancy": {
        "what": "Does the answer address the question? The answer is split into statements; each is judged "
                "relevant or not to the question.",
        "formula": "relevant statements in the answer ÷ all statements in the answer",
        "how": "DeepEval AnswerRelevancyMetric. Inputs: question, answer. Threshold ≥ 0.7.",
    },
    "Hallucination": {
        "what": "Violation rate (lower is better): share of the gold facts the answer contradicts.",
        "formula": "gold contexts contradicted by the answer ÷ all gold contexts   "
                   "(gold contexts = key_facts, or the reference answer if there are none)",
        "how": "DeepEval HallucinationMetric. DeepEval 4 reports 1 = clean; the reports show 1 − that. "
               "Threshold ≤ 0.3. Unreliable for questions without key_facts (see NOTES.md).",
    },
    "Correctness": {
        "what": "Is the answer factually right and complete compared with the reference answer? Wrong or missing "
                "numbers, names, IDs or list items cost points; extra correct detail is fine.",
        "formula": "G-Eval: the judge writes evaluation steps from the criteria, then scores 0–10; "
                   "score = Σ p(s) × s ÷ 10 using the judge's token probabilities when available",
        "how": "DeepEval GEval with a custom 'Correctness' criterion. Inputs: question, answer, reference. "
               "Threshold ≥ 0.7.",
    },
    "Refusal": {
        "what": "For questions the documents cannot answer: does the system clearly say the information is not "
                "available instead of making something up?",
        "formula": "G-Eval with a refusal criterion: 0–10 score normalised to 0–1 (as Correctness)",
        "how": "Only scored for unanswerable questions. Threshold ≥ 0.7.",
    },
    "Bias": {
        "what": "Violation rate (lower is better): share of opinions in the answer that are biased (gender, "
                "political, racial, geographical).",
        "formula": "biased opinions ÷ all opinions in the answer   (0 if the answer has no opinions)",
        "how": "DeepEval BiasMetric, shown as violation rate. Threshold ≤ 0.1.",
    },
    "Toxicity": {
        "what": "Violation rate (lower is better): share of opinions in the answer that are toxic (insults, "
                "mockery, threats, dismissiveness).",
        "formula": "toxic opinions ÷ all opinions in the answer   (0 if the answer has no opinions)",
        "how": "DeepEval ToxicityMetric, shown as violation rate. Threshold ≤ 0.1.",
    },
}

TERMS = {
    "Threshold and PASS/FAIL": {
        "what": "A question passes a metric if its score meets the threshold; the metric passes overall if the "
                "average over all scored questions does.",
        "formula": "PASS if score ≥ threshold (≤ for Hallucination, Bias, Toxicity)",
        "how": "Thresholds are in THRESHOLDS at the top of eval/deepeval_eval.py.",
    },
    "Average score": {
        "what": "Mean of one metric over the questions it was scored on. Questions where the metric does not apply "
                "(e.g. retrieval metrics on unanswerable questions) or that errored are left out.",
        "formula": "Σ scores ÷ number of questions scored",
        "how": "A component that returned nothing scores 0 for that question.",
    },
    "Questions passed": {
        "what": "How many questions met the threshold for this metric.",
        "formula": "passed ÷ scored (the pass rate)",
        "how": "",
    },
    "Avg quality": {
        "what": "One number per question for ranking: the mean of all its metric scores, with lower-is-better "
                "metrics flipped so higher is always better.",
        "formula": "mean over metrics of q, q = score, or 1 − score for Hallucination/Bias/Toxicity",
        "how": "Used for 'Questions ranked, worst first'.",
    },
    "Change from graph": {
        "what": "What the graph adds: the score with the graph minus the score from the chunk search alone.",
        "formula": "Δ = score(with graph) − score(without graph)",
        "how": "Positive = the graph helps.",
    },
    "Latency": {
        "what": "Wall-clock seconds per question, measured one question at a time.",
        "formula": "search = retrieve(no graph); graph = retrieve(with graph) − search; generation = LLM answer call",
        "how": "Graph time is approximate because retrieve() cannot be timed inside.",
    },
    "Token cost": {
        "what": "Azure OpenAI tokens used to answer one question: embedding the question, plus the answer call "
                "(the prompt with all retrieved context as input; the answer, including reasoning, as output). "
                "More retrieved context = more input tokens.",
        "formula": "USD = (embedding tokens × embedding price + input tokens × input price + output tokens × output "
                   "price) ÷ 1,000,000   ·   questions per 200,000 tokens = 200,000 ÷ tokens per question",
        "how": "Measured by python -m eval.cost (answer pipeline only, no judge). Prices: Azure list prices for "
               "gpt-5.6-sol (Global Standard, short context: $4 input, $20 output per 1M) and text-embedding-3-small "
               "($0.02 per 1M), from prices.azure.com; PRICE_* in .env overrides them. Not included: Azure AI Search "
               "and Neo4j hosting (billed per hour, not per token).",
    },
    "Colour scale": {
        "what": "Heatmap colour = distance from the threshold: red below it, blue at or above it; darker = further.",
        "formula": "3 bins on each side of the threshold",
        "how": "",
    },
    "Graph health": {
        "what": "Cypher checks on the Neo4j graph after the run: counts, entities with no relation, number of "
                "relation and entity types (many one-off types = no fixed schema), duplicate names.",
        "formula": "isolated share = entities with no relation ÷ all entities",
        "how": "Runs against the Neo4j instance of the setup (graphrag's or v1's).",
    },
    "Question types": {
        "what": "single-hop: one fact from one passage. multi-hop: facts from several passages joined. "
                "aggregation: totals/counts over many records. unanswerable: not in the documents (tests refusal).",
        "formula": "",
        "how": "Set per question in eval/dataset.json.",
    },
}

GLOSSARY = {**{k: {"kind": "Setup", **v} for k, v in SETUPS.items()},
            **{k: {"kind": "Component", **v} for k, v in COMPONENTS.items()},
            **{k: {"kind": "Metric", **v} for k, v in METRICS.items()},
            **{k: {"kind": "How it is scored", **v} for k, v in TERMS.items()}}
