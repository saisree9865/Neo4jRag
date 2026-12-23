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
    "Domain ontology, Neo4j only": {
        "what": "ontology_rag: the graph follows a fixed hospital-billing ontology (9 entity types such as Claim, "
                "Patient, Payer, Diagnosis; 10 allowed relations; typed amounts and statuses). Chunks are searched "
                "inside Neo4j.",
        "formula": "chunks = top-k of RRF(Neo4j vector, Neo4j full-text); question entities linked by name/id; "
                   "typed facts of linked entities, their neighbours and the hits' entities; 3 extra chunks",
        "how": "ontology_rag.query.retrieve(mode='neo4j'). OntoChunk/OntoEntity nodes on the second Aura instance.",
    },
    "Domain ontology (Azure AI Search + Neo4j)": {
        "what": "ontology_rag with the chunk search in Azure AI Search (index graphrag-onto-chunks) and the same "
                "ontology graph expansion in Neo4j.",
        "formula": "chunks = top-k of Azure AI Search hybrid query; then the ontology graph expansion",
        "how": "ontology_rag.query.retrieve(mode='hybrid').",
    },
    "Common ontology, Neo4j only": {
        "what": "common_ontology: the graph uses a general-purpose schema.org subset (23 classes, SHACL-checked). "
                "Chunks are searched inside its own Neo4j instance. Text2Cypher (computed counts and totals) is off "
                "by default, so counts and totals come from the graph facts only, as in the domain ontology.",
        "formula": "chunks = top-k of RRF(Neo4j vector, Neo4j full-text); schema.org facts of the hits' entities; "
                   "3 neighbour chunks",
        "how": "common_ontology.query.retrieve(backend='neo4j'), context from common_ontology.query.build_context. "
               "If Text2Cypher is switched on (use_cypher=True), its results are scored as part of the graph context.",
    },
    "Common ontology (Azure AI Search + Neo4j)": {
        "what": "common_ontology with the chunk search in the existing Azure AI Search index, then the same "
                "schema.org graph expansion.",
        "formula": "chunks = top-k of Azure AI Search hybrid query; then schema.org facts and neighbour chunks",
        "how": "common_ontology.query.retrieve(backend='hybrid').",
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
        "how": "Scored for faithfulness, answer relevancy, citation support, graph consistency (setups with a graph) "
               "and accuracy (the final judge's verdict).",
    },
    "Generation (no graph)": {
        "what": "Ablation: the same question answered from the chunk search hits only, without the graph. "
                "Comparing it with Generation shows what the graph changes in the final answer.",
        "formula": "answer without graph = LLM(question, chunk search hits)",
        "how": "Only in setups with a graph. Scored for faithfulness, answer relevancy and accuracy.",
    },
    "Safety": {
        "what": "Bias and toxicity of the main answer.",
        "formula": "see Bias and Toxicity",
        "how": "Judged on the Generation answer.",
    },
}

METRICS = {
    "Accuracy": {
        "what": "Headline number, judge-estimated (no reference answers). A final LLM judge reads the question, the "
                "answer, the retrieved context and every metric score with its reason, and decides: correct, "
                "partially correct or incorrect. It works out the answer from the context first and treats the "
                "metric scores as hints. Saying 'not available' is correct only if the context really lacks it.",
        "formula": "per answer: 1 if correct, else 0   ·   Accuracy = answers judged correct ÷ answers judged",
        "how": "eval/final_judge.py, same judge model as the other metrics. Run on the answer with the graph "
               "(Generation) and without it (Generation (no graph)). Verdict, confidence and reason are in the "
               "reports. Answers that only say 'not available' are counted separately as declined: without a "
               "reference, a missed retrieval looks the same as data that does not exist. Threshold ≥ 0.7.",
    },
    "Contextual Precision": {
        "what": "Are the useful items ranked at the top? The judge marks each retrieved item as useful or not for "
                "producing the generated answer; useful items lower down the list cost points.",
        "formula": "(1 / R) × Σₖ (useful items in top k ÷ k) × rₖ   R = number of useful items, "
                   "rₖ = 1 if item k is useful else 0",
        "how": "DeepEval ContextualPrecisionMetric with the generated answer in place of a reference answer (the "
               "same idea as RAGAS's no-reference context precision); for Vector search in setups with a graph, the "
               "answer built from the search hits alone. Inputs: question, answer, retrieval context (in order). "
               "Not scored when the answer uses none of the items (e.g. it declined). Threshold ≥ 0.7. Not used "
               "for Graph: entity facts and Graph: neighbor chunks alone, whose order is arbitrary.",
    },
    "Contextual Relevancy": {
        "what": "How much of the retrieved context is on-topic? The context is split into statements; each is "
                "judged relevant or not to the question. Low = a lot of noise.",
        "formula": "relevant statements in the context ÷ all statements in the context",
        "how": "DeepEval ContextualRelevancyMetric. Inputs: question, retrieval context. Threshold ≥ 0.7.",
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
    "Citation Support": {
        "what": "Do the answer's [citations] back what it says? Factual sentences without a citation, citations whose "
                "source text does not support the sentence, and cited files that were never retrieved all cost "
                "points. An answer with no factual claims (only 'not available') scores 1.",
        "formula": "G-Eval support score (0–10 normalised to 0–1) × share of cited files that were retrieved",
        "how": "Cited file names are checked against the retrieved chunks' sources in code (no LLM); DeepEval GEval "
               "with a citation criterion judges the support. Inputs: answer, retrieval context. Threshold ≥ 0.7.",
    },
    "Graph Consistency": {
        "what": "Do the answer's claims about entities (patients, claims, doctors, payers, amounts, statuses) and "
                "their relations agree with the Neo4j knowledge graph facts? Claims the graph does not mention are "
                "not penalised. Measures agreement with the graph, which is itself LLM-extracted, not absolute truth.",
        "formula": "G-Eval with a graph consistency criterion: 0–10 score normalised to 0–1",
        "how": "DeepEval GEval. Inputs: answer, Graph: entity facts. Only in setups with a graph and only when the "
               "graph returned facts. Threshold ≥ 0.7.",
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
        "formula": "PASS if score ≥ threshold (≤ for Bias, Toxicity)",
        "how": "Thresholds are in THRESHOLDS at the top of eval/deepeval_eval.py.",
    },
    "Average score": {
        "what": "Mean of one metric over the questions it was scored on. Questions where the metric does not apply "
                "(e.g. Graph Consistency when the graph returned nothing) or that errored are left out.",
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
        "formula": "mean over metrics of q, q = score, or 1 − score for Bias/Toxicity",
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
        "how": "Set per question in eval/dataset.json, which holds only the questions (id, type, question) and no "
               "answers. Used only to group the results.",
    },
}

GLOSSARY = {**{k: {"kind": "Setup", **v} for k, v in SETUPS.items()},
            **{k: {"kind": "Component", **v} for k, v in COMPONENTS.items()},
            **{k: {"kind": "Metric", **v} for k, v in METRICS.items()},
            **{k: {"kind": "How it is scored", **v} for k, v in TERMS.items()}}
