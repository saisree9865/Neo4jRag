# Common ontology (schema.org): question test, 2026-12-23 15:02

- RAG model: `gpt-5.6-sol`; questions from `eval/dataset.json`
- Check: `must_include` strings in the answer (unanswerable: the answer refuses). Full DeepEval scoring is a separate step.
- Hybrid chunk ids: 42 of 42 Azure AI Search chunk ids exist in the common-ontology instance (42 chunks there)

| Question | Type | Common ontology, Neo4j only | Common ontology, Azure AI Search + Neo4j |
|---|---|---|---|
| **q1** What does patient Olivia Brandt owe on claim C1013? | single-hop | [PASS](neo4j_only/q1.md) · 16.1 s · Cypher | [PASS](hybrid/q1.md) · 14.4 s · Cypher |
| **q2** Why was claim C1012 denied, and who is the patient? | single-hop | [PASS](neo4j_only/q2.md) · 15.2 s | [PASS](hybrid/q2.md) · 10.8 s |
| **q5** How many claims were denied, and what is the denial rate? | aggregation | [FAIL (missing '15.4')](neo4j_only/q5.md) · 16.0 s · Cypher | [FAIL (missing '15.4')](hybrid/q5.md) · 20.5 s · Cypher |
| **q9** What is the total amount paid by insurers? | aggregation | [PASS](neo4j_only/q9.md) · 15.2 s · Cypher | [PASS](hybrid/q9.md) · 13.7 s · Cypher |
| **q14** Which doctors have claims that were denied for missing prior authorization, and in which departments do they work? | multi-hop | [PASS](neo4j_only/q14.md) · 26.3 s · Cypher | [PASS](hybrid/q14.md) · 16.5 s · Cypher |
| **q20** What is Daniel Ortiz's home address? | unanswerable | [PASS (refused)](neo4j_only/q20.md) · 13.9 s | [PASS (refused)](hybrid/q20.md) · 10.5 s |

| Setup | Passed | Avg time | Avg tokens (in / out) |
|---|---|---|---|
| Common ontology, Neo4j only | 5 / 6 | 17.1 s | 5557 / 260 |
| Common ontology, Azure AI Search + Neo4j | 5 / 6 | 14.4 s | 5494 / 272 |
