# Common ontology: Knowledge Graph-enhanced RAG with schema.org

Approach 1 of the ontology experiment. The knowledge graph is built with a **common** (general-purpose) ontology,
a subset of [schema.org](https://schema.org), and queried two ways: **Neo4j only** and **Azure AI Search + Neo4j**.
It has its own Neo4j Aura instance (`NEO4J_*_COMMON` in `.env`); the graphrag and v1 instances are only read.

## What is where

| Path | What it is |
|---|---|
| `ontology/schemaorg_subset.ttl` | The ontology (RDF/RDFS/OWL, Turtle): 21 schema.org classes (14 offered to the extractor, 7 umbrella classes kept for the hierarchy), 6 enumeration types and 27 properties, checked against schema.org V30.1. `skos:scopeNote` holds the usage notes the extractor sees. |
| `ontology/shapes.ttl` | SHACL rules that reject extracted facts breaking the ontology (wrong source/target type, non-numeric amounts, unknown statuses, missing payer, ...). |
| `vocabulary.py` | Reads the `.ttl` and generates the extraction prompt, the strict JSON schema and the class hierarchy. |
| `extract.py` | Per chunk: Structured Outputs → RDF → SHACL check → one repair attempt with the SHACL messages → drop what still fails. |
| `ingest.py` | Copies the chunks (with embeddings) from v1, extracts all chunks (cached), merges entities across chunks, writes the graph, checks totals against known answers. |
| `query.py` | Retrieval (Neo4j vector + full-text, or Azure AI Search) → schema.org graph facts → answer. Counts and totals come from the graph facts only (as in `ontology_rag/`); `--cypher` adds Text2Cypher results. |
| `text2cypher.py` | Optional, off by default: read-only Cypher for counts and totals, generated from the ontology's schema. Used only with `--cypher`, to measure "ontology + database queries" separately. |
| `try_questions.py` | Runs eval questions through both setups and writes a readable results folder (`<date_time>/`, or `<date_time>_cypher/` with `--cypher`). |
| `dry_run.py`, `reset.py`, `db.py` | Try extraction on a few chunks without writing; wipe this instance; connection. |
| `output/` | Working files, not in git: extraction cache, ingest report, dry runs. |
| `results/<date_time>/` | One folder per question test: start with `summary.md`. Note: `2026-12-23_1502` was run with Text2Cypher on, before it became optional. |

## Run

```powershell
python -m common_ontology.dry_run                        # try extraction on 4 chunks, writes nothing
python -m common_ontology.ingest                         # build the graph (re-uses cached extractions)
python -m common_ontology.query --backend neo4j "Which claims are pending?"
python -m common_ontology.query --backend hybrid "Which claims are pending?"
python -m common_ontology.query --cypher "What is the total amount paid by insurers?"   # with Text2Cypher
python -m common_ontology.try_questions                  # 6 sample questions, both setups, graph facts only
python -m common_ontology.try_questions --all            # all questions in eval/dataset.json
python -m common_ontology.try_questions --cypher         # the same, with Text2Cypher for counts and totals
python -m common_ontology.reset --yes                    # empty this instance only
```

## Graph model

- Every entity is `:Thing` plus its schema.org type **and all parent types** as labels: a patient is
  `:Thing:Person:Patient`, so `MATCH (p:Person)` includes patients.
- Relationship types are schema.org properties in UPPER_SNAKE_CASE (`worksFor` → `WORKS_FOR`); each keeps
  `schema` (the IRI), `evidence` (quotes) and `chunks` (source chunk ids).
- `(:Chunk)-[:MENTIONS]->(:Thing)` links every entity to the chunks it came from.
- `(:Class)-[:SUBCLASS_OF]->(:Class)` is the schema.org class hierarchy.
- How a claim looks in schema.org: `Invoice` -[CUSTOMER]-> payer `Organization` and `Patient`; -[PROVIDER]-> doctor
  and department; -[CATEGORY]-> `MedicalProcedure` / `MedicalCondition`; -[TOTAL_PAYMENT_DUE]-> `MonetaryAmount`
  (billed). Payments are `PayAction` (-[AGENT]-> who pays, -[OBJECT]-> the invoice, `price`, `actionStatus`);
  a denial is a `PayAction` with `FailedActionStatus` -[ERROR]-> the reason (`DefinedTerm`).

## Known limits of a common ontology (on the claims data)

schema.org has no place for the allowed amount, payer coverage percentages or a claim's date of service; a
diagnosis attaches to the patient, not to the claim; "Pending" has no exact status (the model left it empty).
These are the gaps a domain-specific ontology is expected to close.
