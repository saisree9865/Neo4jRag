"""Query the common-ontology (schema.org) graph, with either search backend:

  neo4j   Neo4j only: vector + full-text search on the chunks in this instance, merged with RRF (as in v1)
  hybrid  Azure AI Search + Neo4j: the existing Azure AI Search index finds the chunks (as in graphrag);
          its chunk ids are the same as the ones stored in this instance

Then, for both: the hit chunks lead to the schema.org nodes they mention, whose typed facts (amounts, statuses,
payer, patient, ...) go into the context, and the answer comes from the same generate() as the other setups, so only
retrieval differs. Counts and totals are answered from these graph facts only, as in ontology_rag.

Optional, off by default: use_cypher=True (--cypher) adds Text2Cypher results (counts and totals computed over the
whole graph), to measure "ontology + database queries" separately from "ontology alone".

retrieve() returns the same keys as graphrag.query.retrieve ("hits", "graph", "extra") plus "query" (None unless
use_cypher).

Usage: python -m common_ontology.query [--backend neo4j|hybrid] [--cypher] "your question"
"""
import argparse
import json
import logging

from neo4j import READ_ACCESS

from graphrag.clients import embed, openai_client
from graphrag.query import build_context as base_context, generate, retrieve as search_retrieve
from v1.query import FULLTEXT_SEARCH, VECTOR_SEARCH, lucene_safe, rrf

from . import text2cypher
from .db import NEO4J_DB, neo4j_driver
from .vocabulary import load

BACKENDS = {"neo4j": "Common ontology, Neo4j only", "hybrid": "Common ontology, Azure AI Search + Neo4j"}
MAX_NODES = 25  # schema.org nodes taken from the hit chunks
MAX_RELS = 10  # relationships shown per node

NEIGHBOR_CHUNKS = """
UNWIND $chunk_ids AS cid
MATCH (:Chunk {id: cid})-[:MENTIONS]->(t:Thing)<-[:MENTIONS]-(n:Chunk)
WHERE NOT n.id IN $chunk_ids
MATCH (d:Document)-[:HAS_CHUNK]->(n)
RETURN n.id AS id, d.name AS source, n.text AS text, count(DISTINCT t) AS shared ORDER BY shared DESC LIMIT $k
"""


def _expand_query() -> str:
    keys = ", ".join(f".{p.name}" for p in load().props("value", "enum"))
    return f"""
UNWIND $chunk_ids AS cid
MATCH (:Chunk {{id: cid}})-[:MENTIONS]->(n:Thing)
WITH DISTINCT n LIMIT $max_nodes
OPTIONAL MATCH (n)-[r]-(m:Thing)
WITH n, r, m ORDER BY type(r), m.name
RETURN n.name AS entity, n.class AS type, n {{{keys}}} AS props,
       collect(CASE WHEN r IS NULL THEN null ELSE
               {{rel: type(r), dir: CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END,
                 other: m.name, other_type: m.class, other_props: m {{{keys}}}}} END)[..$max_rels] AS rels
"""


def _props(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(p.items()) if v not in (None, "", []))


def _facts(rows: list[dict]) -> list[dict]:
    """Rows -> the shape graphrag.query uses ({entity, type, description, rels:[{rel, other, dir}]})."""
    out = []
    for r in rows:
        rels = []
        for x in r["rels"]:
            extra = _props(x["other_props"])
            rels.append({"rel": x["rel"], "dir": x["dir"],
                         "other": f"{x['other']} ({x['other_type']}{'; ' + extra if extra else ''})"})
        out.append({"entity": r["entity"], "type": r["type"], "description": _props(r["props"]), "rels": rels})
    return out


def neo4j_search(oai, question: str, k: int) -> list[dict]:
    vec = embed(oai, [question])[0]
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB, default_access_mode=READ_ACCESS) as s:
        by_vector = [r.data() for r in s.run(VECTOR_SEARCH, n=k * 2, vec=vec)]
        text_q = lucene_safe(question)
        by_text = [r.data() for r in s.run(FULLTEXT_SEARCH, n=k * 2, q=text_q)] if text_q else []
    return rrf([by_vector, by_text], k)


def retrieve(oai, question: str, k: int = 5, use_graph: bool = True, backend: str = "neo4j",
             use_cypher: bool = False) -> dict:
    logging.disable(logging.WARNING)  # hide driver notices
    if backend == "hybrid":
        hits = search_retrieve(oai, question, k=k, use_graph=False)["hits"]  # Azure AI Search only
    else:
        hits = neo4j_search(oai, question, k)
    graph, extra, query = [], [], None
    if use_graph:
        ids = [h["id"] for h in hits]
        with neo4j_driver() as driver, driver.session(database=NEO4J_DB, default_access_mode=READ_ACCESS) as s:
            if ids:
                graph = _facts([r.data() for r in s.run(_expand_query(), chunk_ids=ids,
                                                         max_nodes=MAX_NODES, max_rels=MAX_RELS)])
                extra = [r.data() for r in s.run(NEIGHBOR_CHUNKS, chunk_ids=ids, k=3)]
        if use_cypher:
            query = text2cypher.run(oai, question)
    return {"hits": hits, "graph": graph, "extra": extra, "query": query}


def query_section(r: dict) -> str:
    q = r.get("query")
    if not q or q["rows"] is None:
        return ""
    rows = "\n".join(json.dumps(row, default=str) for row in q["rows"]) or "(no rows)"
    return ("## Database query results (computed over the whole knowledge graph; use these for counts and totals)\n"
            f"Query: {q['cypher']}\nRows:\n{rows}\n\n")


def build_context(r: dict) -> str:
    return query_section(r) + base_context(r)


def answer(question: str, backend: str = "neo4j", use_graph: bool = True, use_cypher: bool = False) -> tuple[str, dict]:
    oai = openai_client()
    r = retrieve(oai, question, use_graph=use_graph, backend=backend, use_cypher=use_cypher)
    return generate(oai, question, build_context(r)), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=BACKENDS, default="neo4j")
    ap.add_argument("--cypher", action="store_true", help="also compute counts and totals with Text2Cypher")
    ap.add_argument("question", nargs="*")
    args = ap.parse_args()
    question = " ".join(args.question) or input("Question: ")
    text, r = answer(question, args.backend, use_cypher=args.cypher)
    q = r["query"]
    if q and q["needs_query"]:
        print(f"Cypher: {q['cypher']}\nRows: {q['rows']}" + (f"\nError: {q['error']}" if q["error"] else "") + "\n")
    print(text)


if __name__ == "__main__":
    main()
