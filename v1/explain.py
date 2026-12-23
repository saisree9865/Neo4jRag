"""Show what retrieval found for a question: each search's ranking, the final top 5 after RRF,
the neighbour chunks and the graph facts. No answer is generated unless --answer is passed.

Usage: python -m v1.explain "your question" [--answer]
"""
import logging
import sys

from graphrag.clients import embed, openai_client
from graphrag.query import build_context, generate

from .db import NEO4J_DB, neo4j_driver
from .query import FULLTEXT_SEARCH, VECTOR_SEARCH, lucene_safe, retrieve

logging.disable(logging.WARNING)  # hide the driver's deprecation notices for queryNodes


def preview(text: str, n: int = 80) -> str:
    return " ".join(text.split())[:n]


def main():
    args = [a for a in sys.argv[1:] if a != "--answer"]
    question = " ".join(args) or input("Question: ")
    oai = openai_client()
    vec = embed(oai, [question])[0]

    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        by_vector = [r.data() for r in s.run(VECTOR_SEARCH, n=10, vec=vec)]
        by_text = [r.data() for r in s.run(FULLTEXT_SEARCH, n=10, q=lucene_safe(question))]

    print("\n1. VECTOR SEARCH (meaning), chunk_embedding index, score 0..1")
    for i, r in enumerate(by_vector, 1):
        print(f"  #{i:<2} {r['score']:.3f}  {r['source']:<34} {preview(r['content'])}")
    print("\n2. KEYWORD SEARCH (words), chunk_text index, higher = better")
    for i, r in enumerate(by_text, 1):
        print(f"  #{i:<2} {r['score']:>5.2f}  {r['source']:<34} {preview(r['content'])}")

    result = retrieve(oai, question)
    v_rank = {r["id"]: i for i, r in enumerate(by_vector, 1)}
    t_rank = {r["id"]: i for i, r in enumerate(by_text, 1)}
    print("\n3. FINAL TOP 5 after RRF (max 0.0328 = #1 in both)")
    for h in result["hits"]:
        ranks = f"vec #{v_rank.get(h['id'], '-')}, kw #{t_rank.get(h['id'], '-')}"
        print(f"  {h['@search.score']:.4f}  ({ranks:<16}) {h['source']:<34} {preview(h['content'], 60)}")

    print("\n4. NEIGHBOUR CHUNKS (share the most entities with the top 5)")
    for e in result["extra"]:
        print(f"  shares {e['shared']} entities  {e['source']:<34} {preview(e['text'], 60)}")

    print(f"\n5. GRAPH FACTS ({len(result['graph'])} entities)")
    for g in result["graph"]:
        rels = [f"{x['rel']} {x['other']}" for x in g["rels"] if x["rel"]]
        print(f"  {g['entity']} ({g['type']})" + (f": {'; '.join(rels[:4])}" if rels else ""))

    if "--answer" in sys.argv:
        print("\n6. ANSWER\n" + generate(oai, question, build_context(result)))


if __name__ == "__main__":
    main()
