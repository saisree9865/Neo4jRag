"""v1 query: hybrid search inside Neo4j (vector + full-text, merged with reciprocal rank fusion),
then graph expansion, then an Azure OpenAI answer. No Azure AI Search is used.

Usage: python -m v1.query "your question"
"""
import re
import sys

from graphrag.clients import embed, openai_client
from graphrag.query import EXPAND, NEIGHBOR_CHUNKS, build_context, generate

from .db import NEO4J_DB, neo4j_driver
from .ingest import FULLTEXT_INDEX, VECTOR_INDEX

VECTOR_SEARCH = f"""
CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $n, $vec) YIELD node, score
MATCH (d:Document)-[:HAS_CHUNK]->(node)
RETURN node.id AS id, node.text AS content, d.name AS source, score
"""

FULLTEXT_SEARCH = f"""
CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX}', $q, {{limit: $n}}) YIELD node, score
MATCH (d:Document)-[:HAS_CHUNK]->(node)
RETURN node.id AS id, node.text AS content, d.name AS source, score
"""


def lucene_safe(q: str) -> str:
    """Strip Lucene operators so a natural-language question is a valid full-text query."""
    return re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", q).strip()


def rrf(rankings: list[list[dict]], k: int, c: int = 60) -> list[dict]:
    """Reciprocal rank fusion: merge ranked lists by summing 1/(c+rank)."""
    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, 1):
            scores[row["id"]] = scores.get(row["id"], 0.0) + 1.0 / (c + rank)
            rows.setdefault(row["id"], row)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [{**rows[i], "@search.score": scores[i]} for i in top]


def retrieve(oai, question: str, k: int = 5, use_graph: bool = True) -> dict:
    """Same return shape as graphrag.query.retrieve, so build_context and generate work unchanged."""
    vec = embed(oai, [question])[0]
    n = k * 2
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        by_vector = [r.data() for r in s.run(VECTOR_SEARCH, n=n, vec=vec)]
        text_q = lucene_safe(question)
        by_text = [r.data() for r in s.run(FULLTEXT_SEARCH, n=n, q=text_q)] if text_q else []
        hits = rrf([by_vector, by_text], k)
        graph, extra = [], []
        if use_graph and hits:
            ids = [h["id"] for h in hits]
            graph = [r.data() for r in s.run(EXPAND, chunk_ids=ids)]
            extra = [r.data() for r in s.run(NEIGHBOR_CHUNKS, chunk_ids=ids, k=3)]
    return {"hits": hits, "graph": graph, "extra": extra}


def answer(question: str, use_graph: bool = True) -> str:
    oai = openai_client()
    return generate(oai, question, build_context(retrieve(oai, question, use_graph=use_graph)))


if __name__ == "__main__":
    print(answer(" ".join(sys.argv[1:]) or input("Question: ")))
