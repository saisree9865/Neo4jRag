"""Ontology-based KG-RAG query.

  1. Chunk search      neo4j: vector + full-text indexes inside Neo4j, merged by rank
                       hybrid: Azure AI Search keyword + vector search
  2. Entity linking    entities named in the question (exact name or id, then a full-text name search)
  3. Graph expansion   typed facts for the linked entities, their neighbours, and the entities of the hit chunks,
                       plus a few extra chunks that mention them
  4. Answer            graphrag.query.generate on the combined context

retrieve() returns the same {"hits", "graph", "extra"} shape as graphrag.query.retrieve, so build_context,
generate and the evaluation code work unchanged.

Usage: python -m ontology_rag.query [--mode neo4j|hybrid] [--debug] "your question"
"""
import argparse
import re

from azure.search.documents.models import VectorizedQuery

from graphrag.clients import embed, openai_client
from graphrag.query import build_context, generate

from .stores import CHUNK_TEXT_INDEX, ENTITY_NAME_INDEX, VECTOR_INDEX, neo4j_target, onto_search_client

RING_LIMIT = 25     # neighbours of linked entities that are expanded too
MAX_FACTS = 60      # entities described in the context
MAX_RELS = 12       # relations listed per entity
EXTRA_CHUNKS = 3

VECTOR_SEARCH = f"""
CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $n, $vec) YIELD node, score
MATCH (d:OntoDocument)-[:HAS_CHUNK]->(node)
RETURN node.id AS id, node.text AS content, d.name AS source, score
"""
FULLTEXT_SEARCH = f"""
CALL db.index.fulltext.queryNodes('{CHUNK_TEXT_INDEX}', $q, {{limit: $n}}) YIELD node, score
MATCH (d:OntoDocument)-[:HAS_CHUNK]->(node)
RETURN node.id AS id, node.text AS content, d.name AS source, score
"""
LINK_EXACT = """
MATCH (e:OntoEntity)
WHERE (size(e.name) >= 3 AND toLower($q) CONTAINS toLower(e.name))
   OR (size(e.id) >= 3 AND toLower($q) CONTAINS toLower(e.id))
RETURN elementId(e) AS eid, e.name AS name, e.id AS id
"""
LINK_FUZZY = f"""
CALL db.index.fulltext.queryNodes('{ENTITY_NAME_INDEX}', $q, {{limit: 3}}) YIELD node, score
RETURN elementId(node) AS eid, node.name AS name, score
"""
MENTIONED = """
MATCH (c:OntoChunk) WHERE c.id IN $chunk_ids
MATCH (c)-[:MENTIONS]->(e:OntoEntity)
RETURN DISTINCT elementId(e) AS eid
"""
RING = """
MATCH (f:OntoEntity) WHERE elementId(f) IN $focus
MATCH (f)--(n:OntoEntity)
RETURN DISTINCT elementId(n) AS eid LIMIT $limit
"""
FACTS = f"""
MATCH (e:OntoEntity) WHERE elementId(e) IN $eids
OPTIONAL MATCH (e)-[r]-(o:OntoEntity)
RETURN elementId(e) AS eid, e.name AS entity, [l IN labels(e) WHERE l <> 'OntoEntity'][0] AS type, properties(e) AS props,
       collect(DISTINCT {{rel: type(r), other: o.name, other_type: [l IN labels(o) WHERE l <> 'OntoEntity'][0],
                         dir: CASE WHEN startNode(r) = e THEN 'out' ELSE 'in' END}})[..{MAX_RELS}] AS rels
"""
EXTRA = """
MATCH (c:OntoChunk)-[:MENTIONS]->(e:OntoEntity)
WHERE elementId(e) IN $eids AND NOT c.id IN $hit_ids
MATCH (d:OntoDocument)-[:HAS_CHUNK]->(c)
RETURN c.id AS id, d.name AS source, c.text AS text, count(DISTINCT e) AS shared
ORDER BY shared DESC LIMIT $k
"""


def lucene_safe(q: str) -> str:
    return re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", q).strip()


def rrf(rankings: list[list[dict]], k: int, c: int = 60) -> list[dict]:
    """Reciprocal rank fusion: merge ranked lists by summing 1/(c+rank)."""
    scores, rows = {}, {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, 1):
            scores[row["id"]] = scores.get(row["id"], 0.0) + 1.0 / (c + rank)
            rows.setdefault(row["id"], row)
    return [{**rows[i], "@search.score": scores[i]} for i in sorted(scores, key=scores.get, reverse=True)[:k]]


def link_entities(session, question: str) -> list[dict]:
    """Entities the question talks about: exact name or id first, then the best full-text name matches."""
    low = question.lower()
    linked = {}
    for r in session.run(LINK_EXACT, q=question):
        for term in (r["name"], r["id"]):
            if term and re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", low):
                linked[r["eid"]] = r["name"]
                break
    safe = lucene_safe(question)
    fuzzy = [r.data() for r in session.run(LINK_FUZZY, q=safe)] if safe else []
    for r in fuzzy:
        if r["score"] >= 0.6 * fuzzy[0]["score"]:
            linked.setdefault(r["eid"], r["name"])
    return [{"eid": eid, "name": name} for eid, name in linked.items()]


def graph_context(session, hit_ids: list[str], focus: list[str]):
    """Typed facts and extra chunks. Order matters because the context is capped: linked entities first, then
    their neighbours, then the entities of the hit chunks."""
    mentioned = [r["eid"] for r in session.run(MENTIONED, chunk_ids=hit_ids)] if hit_ids else []
    ring = [r["eid"] for r in session.run(RING, focus=focus, limit=RING_LIMIT)] if focus else []
    order = list(dict.fromkeys(focus + ring + mentioned))
    rank = {eid: i for i, eid in enumerate(order)}
    rows = sorted((r.data() for r in session.run(FACTS, eids=order[:MAX_FACTS])), key=lambda r: rank[r["eid"]])

    graph = []
    for r in rows:
        description = ", ".join(f"{k}={v}" for k, v in r["props"].items() if k not in ("id", "name"))
        rels = [{"rel": x["rel"], "other": f"{x['other']} ({x['other_type']})", "dir": x["dir"]}
                for x in r["rels"] if x["rel"]]
        graph.append({"entity": r["entity"], "type": r["type"], "description": description, "rels": rels})
    extra = [r.data() for r in session.run(EXTRA, eids=order, hit_ids=hit_ids, k=EXTRA_CHUNKS)]
    return graph, extra


def search_neo4j(session, oai, question: str, k: int) -> list[dict]:
    vec = embed(oai, [question])[0]
    by_vector = [r.data() for r in session.run(VECTOR_SEARCH, n=k * 2, vec=vec)]
    safe = lucene_safe(question)
    by_text = [r.data() for r in session.run(FULLTEXT_SEARCH, n=k * 2, q=safe)] if safe else []
    return rrf([by_vector, by_text], k)


def search_azure(oai, question: str, k: int) -> list[dict]:
    vec = embed(oai, [question])[0]
    return list(onto_search_client().search(
        search_text=question,
        vector_queries=[VectorizedQuery(vector=vec, k_nearest_neighbors=k * 2, fields="embedding")],
        select=["id", "content", "source"],
        top=k,
    ))


def retrieve(oai, question: str, k: int = 5, use_graph: bool = True, mode: str = "neo4j") -> dict:
    """mode 'neo4j' searches chunks inside Neo4j, 'hybrid' uses Azure AI Search. use_graph=False returns the chunk
    search only."""
    driver_fn, database = neo4j_target()
    if mode == "hybrid":
        hits = search_azure(oai, question, k)
        if not use_graph:
            return {"hits": hits, "graph": [], "extra": []}
    with driver_fn() as driver, driver.session(database=database) as s:
        if mode != "hybrid":
            hits = search_neo4j(s, oai, question, k)
        graph, extra, linked = [], [], []
        if use_graph:
            linked = link_entities(s, question)
            graph, extra = graph_context(s, [h["id"] for h in hits], [e["eid"] for e in linked])
    return {"hits": hits, "graph": graph, "extra": extra, "linked": [e["name"] for e in linked]}


def answer(question: str, mode: str = "neo4j", use_graph: bool = True) -> str:
    oai = openai_client()
    return generate(oai, question, build_context(retrieve(oai, question, use_graph=use_graph, mode=mode)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--mode", choices=["neo4j", "hybrid"], default="neo4j")
    ap.add_argument("--debug", action="store_true", help="print what was linked and retrieved before the answer")
    a = ap.parse_args()
    q = " ".join(a.question)
    client = openai_client()
    r = retrieve(client, q, mode=a.mode)
    if a.debug:
        print(f"Linked entities: {r['linked']}")
        print(f"{len(r['hits'])} chunks, {len(r['graph'])} graph facts, {len(r['extra'])} extra chunks\n")
        print(build_context(r), "\n")
    print(generate(client, q, build_context(r)))
