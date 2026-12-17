"""GraphRAG query: Azure AI Search hybrid retrieval -> Neo4j expansion -> Azure OpenAI answer."""
import sys

from azure.search.documents.models import VectorizedQuery

from .clients import CHAT_MODEL, NEO4J_DB, embed, neo4j_driver, openai_client, search_client

EXPAND = """
UNWIND $chunk_ids AS cid
MATCH (c:Chunk {id:cid})-[:MENTIONS]->(e:Entity)
WITH DISTINCT e
OPTIONAL MATCH (e)-[r]-(o:Entity)
RETURN e.name AS entity, e.type AS type, e.description AS description,
       collect(DISTINCT {rel:coalesce(r.type, type(r)), other:o.name, dir:CASE WHEN startNode(r)=e THEN 'out' ELSE 'in' END})[..10] AS rels
LIMIT 40
"""

NEIGHBOR_CHUNKS = """
UNWIND $chunk_ids AS cid
MATCH (c:Chunk {id:cid})-[:MENTIONS]->(:Entity)<-[:MENTIONS]-(n:Chunk)
WHERE NOT n.id IN $chunk_ids
MATCH (d:Document)-[:HAS_CHUNK]->(n)
RETURN n.id AS id, d.name AS source, n.text AS text, count(*) AS shared ORDER BY shared DESC LIMIT $k
"""


def retrieve(oai, question: str, k: int = 5, use_graph: bool = True) -> dict:
    """Hybrid search; with use_graph=True also expand through Neo4j."""
    vec = embed(oai, [question])[0]
    hits = list(
        search_client().search(
            search_text=question,
            vector_queries=[VectorizedQuery(vector=vec, k_nearest_neighbors=k * 2, fields="embedding")],
            select=["id", "content", "source"],
            top=k,
        )
    )
    graph, extra = [], []
    if use_graph and hits:
        ids = [h["id"] for h in hits]
        with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
            graph = [r.data() for r in s.run(EXPAND, chunk_ids=ids)]
            extra = [r.data() for r in s.run(NEIGHBOR_CHUNKS, chunk_ids=ids, k=3)]
    return {"hits": hits, "graph": graph, "extra": extra}


def _fact_lines(r: dict) -> list[str]:
    facts = []
    for g in r["graph"]:
        rels = "; ".join(
            f"{'->' if x['dir']=='out' else '<-'} {x['rel']} {x['other']}" for x in g["rels"] if x["rel"]
        )
        facts.append(f"- {g['entity']} ({g['type']}): {g['description']} {rels}")
    return facts


def context_pieces(r: dict) -> list[str]:
    """Retrieved context as a list of strings (one per chunk, plus the graph facts as one item)."""
    pieces = [f"[{h['source']}] {h['content']}" for h in r["hits"]]
    pieces += [f"[{e['source']}] {e['text']}" for e in r["extra"]]
    facts = _fact_lines(r)
    if facts:
        pieces.append("Knowledge graph facts:\n" + "\n".join(facts))
    return pieces


def build_context(r: dict) -> str:
    facts = _fact_lines(r)
    passages = [f"[{h['source']}] {h['content']}" for h in r["hits"]]
    passages += [f"[{e['source']}] {e['text']}" for e in r["extra"]]
    context = "## Passages\n" + "\n\n".join(passages)
    if facts:
        context += "\n\n## Knowledge graph facts\n" + "\n".join(facts)
    return context


def generate(oai, question: str, context: str) -> str:
    resp = oai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Answer using only the provided context. Cite sources in [brackets]. "
                                          "If the context is insufficient, say so."},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


def answer(question: str, use_graph: bool = True) -> str:
    oai = openai_client()
    return generate(oai, question, build_context(retrieve(oai, question, use_graph=use_graph)))


if __name__ == "__main__":
    print(answer(" ".join(sys.argv[1:]) or input("Question: ")))
