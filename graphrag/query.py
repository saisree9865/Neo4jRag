"""GraphRAG query: Azure AI Search hybrid retrieval -> Neo4j expansion -> Azure OpenAI answer."""
import json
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


def build_context(r: dict) -> str:
    facts = []
    for g in r["graph"]:
        rels = "; ".join(
            f"{'->' if x['dir']=='out' else '<-'} {x['rel']} {x['other']}" for x in g["rels"] if x["rel"]
        )
        facts.append(f"- {g['entity']} ({g['type']}): {g['description']} {rels}")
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


SCORE_PROMPT = """You are a strict fact-checker. Return JSON only:
{"groundedness": number, "completeness": number, "unsupported_claims": [string], "reason": string}
- groundedness (0 to 1): fraction of the claims in the ANSWER that are directly supported by the CONTEXT.
- completeness (0 to 1): how fully the CONTEXT allows the QUESTION to be answered, and how fully the ANSWER
  uses it. If the ANSWER correctly says the information is missing, use 1 for groundedness.
- unsupported_claims: claims in the ANSWER not supported by the CONTEXT (empty list if none)."""


def score_answer(oai, question: str, context: str, ans: str) -> dict:
    """Self-check: is the answer backed by the retrieved context? No reference answer is needed."""
    resp = oai.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SCORE_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{ans}"},
        ],
    )
    try:
        d = json.loads(resp.choices[0].message.content)
        g, c = float(d["groundedness"]), float(d["completeness"])
        return {"groundedness": g, "completeness": c, "confidence": round((g + c) / 2, 2),
                "unsupported_claims": d.get("unsupported_claims", []), "reason": d.get("reason", "")}
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return {"groundedness": None, "completeness": None, "confidence": None,
                "unsupported_claims": [], "reason": "scoring failed"}


def answer_with_score(question: str, use_graph: bool = True) -> dict:
    oai = openai_client()
    r = retrieve(oai, question, use_graph=use_graph)
    context = build_context(r)
    ans = generate(oai, question, context)
    return {"answer": ans, "score": score_answer(oai, question, context, ans), "sources": sorted({h["source"] for h in r["hits"]})}


if __name__ == "__main__":
    out = answer_with_score(" ".join(sys.argv[1:]) or input("Question: "))
    s = out["score"]
    print(out["answer"])
    print("\n--- Score ---")
    if s["confidence"] is None:
        print("Scoring failed.")
    else:
        print(f"Confidence:   {s['confidence']:.0%}")
        print(f"Groundedness: {s['groundedness']:.0%}  (claims supported by the retrieved context)")
        print(f"Completeness: {s['completeness']:.0%}  (how fully the context answers the question)")
        for c in s["unsupported_claims"]:
            print(f"Unsupported:  {c}")
        print(f"Reason:       {s['reason']}")
    print(f"Sources:      {', '.join(out['sources'])}")
