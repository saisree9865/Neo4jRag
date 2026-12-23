"""Trace one question through the Neo4j only setup (v1), step by step, to see what each step returns and why.

  1. Embedding      the question as a vector (Azure OpenAI)
  2. Vector search  nearest chunks in the Neo4j vector index `chunk_embedding` (cosine similarity)
  3. Keyword search Neo4j full-text index `chunk_text` (Lucene BM25 score)
  4. Fusion         reciprocal rank fusion of 2 and 3 -> the top-k chunks
  5. Graph          entities the top-k chunks mention, their relations, and neighbor chunks sharing those entities
  6. Prompt         the exact context and question sent to the chat model
  7. Answer         the model's answer and token usage

Uses the same queries and functions as v1/query.py, and checks the result matches v1.query.retrieve().
No judge calls. Saves everything (full texts) to eval/results/trace_<timestamp>_neo4j.json.

Usage: python -m eval.trace --id q19
       python -m eval.trace "Which payers have denied claims, and how many each?" [--k 5] [--full]
"""
import argparse
import json
import logging
import math
import sys
from datetime import datetime

from graphrag.clients import CHAT_MODEL, EMBED_MODEL, embed, openai_client
from graphrag.query import EXPAND, NEIGHBOR_CHUNKS, build_context, generate
from v1.db import NEO4J_DB, neo4j_driver
from v1.ingest import FULLTEXT_INDEX, VECTOR_INDEX
from v1.query import FULLTEXT_SEARCH, VECTOR_SEARCH, lucene_safe, retrieve, rrf

from .cost import Meter
from .deepeval_eval import HERE

HIT_ENTITIES = """
UNWIND $chunk_ids AS cid
MATCH (c:Chunk {id:cid})-[:MENTIONS]->(e:Entity)
RETURN cid AS id, collect(e.name) AS entities
"""
NEIGHBOR_WHY = """
UNWIND $chunk_ids AS cid
MATCH (:Chunk {id:cid})-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(n:Chunk)
WHERE n.id IN $neighbor_ids
RETURN n.id AS id, collect(DISTINCT e.name) AS shared_entities
"""


def short(text: str, full: bool, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if full or len(text) <= n else text[:n] + "..."


def write_cypher(path, question: str, vec: list[float], text_q: str, n: int, ids: list[str]):
    """The Neo4j steps of this trace as Cypher with every value filled in, to paste into the Neo4j console (v1)."""
    q = text_q.replace("\\", "\\\\").replace("'", "\\'")
    v, chunk_ids = json.dumps(vec), json.dumps(ids)
    blocks = [
        ("0. Indexes used by the Neo4j only setup", "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options\n"
         "WHERE type IN ['VECTOR', 'FULLTEXT']\nRETURN name, type, labelsOrTypes, properties, options.indexConfig AS config;"),
        ("1. Stored data: documents, chunks and embeddings",
         "MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)\n"
         "RETURN d.name AS document, count(c) AS chunks, count(c.embedding) AS with_embedding ORDER BY document;"),
        ("2. Vector search (compare with trace step 2)", VECTOR_SEARCH.strip().replace("$vec", v).replace("$n", str(n))
         .replace("node.text AS content", "left(node.text, 150) AS content") + "\nORDER BY score DESC;"),
        ("3. Keyword search (compare with trace step 3)", FULLTEXT_SEARCH.strip().replace("$q", f"'{q}'")
         .replace("$n", str(n)).replace("node.text AS content", "left(node.text, 150) AS content") + "\nORDER BY score DESC;"),
        ("4. Fusion: both searches merged with reciprocal rank fusion (compare with trace step 4)",
         f"CALL db.index.vector.queryNodes('{VECTOR_INDEX}', {n}, {v}) YIELD node\n"
         "WITH collect(node.id) AS v\n"
         f"CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX}', '{q}', {{limit: {n}}}) YIELD node\n"
         "WITH v, collect(node.id) AS t\nUNWIND v + t AS id\nWITH DISTINCT id, v, t\n"
         "WITH id, [i IN range(0, size(v) - 1) WHERE v[i] = id][0] AS vi, [i IN range(0, size(t) - 1) WHERE t[i] = id][0] AS ti\n"
         "RETURN id, vi + 1 AS vector_rank, ti + 1 AS keyword_rank,\n"
         "       coalesce(1.0 / (61 + vi), 0) + coalesce(1.0 / (61 + ti), 0) AS rrf\nORDER BY rrf DESC;"),
        ("5a. The kept chunks: full text and stored embedding",
         f"MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE c.id IN {chunk_ids}\n"
         "RETURN c.id, d.name AS document, c.text, size(c.embedding) AS dims, c.embedding[0..8] AS first_values;"),
        ("5b. Entities each kept chunk mentions (where the graph starts)",
         f"MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN {chunk_ids}\n"
         "RETURN c.id AS chunk, collect(e.name) AS entities;"),
        ("5c. Graph picture: kept chunks, their entities and those entities' relations (switch to Graph view)",
         f"MATCH p = (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN {chunk_ids}\n"
         "OPTIONAL MATCH p2 = (e)-[]-(:Entity)\nRETURN p, p2 LIMIT 300;"),
        ("5d. Entity facts added to the prompt (compare with trace step 5)",
         EXPAND.strip().replace("$chunk_ids", chunk_ids) + ";"),
        ("5e. Neighbor chunks added to the prompt (compare with trace step 5)",
         NEIGHBOR_CHUNKS.strip().replace("$chunk_ids", chunk_ids).replace("$k", "3")
         .replace("n.text AS text", "left(n.text, 150) AS text") + ";"),
    ]
    lines = [f"// Neo4j only (v1) trace for: {question}",
             "// Run in the Neo4j console of the v1 instance (NEO4J_DATABASEV1 in .env), one block at a time.", ""]
    for title, cypher in blocks:
        lines += [f"// ---------- {title} ----------", cypher, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def section(title: str):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def trace(question: str, k: int, full: bool) -> dict:
    oai = openai_client()
    meter = Meter(oai)
    prompts = []
    chat_create = oai.chat.completions.create
    oai.chat.completions.create = lambda *a, **kw: prompts.append(kw.get("messages")) or chat_create(*a, **kw)
    n = k * 2  # each search returns 2k candidates, as in v1.query.retrieve
    out = {"setup": "Neo4j only (v1)", "question": question, "k": k, "chat_model": CHAT_MODEL,
           "embedding_model": EMBED_MODEL}

    section(f"QUESTION: {question}")

    # 1. Embedding
    vec = embed(oai, [question])[0]
    out["embedding"] = {"dimensions": len(vec), "first_values": [round(x, 5) for x in vec[:8]],
                        "length": round(math.sqrt(sum(x * x for x in vec)), 4), "tokens": meter.calls[-1]["input"]}
    section("1. EMBEDDING (Azure OpenAI)")
    e = out["embedding"]
    print(f"{EMBED_MODEL}: {e['dimensions']} numbers, {e['tokens']} tokens, vector length {e['length']}")
    print(f"first values: {e['first_values']} ...")

    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        # 2. Vector search
        by_vector = [r.data() for r in s.run(VECTOR_SEARCH, n=n, vec=vec)]
        section(f"2. VECTOR SEARCH  index `{VECTOR_INDEX}`, top {n} by cosine similarity (1.0 = same meaning)")
        for i, h in enumerate(by_vector, 1):
            print(f"  #{i:<2} {h['score']:.4f}  {h['id']}  [{h['source']}]  {short(h['content'], full)}")

        # 3. Keyword search
        text_q = lucene_safe(question)
        by_text = [r.data() for r in s.run(FULLTEXT_SEARCH, n=n, q=text_q)] if text_q else []
        section(f"3. KEYWORD SEARCH  index `{FULLTEXT_INDEX}`, top {n} by BM25 (higher = more matching words)")
        print(f"  Lucene query: {text_q}")
        for i, h in enumerate(by_text, 1):
            print(f"  #{i:<2} {h['score']:.4f}  {h['id']}  [{h['source']}]  {short(h['content'], full)}")

        # 4. Fusion
        hits = rrf([by_vector, by_text], k)
        v_rank = {h["id"]: i for i, h in enumerate(by_vector, 1)}
        t_rank = {h["id"]: i for i, h in enumerate(by_text, 1)}
        candidates = []
        for cid in dict.fromkeys([h["id"] for h in by_vector] + [h["id"] for h in by_text]):
            vr, tr = v_rank.get(cid), t_rank.get(cid)
            rrf_score = (1 / (60 + vr) if vr else 0) + (1 / (60 + tr) if tr else 0)
            candidates.append({"id": cid, "vector_rank": vr, "keyword_rank": tr, "rrf": rrf_score})
        candidates.sort(key=lambda c: c["rrf"], reverse=True)
        chosen = {h["id"] for h in hits}
        section(f"4. FUSION  reciprocal rank fusion: score = 1/(60 + vector rank) + 1/(60 + keyword rank), keep top {k}")
        print(f"  {'chunk':<40} {'vector #':>8} {'keyword #':>9} {'RRF':>8}")
        for c in candidates:
            mark = "  <- kept" if c["id"] in chosen else ""
            print(f"  {c['id']:<40} {c['vector_rank'] or '-':>8} {c['keyword_rank'] or '-':>9} {c['rrf']:>8.5f}{mark}")
        print("  Chunks found by both searches rank highest; a chunk found by only one needs a top rank there.")

        # 5. Graph expansion
        ids = [h["id"] for h in hits]
        graph = [r.data() for r in s.run(EXPAND, chunk_ids=ids)]
        extra = [r.data() for r in s.run(NEIGHBOR_CHUNKS, chunk_ids=ids, k=3)]
        mentions = {r["id"]: r["entities"] for r in s.run(HIT_ENTITIES, chunk_ids=ids)}
        why = {r["id"]: r["shared_entities"] for r in
               s.run(NEIGHBOR_WHY, chunk_ids=ids, neighbor_ids=[x["id"] for x in extra])}

    section("5. GRAPH EXPANSION (Neo4j)")
    print("  Entities each kept chunk mentions (the graph starts from these):")
    for h in hits:
        ents = mentions.get(h["id"], [])
        print(f"    {h['id']}: {len(ents)} entities - {', '.join(ents[:12])}{' ...' if len(ents) > 12 else ''}")
    print(f"\n  Entity facts added to the prompt: {len(graph)} (capped at 40), each with up to 10 relations:")
    for g in graph if full else graph[:15]:
        rels = "; ".join(f"{'->' if x['dir'] == 'out' else '<-'} {x['rel']} {x['other']}" for x in g["rels"] if x["rel"])
        print(f"    - {g['entity']} ({g['type']}): {short(g['description'] or '', full, 90)} {short(rels, full, 120)}")
    if not full and len(graph) > 15:
        print(f"    ... {len(graph) - 15} more (use --full or see the JSON)")
    print("\n  Neighbor chunks added (other chunks that mention the same entities; ranked by shared mentions):")
    for x in extra:
        print(f"    {x['id']} [{x['source']}] shared={x['shared']} via {', '.join(why.get(x['id'], [])[:8])}")
        print(f"      {short(x['text'], full)}")

    r = {"hits": hits, "graph": graph, "extra": extra}
    check = retrieve(oai, question, k=k, use_graph=True)
    same = [h["id"] for h in check["hits"]] == ids and [x["id"] for x in check["extra"]] == [x["id"] for x in extra]
    print(f"\n  Same chunks as v1.query.retrieve(): {'yes' if same else 'NO - results differ between calls'}")

    # 6-7. Prompt and answer
    n_calls = len(meter.calls)
    context = build_context(r)
    answer = generate(oai, question, context)
    tokens = meter.since(n_calls)
    section(f"6. PROMPT sent to {CHAT_MODEL}  ({tokens['chat_input']} input tokens)")
    for m in prompts[-1]:
        print(f"--- {m['role']} ---")
        print(m["content"] if full else short(m["content"], False, 1500))
    if not full:
        print("  (prompt shortened; use --full or see the JSON)")
    section(f"7. ANSWER  ({tokens['chat_output']} output tokens, of which {tokens['reasoning']} reasoning)")
    print(answer)

    out.update({"vector_search": by_vector, "keyword_search": {"lucene_query": text_q, "results": by_text},
                "fusion": candidates, "kept_chunks": hits, "chunk_entities": mentions, "graph_facts": graph,
                "neighbor_chunks": [{**x, "shared_entities": why.get(x["id"], [])} for x in extra],
                "matches_v1_retrieve": same, "prompt": prompts[-1], "answer": answer, "tokens": tokens})
    out["_cypher"] = (vec, text_q, n, ids)  # for write_cypher; removed before saving
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="question text (or use --id)")
    ap.add_argument("--id", help="question id from eval/dataset.json, e.g. q19")
    ap.add_argument("--k", type=int, default=5, help="top-k chunks after fusion")
    ap.add_argument("--full", action="store_true", help="print full texts instead of previews")
    args = ap.parse_args()
    question, ref = args.question, None
    if args.id:
        q = next(x for x in json.loads((HERE / "dataset.json").read_text(encoding="utf-8")) if x["id"] == args.id)
        question, ref = q["question"], q["reference"]
    if not question:
        ap.error("give a question or --id")

    out = trace(question, args.k, args.full)
    if ref:
        out["reference"] = ref
        print(f"\nREFERENCE ANSWER: {ref}")
    path = HERE / "results" / f"trace_{datetime.now():%Y%m%d_%H%M%S}_neo4j.json"
    write_cypher(path.with_suffix(".cypher"), question, *out.pop("_cypher"))
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nFull trace: {path}\nSame steps as Cypher for the Neo4j console: {path.with_suffix('.cypher')}")


if __name__ == "__main__":
    main()
