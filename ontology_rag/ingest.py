"""Ontology-based ingest: documents -> chunks -> typed entities and relations (checked against the domain ontology)
-> Neo4j graph. Chunk embeddings go to Neo4j and/or Azure AI Search, so both retrieval setups can be compared.

Usage: python -m ontology_rag.ingest [--store both|neo4j|azure] [--workers 4] [--limit N]
  --store  where chunk embeddings go: neo4j (Neo4j-only retrieval), azure (hybrid), or both (default)
  --limit  only the first N chunks (a quick trial)
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from graphrag.clients import CHAT_MODEL, embed, openai_client
from graphrag.ingest import chunk_text, load_documents, sha

from . import ontology as onto
from .stores import ensure_graph_schema, ensure_onto_search_index, neo4j_target, onto_search_client

WRITE_CHUNK = """
MERGE (d:OntoDocument {id:$doc_id}) SET d.name=$doc_name
MERGE (c:OntoChunk {id:$chunk_id}) SET c.text=$text, c.index=$index
MERGE (d)-[:HAS_CHUNK]->(c)
"""

SET_EMBEDDING = """
MATCH (c:OntoChunk {id:$chunk_id})
CALL db.create.setNodeVectorProperty(c, 'embedding', $vec)
"""


def entity_cypher(label: str) -> str:
    assert label in onto.ENTITY_TYPES  # labels cannot be parameters, so only ontology names may be inlined
    return f"""
UNWIND $rows AS r
MERGE (n:OntoEntity:`{label}` {{id: r.id}})
SET n.name = CASE WHEN n.name IS NULL OR n.name = n.id THEN r.name ELSE n.name END
SET n += r.props
WITH n
MATCH (c:OntoChunk {{id: $chunk_id}})
MERGE (c)-[:MENTIONS]->(n)
"""


def relation_cypher(source: str, rel: str, target: str) -> str:
    assert (source, rel, target) in onto.ALLOWED
    return f"""
UNWIND $rows AS r
MATCH (a:OntoEntity:`{source}` {{id: r.s}}), (b:OntoEntity:`{target}` {{id: r.t}})
MERGE (a)-[:`{rel}`]->(b)
"""


def extract_ontology(oai, text: str) -> dict:
    resp = oai.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": onto.extraction_prompt()}, {"role": "user", "content": text}],
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {"entities": [], "relations": []}


def write_chunk(tx, doc_id, doc_name, chunk_id, index, text, vec, entities, relations):
    tx.run(WRITE_CHUNK, doc_id=doc_id, doc_name=doc_name, chunk_id=chunk_id, text=text, index=index)
    if vec is not None:
        tx.run(SET_EMBEDDING, chunk_id=chunk_id, vec=vec)
    by_label: dict[str, list] = {}
    for e in entities.values():
        by_label.setdefault(e["label"], []).append({"id": e["id"], "name": e["name"], "props": e["props"]})
    for label, rows in by_label.items():
        tx.run(entity_cypher(label), rows=rows, chunk_id=chunk_id)
    by_relation: dict[tuple, list] = {}
    for sl, sid, rel, tl, tid in relations:
        by_relation.setdefault((sl, rel, tl), []).append({"s": sid, "t": tid})
    for (sl, rel, tl), rows in by_relation.items():
        tx.run(relation_cypher(sl, rel, tl), rows=rows)


def main(data_dir: str | None = None, store: str = "both", workers: int = 4, limit: int = 0):
    documents = list(load_documents(data_dir))
    if not documents:
        sys.exit("No .pdf/.txt/.md documents found (check the blob container or the data folder).")

    jobs = []  # (file name, doc id, chunk number, text)
    for file_name, doc_key, full_text in documents:
        doc_id = sha(doc_key)
        jobs += [(file_name, doc_id, i, text) for i, text in enumerate(chunk_text(full_text))]
    if limit:
        jobs = jobs[:limit]
    print(f"{len(documents)} documents, {len(jobs)} chunks")

    oai = openai_client()
    texts = [j[3] for j in jobs]
    vectors = embed(oai, texts)
    print(f"Embedded {len(vectors)} chunks; extracting entities with the ontology ({workers} at a time)...")
    with ThreadPoolExecutor(workers) as pool:
        extractions = list(pool.map(lambda t: extract_ontology(oai, t), texts))

    stats, seen = Counter(), {}
    azure_docs = []
    driver_fn, database = neo4j_target()
    with driver_fn() as driver, driver.session(database=database) as session:
        ensure_graph_schema(session)
        for (file_name, doc_id, i, text), vec, raw in zip(jobs, vectors, extractions):
            entities, relations, st = onto.validate(raw)
            stats.update(st)
            seen.update(entities)
            chunk_id = f"{doc_id}-{i}"
            session.execute_write(
                write_chunk, doc_id, file_name, chunk_id, i, text,
                vec if store in ("both", "neo4j") else None, entities, relations,
            )
            azure_docs.append({"id": chunk_id, "content": text, "source": file_name,
                               "entities": [e["name"] for e in entities.values()], "embedding": vec})

    if store in ("both", "azure"):
        ensure_onto_search_index()
        search = onto_search_client()
        for i in range(0, len(azure_docs), 100):
            search.merge_or_upload_documents(azure_docs[i : i + 100])

    by_type = Counter(label for label, _ in seen)
    print("\nEntities by type: " + ", ".join(f"{t} {n}" for t, n in by_type.most_common()))
    print(f"Relations kept {stats['relations kept']}, repaired {stats['relations repaired']}, "
          f"flipped {stats['relations flipped']}")
    dropped = [(k, n) for k, n in stats.items() if k.startswith("dropped")]
    if dropped:
        print("Dropped by validation (the model went outside the ontology):")
        for k, n in sorted(dropped, key=lambda kv: -kv[1])[:10]:
            print(f"  {n:>3}  {k}")
    print("Done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", choices=["both", "neo4j", "azure"], default="both")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(store=a.store, workers=a.workers, limit=a.limit)
