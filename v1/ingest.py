"""v1: Neo4j only. Chunks, embeddings, vector + full-text indexes and the entity graph all live in Neo4j.

Reuses the readers, chunker and entity extractor from graphrag.ingest. No Azure AI Search is used.
Usage: python -m v1.ingest
"""
import re
import sys

from graphrag.clients import EMBED_DIMS, embed, openai_client
from graphrag.ingest import (
    WRITE_GRAPH, WRITE_RELS, chunk_text, ensure_neo4j_schema, extract, load_documents, norm, sha,
)

from .db import NEO4J_DB, neo4j_driver

VECTOR_INDEX = "chunk_embedding"
FULLTEXT_INDEX = "chunk_text"

SET_EMBEDDING = """
MATCH (c:Chunk {id:$chunk_id})
CALL db.create.setNodeVectorProperty(c, 'embedding', $vec)
"""


def ensure_indexes(session):
    session.run(
        f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
        "OPTIONS {indexConfig: {`vector.dimensions`: $dims, `vector.similarity_function`: 'cosine'}}",
        dims=EMBED_DIMS,
    )
    session.run(f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]")
    session.run("CALL db.awaitIndexes(120)")


def main(data_dir: str | None = None):
    documents = list(load_documents(data_dir))
    if not documents:
        sys.exit("No .pdf/.txt/.md documents found (check the blob container or the data folder).")

    oai = openai_client()
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as session:
        ensure_neo4j_schema(session)
        ensure_indexes(session)
        for file_name, doc_key, full_text in documents:
            doc_id = sha(doc_key)
            chunks = chunk_text(full_text)
            print(f"{file_name}: {len(chunks)} chunks")
            vectors = embed(oai, chunks)
            for i, (text, vec) in enumerate(zip(chunks, vectors)):
                chunk_id = f"{doc_id}-{i}"
                g = extract(oai, text)
                ents = {}
                for e in g.get("entities", []):
                    if e.get("name"):
                        ents[norm(e["name"])] = {
                            "id": norm(e["name"]), "name": e["name"].strip(),
                            "type": e.get("type", "Unknown"), "description": e.get("description", ""),
                        }
                rels = [
                    {"source": norm(r["source"]), "target": norm(r["target"]),
                     "type": re.sub(r"\W+", "_", r.get("type", "RELATED")).upper(),
                     "description": r.get("description", "")}
                    for r in g.get("relations", [])
                    if r.get("source") and r.get("target") and norm(r["source"]) in ents and norm(r["target"]) in ents
                ]
                session.run(
                    WRITE_GRAPH, doc_id=doc_id, doc_name=file_name, chunk_id=chunk_id,
                    text=text, index=i, entities=list(ents.values()),
                )
                session.run(SET_EMBEDDING, chunk_id=chunk_id, vec=vec)
                by_type: dict[str, list] = {}
                for r in rels:
                    by_type.setdefault(r["type"].strip("_") or "RELATED", []).append(r)
                for rel_type, batch in by_type.items():
                    session.run(WRITE_RELS.replace("{rel_type}", rel_type), rels=batch)
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
