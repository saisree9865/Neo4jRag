"""Build the knowledge graph in Neo4j and the chunk index in Azure AI Search."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from pypdf import PdfReader

from .clients import (
    CHAT_MODEL, EMBED_DIMS, INDEX_NAME, NEO4J_DB,
    embed, neo4j_driver, openai_client, search_client, search_index_client,
)

CHUNK_CHARS = 1500
OVERLAP = 200

EXTRACT_PROMPT = """Extract a knowledge graph from the text.
Return JSON: {"entities":[{"name":str,"type":str,"description":str}],
"relations":[{"source":str,"target":str,"type":str,"description":str}]}
Rules: use canonical, specific entity names; relation "type" is UPPER_SNAKE_CASE;
source/target must be names listed in entities; no invented facts."""


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


MIN_CHARS = 200
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _sections(text: str) -> list[str]:
    """Split markdown at headings. Each section keeps its heading and a 'parent > ...' context line."""
    sections: list[str] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body and any(not HEADING.match(l) for l in body.splitlines()):
            parents = [t for _, t in stack[:-1]] if stack and HEADING.match(body.splitlines()[0]) else [t for _, t in stack]
            sections.append((f"[{' > '.join(parents)}]\n" if parents else "") + body)
        buf.clear()

    for raw in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw).rstrip()
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
        buf.append(line)
    flush()
    return sections


def _split_long(text: str) -> list[str]:
    """Split an oversized section at sentence/line boundaries into chunks of at most CHUNK_CHARS, with overlap."""
    pieces: list[str] = []
    for p in re.split(r"(?<=[.!?])\s+|\n+", text):
        p = p.strip()
        while len(p) > CHUNK_CHARS:  # no natural boundary: hard split
            pieces.append(p[: CHUNK_CHARS])
            p = p[CHUNK_CHARS - OVERLAP :]
        if p:
            pieces.append(p)

    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > CHUNK_CHARS:
            chunks.append(cur)
            tail = cur[-OVERLAP:]
            cur = (tail[tail.find(" ") + 1 :] + " " + p) if " " in tail else p
            if len(cur) > CHUNK_CHARS:
                cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def chunk_text(text: str) -> list[str]:
    """Hybrid chunking: structure first (headings), then size limits (sentence split + overlap), merging tiny sections."""
    chunks: list[str] = []
    pending = ""
    for sec in _sections(text) or [text.strip()]:
        if not sec:
            continue
        if len(sec) > CHUNK_CHARS:
            if pending:
                chunks.append(pending)
                pending = ""
            chunks.extend(_split_long(sec))
        elif len(sec) < MIN_CHARS and len(pending) + len(sec) + 2 <= CHUNK_CHARS:
            pending = f"{pending}\n\n{sec}".strip()
        else:
            if pending and len(pending) + len(sec) + 2 <= CHUNK_CHARS and len(pending) < MIN_CHARS:
                sec = f"{pending}\n\n{sec}"
            elif pending:
                chunks.append(pending)
            pending = ""
            if len(sec) < MIN_CHARS:
                pending = sec
            else:
                chunks.append(sec)
    if pending:
        chunks.append(pending)
    return [c for c in chunks if c.strip()]


def sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def extract(client, chunk: str) -> dict:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": chunk}],
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {"entities": [], "relations": []}


def ensure_neo4j_schema(session):
    for q in (
        "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    ):
        session.run(q)


def ensure_search_index():
    idx = SearchIndex(
        name=INDEX_NAME,
        fields=[
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SimpleField(name="source", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="entities", type=SearchFieldDataType.Collection(SearchFieldDataType.String), filterable=True),
            SearchField(
                name="embedding",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=EMBED_DIMS,
                vector_search_profile_name="vec-profile",
            ),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[VectorSearchProfile(name="vec-profile", algorithm_configuration_name="hnsw")],
        ),
    )
    search_index_client().create_or_update_index(idx)


WRITE_GRAPH = """
MERGE (d:Document {id:$doc_id}) SET d.name=$doc_name
MERGE (c:Chunk {id:$chunk_id}) SET c.text=$text, c.index=$index
MERGE (d)-[:HAS_CHUNK]->(c)
WITH c
UNWIND $entities AS e
  MERGE (n:Entity {id:e.id})
  ON CREATE SET n.name=e.name, n.type=e.type, n.description=e.description
  MERGE (c)-[:MENTIONS]->(n)
"""

WRITE_RELS = """
UNWIND $rels AS r
MATCH (a:Entity {id:r.source}), (b:Entity {id:r.target})
MERGE (a)-[x:`{rel_type}`]->(b)
ON CREATE SET x.description=r.description
"""


SUPPORTED = {".pdf", ".txt", ".md"}
SKIP_PREFIXES = ("08_",)  # sample test questions: indexing them would leak answers into retrieval


def load_documents(data_dir: str | None):
    """Yield (file_name, doc_key, text). Reads from Blob Storage when configured, otherwise from a local folder."""
    conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if conn:
        from azure.storage.blob import ContainerClient

        container = os.getenv("AZURE_STORAGE_CONTAINER", "documents")
        client = ContainerClient.from_connection_string(conn, container)
        for blob in client.list_blobs():
            if Path(blob.name).suffix.lower() not in SUPPORTED or Path(blob.name).name.startswith(SKIP_PREFIXES):
                continue
            data = client.download_blob(blob.name).readall()
            if blob.name.lower().endswith(".pdf"):
                import io
                text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
            else:
                text = data.decode("utf-8", errors="ignore")
            yield Path(blob.name).name, f"blob:{container}/{blob.name}", text
        return

    folder = Path(data_dir or os.getenv("DATA_DIR", "data"))
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in SUPPORTED and not p.name.startswith(SKIP_PREFIXES):
            yield p.name, str(p), read_file(p)


def main(data_dir: str | None = None):
    documents = list(load_documents(data_dir))
    if not documents:
        sys.exit("No .pdf/.txt/.md documents found (check the blob container or the data folder).")

    oai = openai_client()
    ensure_search_index()
    search = search_client()

    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as session:
        ensure_neo4j_schema(session)
        for file_name, doc_key, full_text in documents:
            doc_id = sha(doc_key)
            chunks = chunk_text(full_text)
            print(f"{file_name}: {len(chunks)} chunks")
            vectors = embed(oai, chunks)
            docs = []
            for i, (text, vec) in enumerate(zip(chunks, vectors)):
                chunk_id = f"{doc_id}-{i}"
                g = extract(oai, text)
                ents = {}
                for e in g.get("entities", []):
                    if e.get("name"):
                        ents[norm(e["name"])] = {
                            "id": norm(e["name"]),
                            "name": e["name"].strip(),
                            "type": e.get("type", "Unknown"),
                            "description": e.get("description", ""),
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
                if rels:
                    # Relationship types can't be query parameters, so write one batch per (sanitised) type
                    by_type: dict[str, list] = {}
                    for r in rels:
                        by_type.setdefault(r["type"].strip("_") or "RELATED", []).append(r)
                    for rel_type, batch in by_type.items():
                        session.run(WRITE_RELS.replace("{rel_type}", rel_type), rels=batch)
                docs.append({
                    "id": chunk_id, "content": text, "source": file_name,
                    "entities": list(ents), "embedding": vec,
                })
            for i in range(0, len(docs), 100):
                search.merge_or_upload_documents(docs[i : i + 100])
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
