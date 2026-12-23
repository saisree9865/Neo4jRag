"""Build the common-ontology (schema.org) knowledge graph in its own Neo4j instance.

1. Copy the 42 chunks (text + embeddings) and their documents from the v1 instance (read-only there), and create
   the same vector and full-text indexes, so retrieval in this instance matches v1 and chunk ids match the
   Azure AI Search index.
2. Load the schema.org class hierarchy as (:Class)-[:SUBCLASS_OF]->(:Class).
3. Extract every chunk with the ontology (Structured Outputs + SHACL). Results are cached in
   output/extractions.json, so re-running does not pay for extraction again unless the ontology or prompt changed.
4. Merge mentions of the same thing across chunks (same identifier, code, name or alias within a type family)
   and write typed nodes, with every superclass as an extra label: a Patient node is :Thing:Person:Patient.
   Each node links back to the chunks that mention it; each relationship keeps its evidence quotes and chunk ids.
5. Print graph health and check the graph's totals against the known answers in eval/dataset.json.

Usage: python -m common_ontology.ingest [--reextract] [--workers 4]
"""
import argparse
import hashlib
import json
import logging
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import READ_ACCESS

from graphrag.clients import CHAT_MODEL, openai_client
from v1.db import NEO4J_DB as V1_DB, neo4j_driver as v1_driver

from .db import NEO4J_DB, neo4j_driver
from .extract import extract, system_prompt
from .vocabulary import SHAPES_FILE, Ontology, load

VECTOR_INDEX = "chunk_embedding"
FULLTEXT_INDEX = "chunk_text"
OUT_DIR = Path(__file__).parent / "output"
CACHE = OUT_DIR / "extractions.json"

# Value objects and events that belong to one claim/price entry: never merged across chunks
CHUNK_LOCAL = {"MonetaryAmount", "PayAction", "Offer"}
# Type families whose members may be merged (e.g. "Radiology department" typed Organization in one chunk and
# MedicalOrganization in another); every other type only merges with itself
FAMILIES = ("Person", "Organization")
TITLES = re.compile(r"^(dr|mr|mrs|ms|prof)\.?\s+", re.I)

# Known answers from eval/dataset.json (q4, q5, q8, q9, q10), used to check the graph's numbers
EXPECTED = {"claims": 26, "denied claims": 4, "billed total": 53330.00,
            "insurer paid total": 13590.96, "patient responsibility total": 6499.54}

READ_SOURCE = """
MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)
RETURN d.id AS doc_id, d.name AS doc_name, c.id AS id, c.text AS text, c.index AS index, c.embedding AS embedding
ORDER BY d.name, c.index
"""

WRITE_LEXICAL = """
UNWIND $rows AS r
MERGE (d:Document {id: r.doc_id}) SET d.name = r.doc_name
MERGE (c:Chunk {id: r.id}) SET c.text = r.text, c.index = r.index
MERGE (d)-[:HAS_CHUNK]->(c)
WITH c, r
CALL db.create.setNodeVectorProperty(c, 'embedding', r.embedding)
"""

WRITE_CLASSES = """
UNWIND $classes AS k
MERGE (c:Class {name: k.name}) SET c.iri = k.iri, c.comment = k.comment
WITH c, k
UNWIND k.parents AS p
MERGE (pc:Class {name: p})
MERGE (c)-[:SUBCLASS_OF]->(pc)
"""

WRITE_MENTIONS = """
UNWIND $rows AS r
MATCH (c:Chunk {id: r.chunk_id})
MATCH (n:Thing {id: r.node_id})
MERGE (c)-[:MENTIONS]->(n)
"""


def rel_type(prop: str) -> str:
    """schema.org property name -> Neo4j relationship type (worksFor -> WORKS_FOR)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", prop).upper()


def canon(name: str) -> str:
    return re.sub(r"[^\w]+", " ", TITLES.sub("", name.strip())).lower().strip()


def fingerprint(ont: Ontology) -> str:
    """Changes when the ontology, shapes, prompt or model change, which invalidates the extraction cache."""
    parts = [system_prompt(ont), json.dumps(ont.json_schema(), sort_keys=True), SHAPES_FILE.read_text("utf-8"), CHAT_MODEL]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]


def read_source() -> list[dict]:
    with v1_driver() as driver, driver.session(database=V1_DB, default_access_mode=READ_ACCESS) as s:
        return [r.data() for r in s.run(READ_SOURCE)]


def extract_all(chunks: list[dict], ont: Ontology, reextract: bool, workers: int) -> tuple[dict, list[str]]:
    fp = fingerprint(ont)
    cache = json.loads(CACHE.read_text("utf-8")) if CACHE.exists() and not reextract else {}
    done = cache.get("chunks", {}) if cache.get("fingerprint") == fp else {}
    todo = [c for c in chunks if c["id"] not in done]
    print(f"Extraction: {len(chunks) - len(todo)} chunks cached, {len(todo)} to extract (fingerprint {fp})")
    failures = []
    if todo:
        oai = openai_client()

        def one(c):
            try:
                return c["id"], extract(oai, c["id"], c["text"], ont)
            except Exception as e:  # any failure quarantines only this chunk; the others are kept and cached
                return c["id"], f"{type(e).__name__}: {e}"

        with ThreadPoolExecutor(workers) as pool:
            for i, (cid, r) in enumerate(pool.map(one, todo), 1):
                if isinstance(r, str):
                    failures.append(r)  # quarantined: this chunk gets no graph, and it is reported
                else:
                    done[cid] = r
                print(f"  {i}/{len(todo)} {cid}: " + (f"FAILED {r}" if isinstance(r, str) else
                      f"{len(r['entities'])} entities, {len(r['relations'])} relations, {len(r['rejected'])} rejected"
                      + (f" (repaired after {len(r['first_try_rejected'])} validation errors)" if r["repaired"] else "")))
        OUT_DIR.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps({"fingerprint": fp, "chunks": done}, indent=1, ensure_ascii=False), "utf-8")
    return {c["id"]: done[c["id"]] for c in chunks if c["id"] in done}, failures


def resolve(ont: Ontology, extractions: dict) -> tuple[dict, list[dict], list[str]]:
    """Merge mentions of the same thing across chunks (union-find over identifier, code, name and alias keys).
    Returns nodes by id, relationships, and property conflicts found while merging."""
    family = lambda t: next((f for f in FAMILIES if t == f or f in ont.ancestors(t)), t)
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mentions = {}
    for cid, r in extractions.items():
        for e in r["entities"]:
            m = (cid, e["ref"])
            mentions[m] = e
            t, props = e["type"], e["properties"]
            if t in CHUNK_LOCAL:
                keys = [(t, "local", cid, e["ref"])]
            elif t == "MedicalCode" and props.get("codeValue"):
                keys = [(t, "code", props["codeValue"].upper())]
            else:
                # Aliases only identify people and organizations; for other types they are generic ("HMO", "PPO").
                # Names of 3 characters or fewer ("PPO") are too generic to identify anything across chunks.
                names = [e["name"], *e["aliases"]] if family(t) in FAMILIES else [e["name"]]
                keys = [(family(t), "name", canon(n)) for n in names
                        if len(canon(n)) > 3 or family(t) in FAMILIES]
                if props.get("identifier"):
                    keys.append((family(t), "id", props["identifier"].upper()))
            for k in keys:
                parent[find(k)] = find(m)  # attach every key to the mention, joining clusters that share a key

    clusters = defaultdict(list)
    for m in mentions:
        clusters[find(m)].append(m)

    nodes, node_of, conflicts = {}, {}, []
    for members in clusters.values():
        ents = [mentions[m] for m in members]
        cls = max((e["type"] for e in ents), key=lambda t: len(ont.ancestors(t)))  # most specific type
        node_id = hashlib.sha1(repr(sorted(members)).encode()).hexdigest()[:16]
        props = {}
        for e in ents:
            for k, v in e["properties"].items():
                if k not in props:
                    props[k] = v
                elif props[k] != v and str(v).lower() != str(props[k]).lower():
                    conflicts.append(f"{ents[0]['name']}: {k} = {props[k]!r} vs {v!r} (kept the first)")
        names = sorted({e["name"] for e in ents}, key=lambda n: (-len(n), n))
        aliases = sorted({a for e in ents for a in e["aliases"]} | set(names[1:]))
        nodes[node_id] = {"id": node_id, "class": cls, "labels": [cls, *ont.ancestors(cls)], "name": names[0],
                          "aliases": aliases, "props": props, "chunks": sorted({m[0] for m in members})}
        for m in members:
            node_of[m] = node_id

    rels = {}
    for cid, r in extractions.items():
        for x in r["relations"]:
            s, t = node_of[(cid, x["source"])], node_of[(cid, x["target"])]
            if s == t:
                continue
            key = (s, x["relationship"], t)
            rel = rels.setdefault(key, {"source": s, "target": t, "property": x["relationship"],
                                        "evidence": [], "chunks": []})
            if x["evidence"] not in rel["evidence"]:
                rel["evidence"].append(x["evidence"])
            if cid not in rel["chunks"]:
                rel["chunks"].append(cid)
    return nodes, list(rels.values()), conflicts


def setup(s, dims: int, ont: Ontology):
    for q in ("CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
              "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
              "CREATE CONSTRAINT thing_id IF NOT EXISTS FOR (n:Thing) REQUIRE n.id IS UNIQUE",
              "CREATE CONSTRAINT class_name IF NOT EXISTS FOR (c:Class) REQUIRE c.name IS UNIQUE"):
        s.run(q)
    s.run(f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:Chunk) ON c.embedding "
          "OPTIONS {indexConfig: {`vector.dimensions`: $dims, `vector.similarity_function`: 'cosine'}}", dims=dims)
    s.run(f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]")
    s.run("CREATE FULLTEXT INDEX thing_name IF NOT EXISTS FOR (n:Thing) ON EACH [n.name, n.identifier, n.codeValue]")
    s.run("CALL db.awaitIndexes(120)")


def write_graph(s, ont: Ontology, nodes: dict, rels: list[dict]):
    # Replace, don't add: node ids depend on the extraction, so a re-run would otherwise leave the old graph behind.
    # Only the ontology layer is cleared; documents and chunks stay.
    for label in ("Thing", "Class"):
        while s.run(f"MATCH (n:`{label}`) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS c").single()["c"]:
            pass
    classes = [{"name": n, "iri": f"https://schema.org/{n}", "comment": c.comment, "parents": c.parents}
               for n, c in ont.classes.items()]
    s.run(WRITE_CLASSES, classes=classes)

    by_labels = defaultdict(list)
    for n in nodes.values():
        by_labels[tuple(n["labels"])].append({"id": n["id"], "props": {**n["props"], "name": n["name"],
                                              "aliases": n["aliases"], "class": n["class"]}})
    for labels, rows in by_labels.items():
        label_str = ":".join(f"`{l}`" for l in labels if l in ont.classes)  # labels come from the ontology only
        s.run(f"UNWIND $rows AS r MERGE (n:Thing {{id: r.id}}) SET n:{label_str}, n += r.props", rows=rows)

    s.run(WRITE_MENTIONS, rows=[{"chunk_id": c, "node_id": n["id"]} for n in nodes.values() for c in n["chunks"]])

    by_type = defaultdict(list)
    for r in rels:
        by_type[r["property"]].append(r)
    for prop, rows in by_type.items():
        if prop not in ont.properties:
            continue
        s.run(f"""UNWIND $rows AS r
                  MATCH (a:Thing {{id: r.source}}), (b:Thing {{id: r.target}})
                  MERGE (a)-[x:`{rel_type(prop)}`]->(b)
                  SET x.schema = $iri, x.evidence = r.evidence, x.chunks = r.chunks""",
              rows=rows, iri=f"https://schema.org/{prop}")


HEALTH = {
    "claims": "MATCH (i:Invoice) RETURN count(i) AS v",
    "denied claims": "MATCH (i:Invoice {paymentStatus: 'PaymentDeclined'}) RETURN count(i) AS v",
    "billed total": "MATCH (:Invoice)-[:TOTAL_PAYMENT_DUE]->(m:MonetaryAmount) RETURN round(sum(m.value), 2) AS v",
    "insurer paid total": "MATCH (p:PayAction {actionStatus: 'CompletedActionStatus'})-[:AGENT]->(:Organization) "
                          "RETURN round(sum(p.price), 2) AS v",
    "patient responsibility total": "MATCH (p:PayAction)-[:AGENT]->(:Person) RETURN round(sum(p.price), 2) AS v",
}


def health(s) -> dict:
    out = {
        "nodes by type": {r["c"]: r["n"] for r in s.run(
            "MATCH (n:Thing) RETURN n.class AS c, count(*) AS n ORDER BY n DESC")},
        "relationships by type": {r["t"]: r["n"] for r in s.run(
            "MATCH (:Thing)-[r]->(:Thing) RETURN type(r) AS t, count(*) AS n ORDER BY n DESC")},
        "same name, several nodes": [r.data() for r in s.run(
            "MATCH (n:Thing) WITH toLower(n.name) AS name, collect(n.class) AS classes WHERE size(classes) > 1 "
            "RETURN name, classes")],
        "nodes with no relationship": s.run("MATCH (n:Thing) WHERE NOT (n)--(:Thing) RETURN count(n) AS v").single()["v"],
        "checks": {},
    }
    for name, q in HEALTH.items():
        got = s.run(q).single()["v"]
        out["checks"][name] = {"graph": got, "expected": EXPECTED[name], "ok": got == EXPECTED[name]}
    return out


def print_health(h: dict, conflicts: list[str], failures: list[str]):
    print("\n=== Graph health")
    print(f"node types ({len(h['nodes by type'])}):", ", ".join(f"{k} {v}" for k, v in h["nodes by type"].items()))
    print(f"relationship types ({len(h['relationships by type'])}):",
          ", ".join(f"{k} {v}" for k, v in h["relationships by type"].items()))
    print("same name on several nodes:", h["same name, several nodes"] or "none")
    print("nodes with no relationship:", h["nodes with no relationship"])
    print("property conflicts while merging:", len(conflicts))
    for c in conflicts[:15]:
        print("  -", c)
    print("chunks that failed extraction:", failures or "none")
    print("\n=== Checks against known answers (eval/dataset.json)")
    for name, c in h["checks"].items():
        print(f"  {'OK  ' if c['ok'] else 'DIFF'} {name:<30} graph {c['graph']!s:>10}   expected {c['expected']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reextract", action="store_true", help="ignore the extraction cache")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.disable(logging.WARNING)  # hide driver notices

    ont = load()
    chunks = read_source()
    if not chunks:
        sys.exit("No chunks found in the v1 instance.")
    print(f"Read {len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents in the v1 instance (read-only)")
    extractions, failures = extract_all(chunks, ont, args.reextract, args.workers)
    nodes, rels, conflicts = resolve(ont, extractions)
    mentions = sum(len(r["entities"]) for r in extractions.values())
    print(f"Resolved {mentions} entity mentions into {len(nodes)} nodes; {len(rels)} relationships")

    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        setup(s, len(chunks[0]["embedding"]), ont)
        s.run(WRITE_LEXICAL, rows=chunks)
        write_graph(s, ont, nodes, rels)
        h = health(s)
    print_health(h, conflicts, failures)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "ingest_report.json").write_text(json.dumps({"health": h, "conflicts": conflicts, "failures": failures},
                                                           indent=1, ensure_ascii=False, default=str), "utf-8")


if __name__ == "__main__":
    main()
