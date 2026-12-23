"""Try the common-ontology extraction on a few chunks and show what would go into the graph.

Reads chunk text from the v1 Neo4j instance in a read-only session and calls Azure OpenAI. Writes nothing to any
database; the result is printed and saved to common_ontology/output/dry_run_<timestamp>.json.

Usage: python -m common_ontology.dry_run [doc_prefix:index ...]     (default: 01_:2 02_:2 03_:1 05_:11)
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from neo4j import READ_ACCESS

from graphrag.clients import openai_client
from v1.db import NEO4J_DB, neo4j_driver

from .extract import extract
from .vocabulary import load

DEFAULT = ["01_:2", "02_:2", "03_:1", "05_:11"]
OUT_DIR = Path(__file__).parent / "output"

GET_CHUNK = """
MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)
WHERE d.name STARTS WITH $prefix AND c.index = $index
RETURN c.id AS id, d.name AS doc, c.text AS text
"""


def read_chunks(specs: list[str]) -> list[dict]:
    logging.disable(logging.WARNING)  # hide driver notices
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB, default_access_mode=READ_ACCESS) as s:
        rows = []
        for spec in specs:
            prefix, index = spec.rsplit(":", 1)
            row = s.run(GET_CHUNK, prefix=prefix, index=int(index)).single()
            if row is None:
                sys.exit(f"No chunk {spec}")
            rows.append(row.data())
    return rows


def show(chunk: dict, r: dict):
    print(f"\n{'=' * 100}\n{chunk['doc']}  chunk {chunk['id']}  ({r['seconds']}s, "
          f"{r['usage']['input']} in / {r['usage']['output']} out tokens)\n{'-' * 100}")
    print(chunk["text"].strip())
    print(f"{'-' * 100}\nENTITIES kept {len(r['entities'])} of {r['raw_counts']['entities']}")
    for e in r["entities"]:
        props = ", ".join(f"{k}={v}" for k, v in e["properties"].items())
        alias = f"  aliases={e['aliases']}" if e["aliases"] else ""
        print(f"  {e['ref']:<4} {e['type']:<20} {e['name']}{'  {' + props + '}' if props else ''}{alias}")
    print(f"RELATIONS kept {len(r['relations'])} of {r['raw_counts']['relations']}")
    names = {e["ref"]: e["name"] for e in r["entities"]}
    for x in r["relations"]:
        flag = "" if x["evidence_found"] else "   [evidence not found verbatim]"
        print(f"  {names[x['source']]} -[{x['relationship']}]-> {names[x['target']]}{flag}")
    print(f"REJECTED by validation: {len(r['rejected'])}")
    for msg in r["rejected"]:
        print(f"  - {msg}")


def main():
    specs = sys.argv[1:] or DEFAULT
    chunks = read_chunks(specs)
    oai, ont = openai_client(), load()
    results = []
    for c in chunks:
        r = extract(oai, c["id"], c["text"], ont)
        show(c, r)
        results.append({**r, "doc": c["doc"], "text": c["text"]})
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"dry_run_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    tokens = sum(r["usage"]["input"] + r["usage"]["output"] for r in results)
    print(f"\nSaved {out}  |  {len(results)} chunks, {tokens} tokens in total")


if __name__ == "__main__":
    main()
