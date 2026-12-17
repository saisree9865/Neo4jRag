"""Delete all data (and the v1 indexes) from Neo4j only. Azure AI Search is not touched.

Usage: python -m v1.reset --yes
"""
import sys

from .db import NEO4J_DB, neo4j_driver
from .ingest import FULLTEXT_INDEX, VECTOR_INDEX


def main():
    if "--yes" not in sys.argv:
        sys.exit("This deletes everything in Neo4j. Re-run with --yes to confirm.")
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        while s.run("MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS c").single()["c"]:
            pass
        s.run(f"DROP INDEX {VECTOR_INDEX} IF EXISTS")
        s.run(f"DROP INDEX {FULLTEXT_INDEX} IF EXISTS")
        print("Neo4j nodes remaining:", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])


if __name__ == "__main__":
    main()
