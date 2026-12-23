"""Delete everything in the common-ontology Neo4j instance (only that instance; graphrag and v1 are refused).

Usage: python -m common_ontology.reset --yes
"""
import sys

from .db import NEO4J_DB, neo4j_driver
from .ingest import FULLTEXT_INDEX, VECTOR_INDEX


def main():
    if "--yes" not in sys.argv:
        sys.exit("This deletes everything in the common-ontology Neo4j instance. Re-run with --yes to confirm.")
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        while s.run("MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS c").single()["c"]:
            pass
        for idx in (VECTOR_INDEX, FULLTEXT_INDEX, "thing_name"):
            s.run(f"DROP INDEX {idx} IF EXISTS")
        print("Nodes remaining:", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])


if __name__ == "__main__":
    main()
