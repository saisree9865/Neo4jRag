"""Delete ALL data from Neo4j and the Azure AI Search index (ingest recreates the index).

Usage: python -m graphrag.reset --yes
"""
import sys

from azure.core.exceptions import ResourceNotFoundError

from .clients import INDEX_NAME, NEO4J_DB, neo4j_driver, search_index_client


def main():
    if "--yes" not in sys.argv:
        sys.exit("This deletes everything in Neo4j and the search index. Re-run with --yes to confirm.")

    with neo4j_driver() as driver, driver.session(database=NEO4J_DB) as s:
        # Batched so large graphs don't exceed transaction memory
        while s.run("MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS c").single()["c"]:
            pass
        left = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        print(f"Neo4j nodes remaining: {left}")

    try:
        search_index_client().delete_index(INDEX_NAME)
        print(f"Deleted search index '{INDEX_NAME}'")
    except ResourceNotFoundError:
        print(f"Search index '{INDEX_NAME}' did not exist")


if __name__ == "__main__":
    main()
