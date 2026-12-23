"""Delete the ontology graph (OntoDocument, OntoChunk, OntoEntity nodes and their indexes) and its Azure AI Search
index. The v1 and v2 graphs and indexes are not touched.

Usage: python -m ontology_rag.reset --yes
"""
import sys

from azure.core.exceptions import ResourceNotFoundError

from graphrag.clients import search_index_client

from .stores import CHUNK_TEXT_INDEX, ENTITY_NAME_INDEX, ONTO_INDEX, VECTOR_INDEX, neo4j_target


def main():
    if "--yes" not in sys.argv:
        sys.exit("This deletes the ontology graph and its search index. Re-run with --yes to confirm.")
    driver_fn, database = neo4j_target()
    with driver_fn() as driver, driver.session(database=database) as s:
        while s.run("MATCH (n) WHERE n:OntoEntity OR n:OntoChunk OR n:OntoDocument "
                    "WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS c").single()["c"]:
            pass
        for index in (VECTOR_INDEX, CHUNK_TEXT_INDEX, ENTITY_NAME_INDEX):
            s.run(f"DROP INDEX {index} IF EXISTS")
        left = s.run("MATCH (n) WHERE n:OntoEntity OR n:OntoChunk OR n:OntoDocument RETURN count(n) AS c").single()["c"]
        print(f"Ontology nodes remaining: {left}")
    try:
        search_index_client().delete_index(ONTO_INDEX)
        print(f"Deleted search index '{ONTO_INDEX}'")
    except ResourceNotFoundError:
        print(f"Search index '{ONTO_INDEX}' did not exist")


if __name__ == "__main__":
    main()
