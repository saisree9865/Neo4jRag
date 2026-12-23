"""Storage for the ontology graph: which Neo4j instance, the schema and indexes, and the Azure AI Search index.

Ontology nodes use their own labels (OntoDocument, OntoChunk, OntoEntity plus the type label such as Doctor), so
they sit next to the v1/v2 graphs in the same instance without touching them.
"""
import os

from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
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

from graphrag.clients import EMBED_DIMS, search_index_client

from .ontology import ENTITY_TYPES

ONTO_INDEX = os.getenv("ONTO_SEARCH_INDEX", "graphrag-onto-chunks")
VECTOR_INDEX = "onto_chunk_embedding"
CHUNK_TEXT_INDEX = "onto_chunk_text"
ENTITY_NAME_INDEX = "onto_entity_name"


def neo4j_target():
    """(driver factory, database). Default: the second Aura instance (the *V1 values in .env).
    Set ONTO_NEO4J=v2 to use the main instance instead."""
    if os.getenv("ONTO_NEO4J", "v1").lower() == "v2":
        from graphrag.clients import NEO4J_DB, neo4j_driver
    else:
        from v1.db import NEO4J_DB, neo4j_driver
    return neo4j_driver, NEO4J_DB


def ensure_graph_schema(session):
    statements = [
        "CREATE CONSTRAINT onto_document_id IF NOT EXISTS FOR (d:OntoDocument) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT onto_chunk_id IF NOT EXISTS FOR (c:OntoChunk) REQUIRE c.id IS UNIQUE",
    ] + [
        f"CREATE CONSTRAINT onto_{label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        for label in ENTITY_TYPES
    ]
    for q in statements:
        session.run(q)
    session.run(
        f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (c:OntoChunk) ON c.embedding "
        "OPTIONS {indexConfig: {`vector.dimensions`: $dims, `vector.similarity_function`: 'cosine'}}",
        dims=EMBED_DIMS,
    )
    session.run(f"CREATE FULLTEXT INDEX {CHUNK_TEXT_INDEX} IF NOT EXISTS FOR (c:OntoChunk) ON EACH [c.text]")
    session.run(f"CREATE FULLTEXT INDEX {ENTITY_NAME_INDEX} IF NOT EXISTS FOR (n:OntoEntity) ON EACH [n.name, n.id]")
    session.run("CALL db.awaitIndexes(120)")


def _credential():
    key = os.getenv("AZURE_SEARCH_API_KEY")
    return AzureKeyCredential(key) if key else DefaultAzureCredential()


def onto_search_client() -> SearchClient:
    return SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], ONTO_INDEX, _credential())


def ensure_onto_search_index():
    search_index_client().create_or_update_index(SearchIndex(
        name=ONTO_INDEX,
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
    ))
