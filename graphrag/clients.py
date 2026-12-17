import os

import certifi
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from dotenv import load_dotenv
from neo4j import GraphDatabase, TrustCustomCAs
from openai import AzureOpenAI

load_dotenv()

CHAT_MODEL = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.6-sol")
EMBED_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
EMBED_DIMS = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX", "graphrag-chunks")
NEO4J_DB = os.getenv("NEO4J_DATABASE", "neo4j")


def openai_client() -> AzureOpenAI:
    key = os.getenv("AZURE_OPENAI_API_KEY")
    kwargs = {
        "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    }
    if key:
        kwargs["api_key"] = key
    else:
        kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        )
    return AzureOpenAI(**kwargs)


def _search_credential():
    key = os.getenv("AZURE_SEARCH_API_KEY")
    return AzureKeyCredential(key) if key else DefaultAzureCredential()


def search_index_client() -> SearchIndexClient:
    return SearchIndexClient(os.environ["AZURE_SEARCH_ENDPOINT"], _search_credential())


def search_client() -> SearchClient:
    return SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], INDEX_NAME, _search_credential())


def neo4j_driver():
    uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    auth = (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    if uri.startswith(("neo4j+s://", "bolt+s://")):
        # Use certifi's CA bundle; the Windows store may lack the CA that signs Aura certificates
        return GraphDatabase.driver(
            uri.replace("+s://", "://", 1), auth=auth,
            encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where()),
        )
    return GraphDatabase.driver(uri, auth=auth)


def embed(client: AzureOpenAI, texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i : i + 64], dimensions=EMBED_DIMS)
        out.extend(d.embedding for d in resp.data)
    return out
