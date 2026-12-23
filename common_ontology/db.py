"""Neo4j connection for the common-ontology graph. It has its own Aura instance, separate from graphrag and v1.

Reads NEO4J_URI_COMMON, NEO4J_USER_COMMON, NEO4J_PASSWORD_COMMON and NEO4J_DATABASE_COMMON from .env.
"""
import os
import re

import certifi
from dotenv import load_dotenv
from neo4j import GraphDatabase, TrustCustomCAs

load_dotenv()

NEO4J_DB = os.getenv("NEO4J_DATABASE_COMMON") or None
_URI = os.environ["NEO4J_URI_COMMON"].strip()


def _host(uri: str) -> str:
    return re.sub(r"^.*://", "", uri).split("/")[0].split(":")[0].lower()


def other_hosts() -> set[str]:
    """Hosts of the graphrag and v1 instances, which this package must never write to."""
    v1 = os.getenv("NEO4J_URIV1") or (f"neo4j+s://{os.getenv('NEO4J_DATABASEV1')}.databases.neo4j.io"
                                      if os.getenv("NEO4J_DATABASEV1") else "")
    return {_host(u) for u in (os.getenv("NEO4J_URI", ""), v1) if u}


def neo4j_driver():
    if _host(_URI) in other_hosts():
        raise RuntimeError("NEO4J_URI_COMMON points at the graphrag or v1 instance. It must be its own instance.")
    auth = (os.environ["NEO4J_USER_COMMON"].strip(), os.environ["NEO4J_PASSWORD_COMMON"].strip())
    if _URI.startswith(("neo4j+s://", "bolt+s://")):
        return GraphDatabase.driver(_URI.replace("+s://", "://", 1), auth=auth,
                                    encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where()))
    return GraphDatabase.driver(_URI, auth=auth)
