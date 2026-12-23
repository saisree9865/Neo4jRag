"""Neo4j connection for v1, pointing at its own (second) instance so v1 and v2 stay separate.

Reads NEO4J_PASSWORDV1 and NEO4J_DATABASEV1 from .env. NEO4J_URIV1 and NEO4J_USERV1 are optional: on Aura Free the
user and database are both the instance ID and the URI is neo4j+s://<id>.databases.neo4j.io, so they default to that.
"""
import logging
import os

import certifi
from dotenv import load_dotenv
from neo4j import GraphDatabase, TrustCustomCAs

load_dotenv()

# Aura flags the v1 search procedures as deprecated (they still work); keep the console readable
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

NEO4J_DB = os.environ["NEO4J_DATABASEV1"]
_URI = os.getenv("NEO4J_URIV1") or f"neo4j+s://{NEO4J_DB}.databases.neo4j.io"
_USER = os.getenv("NEO4J_USERV1") or NEO4J_DB


def neo4j_driver():
    if _URI.rstrip("/") == os.getenv("NEO4J_URI", "").rstrip("/"):
        raise RuntimeError("v1 is configured with the same Neo4j instance as v2. Check NEO4J_URIV1 / NEO4J_DATABASEV1 in .env.")
    auth = (_USER, os.environ["NEO4J_PASSWORDV1"])
    if _URI.startswith(("neo4j+s://", "bolt+s://")):
        return GraphDatabase.driver(
            _URI.replace("+s://", "://", 1), auth=auth,
            encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where()),
        )
    return GraphDatabase.driver(_URI, auth=auth)
