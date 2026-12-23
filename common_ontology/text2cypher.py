"""Text2Cypher over the common-ontology graph: for questions that need counting, totals, averages, rankings or a
full list, the model writes ONE read-only Cypher query from the schema.org schema, and the rows go into the answer
context as computed facts (so the answering model does not do arithmetic over text).

Safety: the query is rejected if it contains any write or procedure keyword, it runs in a READ_ACCESS session with
a timeout, and at most MAX_ROWS rows are kept. A failing query gets one retry with the database error.
"""
import json
import re

from neo4j import READ_ACCESS, Query

from graphrag.clients import CHAT_MODEL

from .db import NEO4J_DB, neo4j_driver
from .ingest import rel_type
from .vocabulary import Ontology, load

MAX_ROWS = 50
TIMEOUT_S = 10
FORBIDDEN = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD|CALL|FOREACH|USE|ALTER|GRANT|DENY)\b", re.I)

# Usage examples on the same schema. They are deliberately not the evaluation questions.
EXAMPLES = """# Examples
Q: How many invoices list each medical procedure?
MATCH (i:Invoice)-[:CATEGORY]->(m:MedicalProcedure) RETURN m.name AS procedure, count(DISTINCT i) AS invoices ORDER BY invoices DESC
Q: What is the average billed amount per provider organization?
MATCH (i:Invoice)-[:PROVIDER]->(o:Organization), (i)-[:TOTAL_PAYMENT_DUE]->(m:MonetaryAmount)
RETURN o.name AS organization, round(avg(m.value), 2) AS average_billed ORDER BY average_billed DESC
Q: How much does each person still owe?
MATCH (p:PayAction {actionStatus: 'PotentialActionStatus'})-[:AGENT]->(x:Person)
RETURN x.name AS person, round(sum(p.price), 2) AS owed ORDER BY owed DESC
Q: Which doctor works in which department?
MATCH (d:Person)-[:WORKS_FOR]->(o:Organization) WHERE NOT d:Patient RETURN d.name AS doctor, o.name AS department"""

RULES = """# Rules
- Decide first: does the question need counting, a total, an average, a ranking, a percentage or a complete list
  of items? Only then set needs_query to true and write ONE Cypher query; otherwise needs_query is false and cypher "".
- Read-only: MATCH, OPTIONAL MATCH, WHERE, WITH, RETURN, ORDER BY, LIMIT, UNWIND and functions only.
- Use only the labels, relationship types (with their direction) and properties listed in the schema.
- Match names case-insensitively, e.g. WHERE toLower(n.name) CONTAINS toLower('cardiology').
- Return named columns; round money to 2 decimals; give percentages as numbers; add LIMIT 50 to lists.
- Use count(DISTINCT x) when a pattern can repeat a node."""


def schema_text(ont: Ontology) -> str:
    """The graph schema for the model, generated from the ontology (labels, properties, relationship types)."""
    value_props = ont.props("value", "enum")
    lines = ["# Graph schema (schema.org)",
             "Every entity node has the label Thing plus its type AND all parent types as labels, so (p:Person) also",
             "matches patients and (o:Organization) also matches MedicalOrganization and Hospital.",
             "Every entity has: name, aliases (list), class (its most specific type).",
             "", "## Node labels and their properties"]
    for name in ont.extractable:
        own = [p for p in value_props if set(p.domains) & {name, *ont.ancestors(name)} and p.name != "identifier"]
        fmt = lambda p: f"{p.name} (one of {', '.join(p.members)})" if p.kind == "enum" else \
            f"{p.name} ({'number' if p.numeric else 'text'})"
        parents = " < ".join(ont.ancestors(name))
        lines.append(f"- {name} [{parents}]: identifier" + "".join(f", {fmt(p)}" for p in own)
                     + (f". {ont.classes[name].note}" if ont.classes[name].note else ""))
    lines += ["", "## Relationships (start)-[TYPE]->(end): meaning"]
    for p in ont.props("relation"):
        if p.kind == "relation":
            lines.append(f"- ({'|'.join(p.domains)})-[:{rel_type(p.name)}]->({'|'.join(p.ranges)}): "
                         f"{p.note or p.comment}")
    return "\n".join(lines)


def _schema() -> dict:
    obj = lambda props: {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    return obj({"needs_query": {"type": "boolean"}, "cypher": {"type": "string"}, "reason": {"type": "string"}})


def _ask(oai, messages: list[dict]) -> tuple[dict, dict]:
    resp = oai.chat.completions.create(
        model=CHAT_MODEL, messages=messages,
        response_format={"type": "json_schema", "json_schema": {"name": "text2cypher", "strict": True,
                                                                "schema": _schema()}})
    u = resp.usage
    return json.loads(resp.choices[0].message.content), {"input": u.prompt_tokens, "output": u.completion_tokens}


def _execute(cypher: str) -> list[dict]:
    if FORBIDDEN.search(cypher):
        raise ValueError("query rejected: it contains a write or procedure keyword")
    with neo4j_driver() as driver, driver.session(database=NEO4J_DB, default_access_mode=READ_ACCESS) as s:
        result = s.run(Query(cypher, timeout=TIMEOUT_S))
        return [r.data() for r in result][:MAX_ROWS]


def run(oai, question: str, ont: Ontology | None = None) -> dict:
    """Returns {"needs_query", "cypher", "rows", "error", "reason", "usage"}; rows is None when no query ran."""
    ont = ont or load()
    messages = [{"role": "system", "content": "You translate questions into Cypher for a Neo4j knowledge graph.\n\n"
                                              f"{schema_text(ont)}\n\n{RULES}\n\n{EXAMPLES}"},
                {"role": "user", "content": question}]
    out, usage = _ask(oai, messages)
    result = {"needs_query": out["needs_query"], "cypher": out["cypher"].strip(), "rows": None, "error": None,
              "reason": out["reason"], "usage": usage}
    if not out["needs_query"] or not result["cypher"]:
        return result
    for attempt in range(2):
        try:
            result["rows"], result["error"] = _execute(result["cypher"]), None
            return result
        except Exception as e:  # syntax error, unknown property, rejected keyword, timeout
            result["error"] = f"{type(e).__name__}: {e}"
            if attempt == 0:
                messages += [{"role": "assistant", "content": json.dumps(out)},
                             {"role": "user", "content": f"The query failed: {result['error']}\nFix it."}]
                out, extra = _ask(oai, messages)
                result["usage"] = {k: result["usage"][k] + extra[k] for k in extra}
                result["cypher"] = out["cypher"].strip()
                if not out["needs_query"] or not result["cypher"]:
                    return result
    return result


if __name__ == "__main__":
    print(schema_text(load()))
