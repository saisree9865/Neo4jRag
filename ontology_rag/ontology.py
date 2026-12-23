"""Domain ontology for hospital billing and claims (the Lakeside General Hospital sample data).

One definition drives three things:
  - the extraction prompt: the model may only use these entity types, properties and relations,
  - validation of what the model returns: unknown types and invalid relations are dropped or repaired,
  - the Neo4j labels, relationship types and constraints.

To use another domain, replace ENTITY_TYPES and RELATIONS; nothing else is domain specific.
"""
import json
import re
from collections import Counter, defaultdict

# key "code": identified by the business identifier written in the text (claim number, patient id, procedure
# code, ICD code). key "name": the normalised name is the identifier, so "Dr. Anita Rao" and "Anita Rao" merge.
ENTITY_TYPES = {
    "Hospital": {"desc": "A hospital.", "id_hint": "its name", "key": "name", "props": {}},
    "Department": {
        "desc": "A hospital department, named without the word 'department' (Cardiology, Primary Care).",
        "id_hint": "its name", "key": "name", "props": {},
    },
    "Doctor": {
        "desc": "A doctor, named as written in the text including 'Dr.'.",
        "id_hint": "the doctor's name", "key": "name", "props": {},
    },
    "Patient": {
        "desc": "A patient.", "id_hint": "the patient id such as P001 (the patient's name goes in 'name')",
        "key": "code", "props": {"age": "int"},
    },
    "Payer": {
        "desc": "An insurance payer or plan, for example BlueHarbor Health or Self-pay.",
        "id_hint": "its name", "key": "name",
        "props": {"planType": "str", "allowedPercent": "num", "patientSharePercent": "num"},
    },
    "Procedure": {
        "desc": "A billable procedure or service.",
        "id_hint": "the procedure code such as PR-203 (the procedure name goes in 'name')",
        "key": "code", "props": {"listPrice": "num"},
    },
    "Diagnosis": {
        "desc": "A diagnosis.", "id_hint": "the ICD-10 code such as I25.10 (the diagnosis name goes in 'name')",
        "key": "code", "props": {},
    },
    "Claim": {
        "desc": "One billing claim.", "id_hint": "the claim number such as C1004", "key": "code",
        "props": {
            "serviceDate": "date", "billed": "num", "allowed": "num", "insurerPaid": "num",
            "patientResponsibility": "num", "status": "enum:Paid|Denied|Pending",
        },
    },
    "DenialReason": {
        "desc": "Why a payer denied a claim.",
        "id_hint": "exactly one of the allowed reasons", "key": "name", "props": {},
        "vocabulary": ["Prior authorization missing", "Service not medically necessary", "Out-of-network provider"],
    },
}

# (source type, relationship, target type): the only relations the graph may contain
RELATIONS = [
    ("Department", "PART_OF", "Hospital"),
    ("Doctor", "WORKS_IN", "Department"),
    ("Procedure", "PERFORMED_IN", "Department"),
    ("Patient", "COVERED_BY", "Payer"),
    ("Patient", "HAS_CLAIM", "Claim"),
    ("Claim", "BILLED_BY", "Doctor"),
    ("Claim", "FOR_PROCEDURE", "Procedure"),
    ("Claim", "DIAGNOSED_WITH", "Diagnosis"),
    ("Claim", "SUBMITTED_TO", "Payer"),
    ("Claim", "DENIED_FOR", "DenialReason"),
]

ALLOWED = set(RELATIONS)
PAIR_RELS = defaultdict(list)  # (source type, target type) -> relationship names
for _s, _r, _t in RELATIONS:
    PAIR_RELS[(_s, _t)].append(_r)

TITLES = re.compile(r"^(dr|doctor|prof)\.?\s+", re.I)

OUTPUT_FORMAT = json.dumps({
    "entities": [{"type": "Claim", "id": "C1004", "name": "Claim C1004",
                  "properties": {"status": "Denied", "billed": 1800.0}}],
    "relations": [{"source": {"type": "Patient", "id": "P004"}, "relation": "HAS_CLAIM",
                   "target": {"type": "Claim", "id": "C1004"}}],
})


def extraction_prompt() -> str:
    types = []
    for name, spec in ENTITY_TYPES.items():
        props = ", ".join(f"{p} ({kind})" for p, kind in spec["props"].items()) or "none"
        allowed = f" Allowed values: {'; '.join(spec['vocabulary'])}." if spec.get("vocabulary") else ""
        types.append(f"- {name}: {spec['desc']} id = {spec['id_hint']}. Properties: {props}.{allowed}")
    relations = [f"- {s} -[{r}]-> {t}" for s, r, t in RELATIONS]
    return (
        "Extract a knowledge graph from the text using ONLY this ontology.\n\n"
        "Entity types:\n" + "\n".join(types) + "\n\nRelations (direction matters):\n" + "\n".join(relations) + "\n\n"
        "Rules:\n"
        "1. Use only the listed entity types, properties and relations. Never invent new ones.\n"
        "2. Include only what the text states. Do not guess.\n"
        "3. Every entity needs an 'id' (as described above) and a readable 'name'.\n"
        "4. Property values: numbers without $ or thousands separators (1800.00), dates as YYYY-MM-DD, "
        "claim status exactly Paid, Denied or Pending (Pending = not decided yet).\n"
        "5. A relation names both ends by type and id, and both ends must also be in your entities list.\n"
        "6. List every relation the text states. A claim text usually states: the patient HAS_CLAIM the claim, "
        "the claim is BILLED_BY a doctor, FOR_PROCEDURE, DIAGNOSED_WITH, SUBMITTED_TO a payer, DENIED_FOR a "
        "reason (denied claims only), and the doctor WORKS_IN a department.\n"
        "7. State Procedure PERFORMED_IN Department only when the text says which department the procedure "
        "belongs to (a procedure list). Never infer it from a claim.\n\n"
        "Return only JSON in this shape (one example entity and relation shown):\n" + OUTPUT_FORMAT
    )


def normalise_name(text, etype: str = "") -> str:
    s = re.sub(r"\s*\(.*?\)", " ", str(text)).strip().lower()
    s = TITLES.sub("", s)
    if etype == "Department":
        s = re.sub(r"\s+department$", "", s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def canonical_id(etype: str, ident=None, name=None) -> str:
    if ENTITY_TYPES[etype]["key"] == "code" and ident:
        return re.sub(r"\s+", "", str(ident)).upper()
    return normalise_name(name or ident or "", etype)


def coerce(kind: str, value):
    """Convert a model-provided property value to its declared type, or None if it does not fit."""
    if value is None or str(value).strip() == "":
        return None
    try:
        if kind in ("int", "num"):
            number = float(re.sub(r"[^\d.\-]", "", str(value)))
            return int(number) if kind == "int" else number
        if kind == "date":
            m = re.search(r"\d{4}-\d{2}-\d{2}", str(value))
            return m.group(0) if m else None
        if kind == "str":
            return str(value).strip()
        if kind.startswith("enum:"):
            return next((o for o in kind[5:].split("|") if o.lower() == str(value).strip().lower()), None)
    except ValueError:
        return None
    return None


def _words(text) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", str(text).lower()))


def vocabulary_term(label: str, *texts):
    """The controlled-vocabulary term a text refers to (same words in any order), or None."""
    for text in texts:
        for term in ENTITY_TYPES[label].get("vocabulary", []):
            if text and _words(text) == _words(term):
                return term
    return None


def _rel_name(text) -> str:
    return re.sub(r"\W+", "_", str(text).strip()).strip("_").upper()


def validate(raw: dict):
    """Check a model extraction against the ontology.

    Returns (entities, relations, stats):
      entities   {(label, id): {"label", "id", "name", "props"}}
      relations  [(source label, source id, relationship, target label, target id)]
      stats      Counter of what was kept, repaired or dropped
    """
    stats = Counter()
    entities, aliases = {}, {}
    for e in raw.get("entities") or []:
        label = e.get("type")
        if label not in ENTITY_TYPES:
            stats[f"dropped entity type: {label}"] += 1
            continue
        spec = ENTITY_TYPES[label]
        if spec.get("vocabulary"):  # controlled list: map to the canonical term or drop
            term = vocabulary_term(label, e.get("name"), e.get("id"))
            if term is None:
                stats[f"dropped {label} outside the allowed list: {e.get('name') or e.get('id')}"] += 1
                continue
            e = {**e, "id": term, "name": term}
        cid = canonical_id(label, e.get("id"), e.get("name"))
        if not cid:
            stats["dropped entity: no id"] += 1
            continue
        lowered = {p.lower(): p for p in spec["props"]}
        props = {}
        for key, value in (e.get("properties") or {}).items():
            prop = lowered.get(str(key).lower())
            coerced = coerce(spec["props"][prop], value) if prop else None
            if coerced is None:
                stats[f"dropped property: {label}.{key}"] += 1
            else:
                props[prop] = coerced
        name = str(e.get("name") or e.get("id") or cid).strip()
        current = entities.setdefault((label, cid), {"label": label, "id": cid, "name": name, "props": {}})
        if current["name"] == cid and name != cid:
            current["name"] = name
        current["props"].update(props)
        for alias in (cid, e.get("id"), e.get("name")):
            if alias:
                aliases[(label, str(alias).strip().lower())] = (label, cid)
                aliases[(label, normalise_name(alias, label))] = (label, cid)
    stats["entities kept"] = len(entities)

    def resolve(ref):
        label, ident = (ref or {}).get("type"), (ref or {}).get("id")
        if label not in ENTITY_TYPES or ident is None:
            return None
        return (aliases.get((label, str(ident).strip().lower()))
                or aliases.get((label, normalise_name(ident, label)))
                or aliases.get((label, canonical_id(label, ident, ident))))

    relations = []
    for r in raw.get("relations") or []:
        src, tgt = resolve(r.get("source")), resolve(r.get("target"))
        rel = _rel_name(r.get("relation", ""))
        if not src or not tgt:
            stats["dropped relation: an end is not in the entities list"] += 1
            continue
        (sl, sid), (tl, tid) = src, tgt
        if (sl, rel, tl) in ALLOWED:
            pass
        elif (tl, rel, sl) in ALLOWED:
            (sl, sid), (tl, tid) = (tl, tid), (sl, sid)
            stats["relations flipped"] += 1
        elif len(PAIR_RELS.get((sl, tl), [])) == 1:  # one possible relation between these types: use it
            rel = PAIR_RELS[(sl, tl)][0]
            stats["relations repaired"] += 1
        elif len(PAIR_RELS.get((tl, sl), [])) == 1:
            (sl, sid), (tl, tid) = (tl, tid), (sl, sid)
            rel = PAIR_RELS[(sl, tl)][0]
            stats["relations repaired"] += 1
        else:
            stats[f"dropped relation: {sl} {rel} {tl}"] += 1
            continue
        item = (sl, sid, rel, tl, tid)
        if item not in relations:
            relations.append(item)
    stats["relations kept"] = len(relations)
    return entities, relations, stats
