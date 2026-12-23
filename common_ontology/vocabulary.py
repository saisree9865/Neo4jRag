"""Load the common ontology (schema.org subset, RDF/OWL in Turtle) and derive what extraction needs from it:
the prompt text, the strict JSON schema for Structured Outputs, and the class hierarchy.

The .ttl files in ontology/ are the single source of truth; nothing about the vocabulary is hard-coded here.
"""
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, Namespace, URIRef

SCHEMA = Namespace("https://schema.org/")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
XSD_DECIMAL = URIRef("http://www.w3.org/2001/XMLSchema#decimal")

ONTOLOGY_DIR = Path(__file__).parent / "ontology"
ONTOLOGY_FILE = ONTOLOGY_DIR / "schemaorg_subset.ttl"
SHAPES_FILE = ONTOLOGY_DIR / "shapes.ttl"

# Umbrella classes kept for the hierarchy but not offered to the extractor: they would let it skip choosing a real type
ABSTRACT = {"Thing", "Intangible", "StructuredValue", "MedicalEntity", "MedicalIntangible", "Action", "TradeAction"}


def local(iri) -> str:
    return str(iri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]


@dataclass
class OntClass:
    name: str
    parents: list[str]
    comment: str = ""
    note: str = ""


@dataclass
class OntProperty:
    name: str
    kind: str  # "relation" (entity -> entity), "value" (text/number) or "enum" (one of a fixed list)
    domains: list[str]
    ranges: list[str]
    comment: str = ""
    note: str = ""
    members: list[str] = field(default_factory=list)  # allowed values when kind == "enum"

    @property
    def numeric(self) -> bool:
        return self.ranges == ["decimal"]


class Ontology:
    def __init__(self, path: Path = ONTOLOGY_FILE):
        self.graph = Graph().parse(path)
        g = self.graph
        text = lambda s, p: str(g.value(s, p) or "")

        all_classes = {local(c): OntClass(local(c), sorted(local(p) for p in g.objects(c, RDFS.subClassOf)),
                                          text(c, RDFS.comment), text(c, SKOS.scopeNote))
                       for c in g.subjects(RDF.type, OWL.Class)}
        self.enum_types = {n for n in all_classes if "Enumeration" in self._ancestors(n, all_classes)}
        self.classes = {n: c for n, c in all_classes.items() if n not in self.enum_types and n != "Enumeration"}

        self.properties: dict[str, OntProperty] = {}
        for kind_iri in (OWL.ObjectProperty, OWL.DatatypeProperty):
            for p in g.subjects(RDF.type, kind_iri):
                ranges = sorted(local(r) for r in g.objects(p, SCHEMA.rangeIncludes))
                members = []
                if len(ranges) == 1 and ranges[0] in self.enum_types:
                    kind, members = "enum", sorted(local(m) for m in g.subjects(RDF.type, SCHEMA[ranges[0]]))
                else:
                    kind = "relation" if kind_iri == OWL.ObjectProperty else "value"
                self.properties[local(p)] = OntProperty(
                    local(p), kind, sorted(local(d) for d in g.objects(p, SCHEMA.domainIncludes)), ranges,
                    text(p, RDFS.comment), text(p, SKOS.scopeNote), members)

    @staticmethod
    def _ancestors(name: str, classes: dict) -> list[str]:
        out, todo = [], list(classes[name].parents) if name in classes else []
        while todo:
            p = todo.pop(0)
            if p not in out:
                out.append(p)
                todo += classes[p].parents if p in classes else []
        return out

    def ancestors(self, name: str) -> list[str]:
        """Superclasses of a class, nearest first (used for multi-label nodes and hierarchy queries)."""
        return self._ancestors(name, self.classes)

    @property
    def extractable(self) -> list[str]:
        return sorted(n for n in self.classes if n not in ABSTRACT)

    def props(self, *kinds: str) -> list[OntProperty]:
        return sorted((p for p in self.properties.values() if p.kind in kinds), key=lambda p: p.name)

    def prompt(self) -> str:
        """The ontology as compact text for the extraction prompt."""
        def describe(comment, note):
            return " ".join(s for s in (comment, note) if s)

        lines = ["## Entity types (type [parent]: meaning)"]
        for n in self.extractable:
            c = self.classes[n]
            lines.append(f"- {n} [{', '.join(c.parents)}]: {describe(c.comment, c.note)}")
        lines.append("\n## Relationships (source type -> relationship -> target type)")
        for p in self.props("relation"):
            lines.append(f"- {' | '.join(p.domains)} -> {p.name} -> {' | '.join(p.ranges)}: {describe(p.comment, p.note)}")
        lines.append("\n## Values (put these in an entity's \"properties\")")
        for p in self.props("value", "enum"):
            fmt = ("one of: " + ", ".join(p.members)) if p.kind == "enum" else ("number" if p.numeric else "text")
            lines.append(f"- {p.name} (on {' | '.join(p.domains)}; {fmt}): {describe(p.comment, p.note)}")
        return "\n".join(lines)

    def json_schema(self) -> dict:
        """Strict JSON schema: types, relationships and value names are enums taken from the ontology."""
        values = [p.name for p in self.props("value", "enum")]
        relations = [p.name for p in self.props("relation")]
        obj = lambda props: {"type": "object", "additionalProperties": False,
                             "required": list(props), "properties": props}
        entity = obj({
            "ref": {"type": "string", "description": "Short local id used by relations, e.g. e1"},
            "type": {"type": "string", "enum": self.extractable},
            "name": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "properties": {"type": "array", "items": obj({
                "property": {"type": "string", "enum": values},
                "value": {"type": "string"},
            })},
        })
        relation = obj({
            "source": {"type": "string", "description": "ref of the source entity"},
            "relationship": {"type": "string", "enum": relations},
            "target": {"type": "string", "description": "ref of the target entity"},
            "evidence": {"type": "string", "description": "Verbatim quote (<= 25 words) from the chunk"},
        })
        return obj({"entities": {"type": "array", "items": entity},
                    "relations": {"type": "array", "items": relation}})


@cache
def load() -> Ontology:
    return Ontology()


@cache
def shapes() -> Graph:
    return Graph().parse(SHAPES_FILE)


if __name__ == "__main__":
    print(load().prompt())
