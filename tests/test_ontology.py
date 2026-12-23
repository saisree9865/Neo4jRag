import unittest

from ontology_rag import ontology as onto


def ent(type_, id_, name=None, **props):
    return {"type": type_, "id": id_, "name": name or id_, "properties": props}


def rel(s, r, t):
    return {"source": {"type": s[0], "id": s[1]}, "relation": r, "target": {"type": t[0], "id": t[1]}}


class ValidateTests(unittest.TestCase):
    def test_ids_are_canonical_so_files_merge(self):
        a, _, _ = onto.validate({"entities": [ent("Doctor", "Dr. Anita Rao"), ent("Department", "Cardiology department")]})
        b, _, _ = onto.validate({"entities": [ent("Doctor", "Anita Rao"), ent("Department", "Cardiology")]})
        self.assertEqual(set(a), set(b))
        self.assertIn(("Doctor", "anita rao"), a)
        ids = onto.validate({"entities": [ent("Claim", " c1004 "), ent("Procedure", "pr-203")]})[0]
        self.assertIn(("Claim", "C1004"), ids)
        self.assertIn(("Procedure", "PR-203"), ids)

    def test_properties_are_coerced_and_unknown_ones_dropped(self):
        raw = {"entities": [ent("Claim", "C1004", billed="$1,800.00", status="denied", serviceDate="2026-09-10",
                                colour="red", insurerPaid="n/a")]}
        entities, _, stats = onto.validate(raw)
        props = entities[("Claim", "C1004")]["props"]
        self.assertEqual(props, {"billed": 1800.0, "status": "Denied", "serviceDate": "2026-09-10"})
        self.assertEqual(stats["dropped property: Claim.colour"], 1)
        self.assertEqual(stats["dropped property: Claim.insurerPaid"], 1)

    def test_unknown_entity_types_are_dropped(self):
        entities, _, stats = onto.validate({"entities": [ent("Medication", "aspirin"), ent("Doctor", "Dr. Rao")]})
        self.assertEqual(list(entities), [("Doctor", "rao")])
        self.assertEqual(stats["dropped entity type: Medication"], 1)

    def test_relation_direction_and_wrong_names_are_fixed(self):
        base = [ent("Claim", "C1004"), ent("Doctor", "Dr. Anita Rao"), ent("Patient", "P004", "Linda Carver")]
        doc, claim, patient = ("Doctor", "Dr. Anita Rao"), ("Claim", "C1004"), ("Patient", "P004")
        _, rels, stats = onto.validate({"entities": base, "relations": [
            rel(doc, "BILLED_BY", claim),          # reversed
            rel(claim, "PERFORMED_BY", doc),       # wrong name, only BILLED_BY joins Claim and Doctor
            rel(patient, "HAS_CLAIM", claim),      # already valid
        ]})
        self.assertEqual(sorted(rels), sorted([
            ("Claim", "C1004", "BILLED_BY", "Doctor", "anita rao"),
            ("Patient", "P004", "HAS_CLAIM", "Claim", "C1004"),
        ]))
        self.assertEqual(stats["relations flipped"], 1)
        self.assertEqual(stats["relations repaired"], 1)

    def test_relations_outside_the_ontology_or_with_missing_ends_are_dropped(self):
        base = [ent("Doctor", "Dr. Rao"), ent("Department", "Cardiology"), ent("Hospital", "Lakeside")]
        _, rels, stats = onto.validate({"entities": base, "relations": [
            rel(("Doctor", "Dr. Rao"), "WORKS_IN", ("Hospital", "Lakeside")),     # no such relation, 2 types unrelated
            rel(("Doctor", "Dr. Rao"), "WORKS_IN", ("Department", "Oncology")),   # Oncology was not extracted
            rel(("Doctor", "Dr. Rao"), "WORKS_IN", ("Department", "cardiology department")),
        ]})
        self.assertEqual(rels, [("Doctor", "rao", "WORKS_IN", "Department", "cardiology")])
        self.assertEqual(stats["dropped relation: an end is not in the entities list"], 1)
        self.assertEqual(sum(v for k, v in stats.items() if k.startswith("dropped relation: Doctor")), 1)

    def test_controlled_vocabulary_merges_wordings_and_drops_unknown_values(self):
        raw = {"entities": [
            ent("DenialReason", "missing prior authorization"),
            ent("DenialReason", "Prior authorization missing"),
            ent("DenialReason", "Out-of-network provider"),
            ent("DenialReason", "Patient moved away"),
        ]}
        entities, _, stats = onto.validate(raw)
        self.assertEqual(sorted(e["name"] for e in entities.values()),
                         ["Out-of-network provider", "Prior authorization missing"])
        self.assertEqual(stats["dropped DenialReason outside the allowed list: Patient moved away"], 1)

    def test_prompt_lists_the_whole_ontology(self):
        prompt = onto.extraction_prompt()
        for name in onto.ENTITY_TYPES:
            self.assertIn(name, prompt)
        for s, r, t in onto.RELATIONS:
            self.assertIn(f"{s} -[{r}]-> {t}", prompt)


if __name__ == "__main__":
    unittest.main()
