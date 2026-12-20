from collections import Counter
import unittest

import prompt14b2_reference as reference


class ReferenceComparisonTests(unittest.TestCase):
    def test_substitution_requires_unit_coefficients_and_shared_side(self):
        replacements = {"C00716": "C00065"}
        self.assertTrue(reference.reviewed_substitution(
            ({"C00716": "1", "C00065": "-1"}, {}), replacements))
        self.assertFalse(reference.reviewed_substitution(
            ({"C00716": "2", "C00065": "-2"}, {}), replacements))
        self.assertFalse(reference.reviewed_substitution(
            ({"C00716": "1"}, {"C00065": "-1"}), replacements))

    def test_reversed_equation_and_ec_candidates_are_distinct(self):
        model = {"chemical_sides": (Counter(a=1), Counter(b=2)), "associated_ec": "1.2.3.4"}
        species = {"a": {"comparison_id": "C00001"}, "b": {"comparison_id": "C00002"}}
        records = {"R00001": {}, "R00002": {"ENZYME": "1.2.3.4"}}
        parsed = {"R00001": ((Counter(C00002=2), Counter(C00001=1)), "<=>"),
                  "R00002": ((Counter(C00001=1), Counter(C00002=1)), "<=>")}
        exact, _, _, _, _, evidence, _ = reference.compare_catalog(model, species, records, parsed)
        self.assertEqual(exact, ["R00001"])
        self.assertEqual(evidence["R00001"]["comparisons"]["reversed"]["model_minus_kegg"], ({}, {}))
        self.assertTrue(evidence["R00002"]["ec_agrees"])
        self.assertEqual(evidence["R00002"]["comparisons"]["as_written"]["model_minus_kegg"],
                         ({}, {"C00002": "1"}))

    def test_published_different_accessions_remain_distinct(self):
        urls = {"serine": ["http://identifiers.org/kegg/C00716"],
                "atp": ["http://identifiers.org/kegg/D08646"]}
        result = reference.resolve_species(urls, urls)
        self.assertEqual(result["serine"]["comparison_id"], "C00716")
        self.assertEqual(result["atp"]["comparison_id"], "C00002")
        self.assertEqual(result["atp"]["kegg_accessions"], ["D08646"])


if __name__ == "__main__":
    unittest.main()
