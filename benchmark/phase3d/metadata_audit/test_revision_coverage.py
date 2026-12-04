import csv
import json
import unittest

from revision_coverage import HERE, eligible_ec


class RevisionCoverageTests(unittest.TestCase):
    def test_local_uncertain_claim_is_separate_from_target_derivation(self):
        claims = [["1.2.3.4", "reaction_cvterm", "", "uncertain"],
                  ["2.3.4.5", "reaction_cvterm", "", "target_derived"],
                  ["3.4.5.6", "reference_lookup", "", "uncertain"],
                  ["4.5.6.-", "reaction_cvterm", "", "uncertain"]]
        self.assertEqual(eligible_ec(claims), {"1.2.3.4"})

    def test_revised_configs_and_coverage_preserve_execution_gate(self):
        config = json.loads((HERE / "proposed_config.json").read_text(encoding="utf-8"))
        self.assertFalse(config["execution_authorized"])
        self.assertFalse(config["database_acquisition_authorized"])
        self.assertFalse(config["enzyme_extension"]["enabled"])
        conservative = config["regimes"]["conservative"]["configurations"]
        self.assertTrue(all("C" not in v for c in conservative.values() for v in c.values()))
        with (HERE / "revised_metadata_coverage.csv").open(encoding="utf-8", newline="") as stream:
            coverage = {(r["split"], r["field"]): (int(r["count"]), int(r["denominator"]))
                        for r in csv.DictReader(stream) if r["regime"] in config["regimes"]}
        self.assertEqual(coverage["train", "Shared C / either"], (2667, 3497))
        self.assertEqual(coverage["validation", "Shared C / either"], (934, 969))
        self.assertEqual(coverage["validation", "Shared AB / either"], (168, 969))
        self.assertEqual(coverage["validation", "Hybrid BC/A / bm25"], (940, 969))
        self.assertEqual(coverage["validation", "Hybrid BC/A / biencoder"], (167, 969))


if __name__ == "__main__":
    unittest.main()
