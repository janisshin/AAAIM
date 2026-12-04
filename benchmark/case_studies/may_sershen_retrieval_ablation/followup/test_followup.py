import unittest

from run_followup import HERE, PARENT, PAIRS, audit_metadata, digest, load_json, load_jsonl, read_csv, verify


class FollowupTests(unittest.TestCase):
    def test_original_artifacts_preserved(self):
        _, count = verify()
        self.assertEqual(count, 33)

    def test_enzyme_names_document_source_and_exclusions(self):
        rows = audit_metadata()
        self.assertEqual(len(rows), 22)
        self.assertFalse(any(r["D_adds_text"] for r in rows))
        self.assertEqual(sum(r["E_adds_text"] for r in rows), 18)
        for row in rows:
            if row["resolution_status"] in {"deleted", "no_local_ec"}:
                self.assertFalse(row["derived_enzyme_name"])
            if row["derived_enzyme_name"]:
                self.assertIn("https://enzyme.expasy.org/EC/", row["name_sources"])

    def test_query_aliases_and_prefixes(self):
        rows = {(r["reaction_id"], r["condition"]): r for r in load_jsonl(HERE / "queries.jsonl")}
        for (rid, condition), row in rows.items():
            self.assertTrue(row["query"].startswith(rows[rid, row["base"]]["query"]))
            self.assertNotRegex(row["query"], r"\bR\d{5}\b")
            if condition in {"D", "ACD", "DE", "ACDE"}:
                equivalent = {"D": "Baseline", "ACD": "AC", "DE": "E", "ACDE": "ACE"}[condition]
                self.assertEqual(row["query_sha256"], rows[rid, equivalent]["query_sha256"])

    def test_reuse_archived_components_and_fusion(self):
        old = {(r["reaction_id"], r["condition"], r["method"]): r["ranked_ids"]
               for r in load_jsonl(PARENT / "rankings.jsonl")}
        rows = load_jsonl(HERE / "rankings.jsonl")
        self.assertEqual(len(rows), 22 * (9 * 3 + len(PAIRS)))
        for r in rows:
            candidate_ids = r["ranked_ids"]
            self.assertEqual(len(candidate_ids), 100)
            self.assertEqual(len(set(candidate_ids)), 100)
            if r["configuration"] in {"Baseline", "A", "AC", "D", "ACD"}:
                c = {"D": "Baseline", "ACD": "AC"}.get(r["configuration"], r["configuration"])
                self.assertEqual(candidate_ids, old[r["reaction_id"], c, r["method"]])
        self.assertEqual(digest(HERE / "rankings.jsonl"), load_json(HERE / "provenance.json")[
            "rankings_frozen_before_evaluation_sha256"])

    def test_metrics_and_no_match_partition(self):
        rows = read_csv(HERE / "reaction_level_results.csv")
        self.assertEqual(len({r["reaction_id"] for r in rows if not r["expected_kegg_id"]}), 7)
        metrics = {(r["configuration"], r["method"]): r for r in read_csv(HERE / "metrics.csv")}
        self.assertAlmostEqual(float(metrics["Baseline", "rrf"]["recall_at_10"]), 6 / 15)
        for name in ("ACE", "Hybrid 1", "Hybrid 2", "Exploratory 2"):
            row = metrics[name, "rrf"]
            self.assertEqual(float(row["mrr"]), 1)
            self.assertEqual(int(row["n_biencoder_truncated"]), 0)


if __name__ == "__main__":
    unittest.main()
