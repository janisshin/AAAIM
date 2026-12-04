import unittest
from collections import defaultdict

import numpy as np

from run import HERE, audit, key, load_jsonl, make_query, position_permutation, read_csv, sha


class ValidationTests(unittest.TestCase):
    def test_query_prefix_and_injection_guard(self):
        base = "Equation: X => Y\nParticipants: X"
        query, spans = make_query(base, "ABC", {"A": "Canonical metabolites: x", "C": "Reaction enzymes: 1.2.3.4"})
        self.assertTrue(query.startswith(base + "\n"))
        self.assertEqual([s[0] for s in spans], ["A", "C"])
        self.assertEqual(make_query(base, "B", {})[0], base)
        with self.assertRaises(ValueError):
            make_query(base, "A", {"A": "R00001"})

    def test_rrf_complete_permutation_with_ascending_zero_tail(self):
        self.assertEqual(position_permutation([4,3],[3,4],6), [3,4,0,1,2,5])

    def test_frozen_artifacts_and_ledger(self):
        freeze = audit.read_json(HERE / "ranking_freeze.json")
        self.assertEqual(freeze["rows"], 10659)
        for filename, expected in freeze["files"].items():
            self.assertEqual(sha(HERE / filename), expected)
        ledger = read_csv(HERE / "ec_provenance_ledger.csv")
        self.assertEqual({r["split"] for r in ledger}, {"train", "validation"})
        for split, expected in (("train", 2667), ("validation", 934)):
            self.assertEqual(len({key(r) for r in ledger if r["split"] == split and r["eligible_assisted"] == "True"}), expected)
        self.assertFalse(any(r["eligible_assisted"] == "True" and r["provenance"] == "confirmed_target_derived" for r in ledger))

    def test_identical_component_texts_have_identical_top100(self):
        queries = {(key(r),r["fields"]):r["query"] for r in load_jsonl(HERE / "queries.jsonl.gz")}
        index = list(load_jsonl(HERE / "ranking_index.jsonl.gz"))
        with np.load(HERE / "rankings.npz") as arrays:
            for method in ("bm25", "biencoder"):
                data, lookup = arrays[method], defaultdict(set)
                for row in index:
                    query = queries[key(row), row[f"{method}_fields"]]
                    lookup[query].add(row[f"{method}_index"])
                self.assertTrue(all(len({data[i,:100].tobytes() for i in values}) == 1 for values in lookup.values()))

    def test_reuse_control_and_primary_denominator(self):
        rows = read_csv(HERE / "reaction_level_results.csv")
        grouped = defaultdict(dict)
        for row in rows:
            grouped[row["regime"],row["configuration"],row["method"]][key(row)] = row["reference_rank"]
        self.assertTrue(all(len(rows) == 969 for rows in grouped.values()))
        for name in ("Baseline","Shared A","Hybrid B/A"):
            for method in ("bm25","biencoder","rrf"):
                self.assertEqual(grouped["conservative",name,method],grouped["metadata_assisted",name,method])


if __name__ == "__main__":
    unittest.main()
