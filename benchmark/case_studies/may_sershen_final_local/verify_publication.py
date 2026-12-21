"""Verify the revised May publication from saved artifacts and local Git history."""
from collections import Counter
from pathlib import Path
import json
import sqlite3
import subprocess

from finish_reg002 import canonical, digest, rows, verify

PACKAGE = Path(__file__).resolve().parent
PATH = "benchmark/case_studies/may_sershen_final_local"
PRIOR = "ddcdf510e2a15601f1cf681d1bd0a601bc556e15"


class HistoricalBlob:
    def __init__(self, name):
        self.name = name

    def read_bytes(self):
        return subprocess.check_output(["git", "-C", str(PACKAGE.parents[2]), "cat-file", "blob",
                                        f"{PRIOR}:{PATH}/{self.name}"])


class HistoricalPackage:
    def __truediv__(self, name):
        return HistoricalBlob(name)


def main():
    manifest = json.loads((PACKAGE / "publication_manifest.json").read_bytes())
    assert manifest["previous_publication_commit"] == PRIOR
    checksum_bytes = (PACKAGE / "artifact_checksums.json").read_bytes()
    assert digest(checksum_bytes) == manifest["artifact_checksums_sha256"]
    checksums = json.loads(checksum_bytes)
    assert set(checksums) == {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*")
                             if p.is_file() and p.name not in {"artifact_checksums.json", "publication_manifest.json"}
                             and "__pycache__" not in p.parts}
    assert all(digest((PACKAGE / name).read_bytes()) == sha for name, sha in checksums.items())
    original = json.loads((PACKAGE / "provenance/reg002_local_package_checksums.json").read_bytes())
    assert len(original) == 48
    adapted = {p for p, sha in original.items() if checksums[p] != sha}
    assert adapted == set(manifest["adapted_local_paths"])
    stats, _ = verify(PACKAGE, HistoricalPackage())
    expected = {"Qwen": (14, 1, 0, 0, 6, 14, 21, 21),
                "MetaboLLM": (14, 0, 1, 2, 4, 16, 18, 21)}
    columns = ("correct_positive", "wrong_positive", "positive_abstention", "appropriate_abstention",
               "wrong_no_match", "overall_correct", "valid_selections", "compliant")
    for model, row in stats.items():
        assert tuple(int(row[k]) for k in columns) == expected[model]
        assert all(int(row[k]) == 0 for k in ("schema_format_violation", "semantic_evidence_violation",
                                               "operational_failure"))
        assert float(row["precision"]) == int(row["correct_positive"]) / int(row["valid_selections"])
        assert float(row["coverage"]) == int(row["valid_selections"]) / 21
    seal = json.loads((PACKAGE / "inference_seal.json").read_bytes())
    for name, model in seal["models"].items():
        file = PACKAGE / f"{name}.sqlite"
        with sqlite3.connect(file.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            previous, states = "", {}
            for payload, sha in db.execute("SELECT payload,hash FROM events ORDER BY id"):
                event = json.loads(payload)
                assert grounded_digest(event) == sha and event["previous"] == previous
                states.setdefault(json.loads(event["key"])[-1], []).append(event["event"])
                previous = sha
            assert set(states) == {f"v{i}" for i in range(1, 23) if i != 20}
            assert all(value == ["started", "responded", "completed"] for value in states.values())
            assert previous == model["chain_tip"]
    inventory = rows(PACKAGE / "reaction_inventory.csv")
    assert len(inventory) == 22
    assert Counter(row["cohort"] for row in inventory) == {
        "Reference-positive": 15, "Reviewed no-match": 6, "Deterministic exclusion": 1}
    assert [(r["reaction_id"], r["exclusion_reason"]) for r in inventory if r["eligible"] == "False"] == [("v20", "biomass")]
    print(f"Verified {len(checksums)} publication hashes and {48 - len(adapted)}/48 byte-identical local payloads.")
    print("Verified 42 unique starts, v20 exclusion, retained rank/figure data, matched transitions and both prediction-only SBMLs.")


def grounded_digest(value):
    return digest(canonical(value))


if __name__ == "__main__":
    main()
