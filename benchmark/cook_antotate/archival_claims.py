"""Recheck manuscript claims from frozen sources and archived claim definitions."""

from collections import defaultdict
import csv
from fractions import Fraction
import json
from pathlib import PurePosixPath
import re

from archive_cook_antotate import read, require


MARKER = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
SOURCES = {
    "model": "metadata_audit/model_inventory.json",
    "sp": "staged/species_evaluation_results.json",
    "rx": "staged/reaction_evaluation_results.json",
    "ref": "staged/reaction_reference_construction_results.json",
    "base": "staged/corrected_reaction_baseline_verification.json",
    "runtime": "staged/qwen_runtime.json",
    "sr": "staged/species_retrieval.json",
    "integrated": "staged/integrated_error_analysis_results.json",
}
DOCUMENTS = {
    "FINAL_CASE_STUDY_REPORT.md", "MANUSCRIPT_CASE_STUDY_DRAFT.md",
    "SUPPLEMENTARY_METHODS.md", "FIGURE_AND_TABLE_INDEX.md",
}


def score_claim(definition, value, paired, proportion, exact_mcnemar):
    kind, expected = definition["kind"], definition["v"]
    numerator, denominator = None, definition["den"]
    if kind in {"ratio", "wilson"}:
        numerator, denominator = expected[:2]
        computed = proportion(numerator, denominator)
        require((value["numerator"], value["denominator"]) == (numerator, denominator),
                "Claim numerator or denominator differs")
        if kind == "ratio":
            require(abs(value["percent"] - computed["percent"]) < 0.000051, "Claim proportion differs")
            return numerator, denominator, f"{numerator}/{denominator} ({computed['percent']:.2f}%)"
        low, high = expected[2:]
        bounds = value["wilson_95_percent"]
        require(bounds == [low, high]
                and all(abs(a - b) < 1e-10 for a, b in zip(bounds, computed["wilson_95_percent"], strict=True)),
                "Claim Wilson bounds differ")
        return numerator, denominator, f"{low:.2f}–{high:.2f}%"
    if kind == "mrr":
        numerator, denominator = value["sum_reciprocal_rank"], value["denominator"]
        require(abs(value["value"] - expected) < 1e-12
                and abs(float(Fraction(numerator) / denominator) - expected) < 1e-12, "Claim MRR differs")
        return numerator, denominator, f"{expected:.4f}"
    if kind == "mcnemar":
        gain, loss = paired["llm_only_correct"], paired["retrieval_only_correct"]
        require(value == expected == exact_mcnemar(gain, loss), "Claim McNemar result differs")
        return None, gain + loss, f"{expected:.3f}"
    if kind == "pp":
        numerator, denominator = paired["llm_only_correct"] - paired["retrieval_only_correct"], sum(paired.values())
        require(abs(value - expected) < 1e-12 and abs(100 * numerator / denominator - expected) < 1e-12,
                "Claim percentage point difference differs")
        return numerator, denominator, f"{expected:+.2f} percentage points"
    if kind in {"sum", "group_n", "group_r", "group_q"}:
        if kind == "sum":
            numerator = sum(value.values())
        else:
            groups = [value[name] for name in ("missing_only", "disagreeing_only", "missing_and_disagreeing")]
            numerator = sum(group["strict"] if kind == "group_n"
                            else group[{"group_r": "rrf_top10", "group_q": "llm_final"}[kind]]["numerator"]
                            for group in groups)
        require(numerator == expected, "Claim group total differs")
        text = f"{numerator}/{denominator}" if kind in {"group_r", "group_q"} else str(numerator)
        return numerator, denominator, text
    if kind == "kgrid":
        require(list(value) == expected, "Claim retrieval cutoffs differ")
        return None, denominator, "Recall@" + "/".join(expected)
    require(value == expected, "Claim source value differs")
    if kind == "range":
        return None, denominator, "–".join(map(str, expected))
    if kind == "wilson_level":
        return None, denominator, "95%"
    if kind == "bit":
        require(value is True, "Four-bit configuration is disabled")
        return None, denominator, "4-bit"
    if type(expected) is int:
        return expected, denominator, f"{expected:,}"
    return None, denominator, str(expected)


def verify_claims(case, supplement, checked_sha, reactions):
    manuscript = case / "manuscript"
    record = read(manuscript / "publication_verification.json")
    for group in ("public_source_sha256", "original_figure_sha256", "package_sha256"):
        for path, expected in record[group].items():
            relative = PurePosixPath(path)
            if group == "package_sha256":
                require(len(relative.parts) == 1 and relative.name == path, "Invalid manuscript path")
                relative = PurePosixPath("benchmark/cook_antotate/manuscript") / relative
            checked_sha(relative, expected)
    values = {name: read(case / path) for name, path in SOURCES.items()}
    sp, rx, base = (values[name] for name in ("sp", "rx", "base"))
    seals = {
        "sp": sp["evaluation_freeze"]["canonical_seal"],
        "rx": rx["verification"]["private_canonical_seal"],
        "base": base["canonical_seal"],
        "integrated": values["integrated"]["lineage"]["reaction_evaluation"],
        "ref": values["ref"]["private_deliverable_sha256"]["reaction_reference_annotations.csv"],
        "model": values["model"]["conversion"]["sha256"],
        "runtime": record["public_source_sha256"]["benchmark/cook_antotate/" + SOURCES["runtime"]],
        "sr": record["public_source_sha256"]["benchmark/cook_antotate/" + SOURCES["sr"]],
    }
    definitions = read(supplement / "definitions.json")
    by_id = {item["id"]: item for item in definitions}
    require(len(by_id) == len(definitions), "Duplicate claim definition")
    templates = read(supplement / "templates.json")
    require(set(templates) == DOCUMENTS, "Claim template inventory differs")
    occurrences = defaultdict(list)
    computed = {}
    for name, template in templates.items():
        def replace(match):
            claim = match[1]
            occurrences[claim].append(f"{name}:{template.count(chr(10), 0, match.start()) + 1}")
            if claim not in computed:
                item = by_id[claim]
                path = item["path"]
                value = values[item["src"]]
                fields = path.split(".") if isinstance(path, str) else path
                for part in fields:
                    value = value[part]
                try:
                    numerator, denominator, rendered = score_claim(
                        item, value, rx["metrics"]["paired"]["cells"], reactions.proportion, reactions.exact_mcnemar)
                except ValueError as exc:
                    raise ValueError(f"{claim}: {exc}") from exc
                if item["kind"] == "kgrid":
                    require(all(list(sp["conditions"][g]["retrieval"]["recall"]) == item["v"]
                                for g in ("A_unique_all", "B_any_all")), "Species retrieval cutoffs differ")
                computed[claim] = {
                    "claim_id": claim, "exact_claim": f"{item['label']}: {rendered}",
                    "numerator": "" if numerator is None else str(numerator),
                    "denominator": "" if denominator is None else str(denominator),
                    "reported_value": rendered, "evaluation_population": item["pop"],
                    "source_artifact": "benchmark/cook_antotate/" + SOURCES[item["src"]],
                    "source_location": path if isinstance(path, str) else "/" + "/".join(path),
                    "frozen_identifier": seals[item["src"]], "qualifications": item["qual"],
                }
            return computed[claim]["reported_value"]

        rendered = MARKER.sub(replace, template).rstrip() + "\n"
        require("{{" not in rendered and rendered == (manuscript / name).read_text(encoding="utf-8"),
                f"Manuscript wording or claim differs: {name}")

    for claim, item in computed.items():
        item["document_locations"] = "; ".join(dict.fromkeys(occurrences[claim]))
    with (manuscript / "QUANTITATIVE_CLAIMS_LEDGER.csv").open(encoding="utf-8", newline="") as source:
        stored = list(csv.DictReader(source))
    require(stored == list(computed.values()), "Published claims ledger differs from the recomputed claims")
    count = len(stored)
    mentions = sum(map(len, occurrences.values()))
    figure_files = len(record["original_figure_sha256"])
    require(count == record["claims"]["unique_verified"] == 191
            and mentions == record["claims"]["document_occurrences"] == 291
            and figure_files == 24, "Manuscript verification population differs")
    return {"claims": count, "occurrences": mentions, "figure_files": figure_files}
