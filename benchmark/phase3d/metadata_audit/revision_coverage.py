"""Project revised coverage from the completed audit, with no source SBML or labels."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT_SIZES = {"train": 3497, "validation": 969}
LOCAL_EC_SOURCES = {"reaction_cvterm", "reaction_name", "reaction_id",
                    "modifier_structured_id", "modifier_name_or_cvterm",
                    "gene_product_structured_id", "gene_product_name_or_cvterm"}


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(r["split"] not in SPLIT_SIZES for r in rows):
        raise ValueError("Unexpected split in original audit projection")
    return rows


def eligible_ec(claims):
    return {ec for ec, source, _, status in claims
            if source in LOCAL_EC_SOURCES and status in {"permissible", "uncertain"}
            and re.fullmatch(r"\d+\.\d+\.\d+\.\d+", ec)}


def main():
    reactions = read("metadata_availability.csv")
    participants = [r for r in read("participant_metadata.csv") if r["chemical_proxy"] == "True"]
    config = json.loads((HERE / "proposed_config.json").read_text(encoding="utf-8"))
    output = []

    def record(split, regime, field, denominator, count, unit="reaction"):
        output.append(dict(split=split, regime=regime, field=field, unit=unit, denominator=denominator,
                           count=count, proportion=count / denominator if denominator else ""))

    for split, n in SPLIT_SIZES.items():
        selected = [r for r in reactions if r["split"] == split]
        assert len(selected) == len({(r["model_id"], r["reaction_id"]) for r in selected}) == n
        flags = []
        sources = Counter()
        for row in selected:
            claims = json.loads(row["model_ec_evidence"])
            ec = eligible_ec(claims)
            sources.update({source for code, source, _, status in claims
                            if code in ec and source in LOCAL_EC_SOURCES
                            and status in {"permissible", "uncertain"}})
            flags.append({f for f in "ABC" if (bool(ec) if f == "C" else row[f] == "True")})
        for source in sorted(LOCAL_EC_SOURCES):
            record(split, "metadata_assisted", source, n, sources[source])
        for regime, spec in config["regimes"].items():
            for name, pair in spec["configurations"].items():
                for method, fields in (("either", pair["bm25"] + pair["biencoder"]), *pair.items()):
                    record(split, regime, f"{name} / {method}", n,
                           sum(bool(set(fields) & f) for f in flags))

        subset = [r for r in participants if r["split"] == split]
        baseline = [r for r in subset if r["baseline_participant"] == "True"]
        visible_ids = {"nonempty_display": lambda r: bool(r["baseline_species_name"]),
                       "display_differs_from_id": lambda r: bool(r["baseline_species_name"] and r["baseline_species_name"] != r["species_id"]),
                       "has_chebi": lambda r: bool(r["chebi"]),
                       "has_direct_kegg": lambda r: bool(r["direct_kegg"]),
                       "has_either_identity": lambda r: bool(r["chebi"] or r["direct_kegg"]),
                       "has_neither_identity": lambda r: not (r["chebi"] or r["direct_kegg"]),
                       "new_name": lambda r: bool(r["new_name"]),
                       "new_compound": lambda r: bool(r["new_compound"]),
                       "redundant_label": lambda r: bool(r["canonical_name"]) and
                       " ".join(r["canonical_name"].casefold().split()) == " ".join(r["baseline_species_name"].casefold().split()),
                       "missing_label_single_accepted_chebi": lambda r: r["missing_label"] == "True",
                       "missing_mapping_single_accepted_chebi": lambda r: r["missing_mapping"] == "True",
                       "ambiguous": lambda r: r["ambiguous"] == "True",
                       "unsupported_chebi_qualifier": lambda r: r["unsupported"] == "True"}
        record(split, "baseline_participants", "present_in_frozen_query", len(subset), len(baseline),
               "chemical_participant_occurrence_proxy")
        for field, predicate in visible_ids.items():
            record(split, "baseline_participants", field, len(baseline), sum(predicate(r) for r in baseline),
                   "baseline_chemical_participant_occurrence_proxy")
        for fld in ("has_chebi", "has_direct_kegg", "has_either_identity"):
            keyed = {}
            for row in baseline:
                key = row["model_id"], row["reaction_id"]
                keyed[key] = keyed.get(key, False) or visible_ids[fld](row)
            record(split, "baseline_reactions", fld, n, sum(keyed.values()))
            if fld == "has_either_identity":
                record(split, "baseline_reactions", "no_participant_with_either_identity", n,
                       n - sum(keyed.values()))
    with (HERE / "revised_metadata_coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
