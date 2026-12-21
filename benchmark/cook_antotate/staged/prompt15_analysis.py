"""Join frozen Cook–Antotate records for descriptive error analysis."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import prompt14c_evaluate as reactions
from prompt14b2_reference import SOURCE, PRELIMINARY, protected
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, validate, write_new


START = "7ccaa339d0fc879c0f6af485083ed477082db5ac"
PRIVATE = HERE / "_prompt15_private"
RESULTS = HERE / "integrated_error_analysis_results.json"
SPECIES = HERE / "_prompt13_private"
FROZEN_EVALUATION = reactions.PRIVATE / "reaction-evaluation-sealed.json"
HANDOFF = HERE / "_runs/prompt11-species-handoff/accepted-species-handoff.json"
OVERLAP = HERE.parent / "metadata_audit/overlap_evidence.json"
TRAINING = REPO / "benchmark/phase3/phase3b_full/dataset_manifest.json"
SELECTED_METHOD = REPO / "benchmark/phase3d/final_integration/selected_method.json"
SPECIES_ANCESTORS = (
    "_runs/prompt8-qwen-nf4-exact-id.json",
    "_runs/prompt9-species-primary/retrieved.json",
    "_runs/prompt9-species-primary/frozen.json",
    "_runs/prompt10a-species-ranking/provisional.json",
    "_runs/prompt10b-identity/identity-supported-provisional.json",
    "_runs/prompt10c-qualifiers/qualifier-assessed-species.json",
)
require = reactions.require
read = reactions.read_json
STATUS = ("mapping_agrees", "mapping_disagrees", "no_activated_annotation", "activated_but_mapping_unevaluable")
GROUPS = ("no_missing_or_disagreeing", "missing_only", "disagreeing_only", "missing_and_disagreeing")
VISIBLE = ("evidence_id", "kegg_id", "fused_rank", "fused_score", "bm25_rank", "trained_biencoder_rank",
           "name", "definition", "equation", "enzyme", "rclass", "brite")
ANALYSIS_NOTES = {
    ("R00006", "R00226"): {
        "observed": "Both records have the same reversible stoichiometry and EC. R00006 uses unspecified 2-acetolactate C00900, the published model accession. R00226 specifies (S)-2-acetolactate C06010. The S2Acetolactate symbol appeared in TARGET without an identifier. Both candidates were offered.",
        "interpretation": "The symbol can plausibly cue stereochemical specificity. This is a strict identifier disagreement; direction, stoichiometry and cofactors do not distinguish the two. The absent activated product identity and visible S prefix are consistent with this outcome, but their causal roles are untested.",
    },
    ("R09375", "R00704"): {
        "observed": "Both candidates share the NADH/H+/NAD+ redox context. R09375 uses riboflavin-pathway pyrimidine intermediates. R00704 contains the pyruvate and (R)-lactate pair, and the reversible equation fits the model in the opposite written orientation.",
        "interpretation": "TARGET explicitly showed pyruvate and D-lactate symbols and their ChEBI IDs. Those distinctions could separate the two despite the shared cofactor terms. Qwen's summary includes a cofactor-direction slip, which does not change its recorded accession.",
    },
    ("R07899", "R00230"): {
        "observed": "R07899 contains a jasmonate-related acyl-CoA pair and shares CoA and acetyl-CoA vocabulary. R00230 has the exact acetyl-phosphate and orthophosphate pair and is reversible. Both participant symbols appeared in TARGET.",
        "interpretation": "Acetyl phosphate and phosphate were displayed with ChEBI IDs that disagree under the frozen mapping proxy. Their unambiguous-looking model symbols and the candidate's complete compound equation plausibly helped discriminate, without showing that the IDs were ignored or that the proxy disagreements are biological errors.",
    },
    ("R00087", "R00199"): {
        "observed": "R00087 describes ATP hydrolysis to AMP and diphosphate, omitting pyruvate and phosphoenolpyruvate. R00199 has both and orthophosphate. Swapped lexical and dense ranks gave identical RRF scores and catalog ID order broke the tie.",
        "interpretation": "The full ATP, water, pyruvate, phosphate, AMP and PEP participant pattern was visible in TARGET. The kinase pool's normalization label differed from the model-implied enzyme, but the generated label did not appear in TARGET.",
    },
}


def species_status(row):
    expected = row["mapped_chebi_ids"]
    if not row["final_id"]:
        return STATUS[2]
    if not expected:
        return STATUS[3]
    return STATUS[0] if row["final_id"] in expected else STATUS[1]


def availability_group(states):
    missing, disagreement = STATUS[2] in states, STATUS[1] in states
    return GROUPS[2 * int(disagreement) + int(missing)]


def equation_key(sides):
    sides = tuple(tuple(sorted((name, str(Fraction(n))) for name, n in side.items())) for side in sides)
    return tuple(sorted(sides))


def pair(rows, first, second):
    a = {r["reaction_id"] for r in rows if r["correct"][first]}
    b = {r["reaction_id"] for r in rows if r["correct"][second]}
    n = len(rows)
    return {"denominator": n, "first_correct": len(a), "second_correct": len(b),
            "both_correct": len(a & b), "second_only_correct": len(b-a), "first_only_correct": len(a-b),
            "neither_correct": n-len(a | b), "second_minus_first_percentage_points": 100*(len(b)-len(a))/n}


def sealed_species(report_key, filename, kind, public):
    path = SPECIES / filename
    artifact = read(path)
    seal = {k: v for k, v in artifact.items() if k != "sha256"}
    require(file_sha(path) == public[report_key]["serialized_sha256"]
            and digest(seal) == artifact["sha256"] == public[report_key]["canonical_seal"]
            and artifact["kind"] == kind and artifact["evaluation_only"] is True, f"Species artifact differs: {kind}")
    return artifact


def source_inputs():
    species_public = read(HERE / "species_evaluation_results.json")
    mapping = sealed_species("reference_mapping_freeze", "reference-mapping-frozen.json", "species_reference_mapping", species_public)
    species = sealed_species("evaluation_freeze", "species-evaluation-frozen.json", "species_crossreference_evaluation", species_public)
    data = species["payload"]
    lineage = data["prediction_lineage"]
    require(data["reference_mapping_parent_sha256"] == mapping["sha256"]
            and lineage == species_public["prediction_lineage"]
            and all(data["metrics"][name] == species_public[name] for name in data["metrics"]), "Species evaluation lineage or public metrics differ")
    parent = None
    for relative, binding in zip(SPECIES_ANCESTORS, lineage[:len(SPECIES_ANCESTORS)], strict=True):
        path = HERE / relative
        artifact = read(path)
        require(file_sha(path) == binding["serialized_sha256"] and parent == binding["parent_sha256"]
                and binding["model_sha256"] == MODEL_SHA256, f"Species ancestor provenance differs: {relative}")
        reactions.check_envelope(artifact, binding["stage"], binding["algorithm_sha256"], parent, binding["canonical_seal"])
        parent = artifact["sha256"]
    handoff_doc = read(HANDOFF)
    handoff_lineage = next(x for x in lineage if x["stage"] == "species_accepted_handoff")
    handoff = reactions.check_envelope(handoff_doc, handoff_lineage["stage"], handoff_lineage["algorithm_sha256"],
                                       parent, handoff_lineage["canonical_seal"])
    require(file_sha(HANDOFF) == handoff_lineage["serialized_sha256"], "Species handoff bytes differ")
    refs, ref_detail, predictions, rx_lineage = reactions.load_inputs()
    require(rx_lineage["species_handoff_seal"] == handoff_doc["sha256"]
            and rx_lineage["historical_retrieval_seal"] == lineage[-2]["canonical_seal"]
            and rx_lineage["historical_selection_seal"] == lineage[-1]["canonical_seal"], "Species-reaction lineage link differs")
    rx_eval, rx_public = read(FROZEN_EVALUATION), read(reactions.RESULTS)
    rows = reactions.evaluation_rows(refs, ref_detail, predictions)
    require(file_sha(FROZEN_EVALUATION) == rx_public["verification"]["private_serialized_sha256"][FROZEN_EVALUATION.name]
            and rx_eval["sha256"] == digest({k: v for k, v in rx_eval.items() if k != "sha256"})
            == rx_public["verification"]["private_canonical_seal"]
            and rx_eval["lineage"] == rx_lineage and rx_eval["rows"] == rows
            and rx_eval["metrics"] == reactions.aggregate(rows) == rx_public["metrics"], "Reaction evaluation integrity or metric mismatch")
    sp_rows, hp_rows = data["rows"], handoff["handoff_rows"]
    require([x["species_id"] for x in sp_rows] == data["population"] == handoff["population"]
            == mapping["payload"]["population"] == [x["id"] for x in hp_rows] and len(sp_rows) == 101,
            "Species population differs across handoff and evaluation")
    return refs, ref_detail, predictions, rows, sp_rows, hp_rows, species_public, rx_public, {
        "species_evaluation": species["sha256"], "species_reference_mapping": mapping["sha256"],
        "species_handoff": handoff_doc["sha256"], "reaction_evaluation": rx_eval["sha256"],
        "reaction_baseline": rx_lineage["baseline_seal"],
        "species_evaluation_file_sha256": file_sha(SPECIES / "species-evaluation-frozen.json"),
        "reaction_evaluation_file_sha256": file_sha(FROZEN_EVALUATION),
        "overlap_audit_sha256": file_sha(OVERLAP), "training_dataset_manifest_sha256": file_sha(TRAINING),
        "selected_method_sha256": file_sha(SELECTED_METHOD),
    }


def candidate_data(ret, kid):
    positions = {method: next((item for item in ret[method] if item["kegg_id"] == kid), None)
                 for method in reactions.METHODS}
    item = next((r for r in ret["selection_candidates"] if r["kegg_id"] == kid), None)
    return {"accession": kid, "rank_and_score": positions, "llm_evidence": item}


def audit_rows(inputs):
    refs, detail, predictions, evaluation, species, handoff = inputs[:6]
    sp = {r["species_id"]: r for r in species}
    hp = {r["id"]: r for r in handoff}
    audited, discordant, unresolved = [], [], []
    for ref, frozen, score in zip(refs, predictions, evaluation, strict=True):
        if score["population"] == "structural":
            continue
        rid = ref["reaction_id"]
        source = detail[rid]
        ret = frozen["retrieval"]
        query = ret["query"]
        chemical_ids = set().union(*(set(side) for side in source["chemical_sides"]))
        participants = {}
        for sid, visible in query["species_evidence"].items():
            sg, hand = sp[sid], hp[sid]
            activated = bool(sg["final_id"])
            has_id = bool(visible["chebi"] or visible["kegg_compound"])
            require(activated == hand["accepted_annotation"] == has_id
                    and (not activated or sg["final_id"] == hand["annotation"].upper() == visible["chebi"][0]),
                    f"{rid}: frozen participant activation differs for {sid}")
            participants[sid] = {
                "role_group": "chemical" if sid in chemical_ids else "catalyst",
                "normalized_names": sg["normalized_names"], "predicted_type": sg["predicted_type"],
                "phase1_category": sg["phase1_category"], "activated_id": sg["final_id"],
                "provisional_id": sg["provisional_id"], "published_id": sg["published_identifier"],
                "supported_mapping_ids": sg["mapped_chebi_ids"], "mapping_status": sg["mapping_status"],
                "annotation_state": species_status(sg), "failure_attribution": sg["failure_attribution"],
                "selection_origin": sg["selection_origin"], "handoff_outcome": hand["handoff_outcome"],
                "identity_status": sg["identity_status"], "qualifier_status": sg["qualifier_status"],
                "final_qualifier": sg["final_qualifier"], "chemical_identifier_visible": has_id,
                "excluded_from_chemical_evidence": not has_id,
                "frozen_production_species_evidence": visible,
            }
        require(chemical_ids <= participants.keys() and len(participants.keys()-chemical_ids) == 1,
                f"{rid}: catalyst-free participants do not match production")
        ordered = query["query_enrichment"]
        prepared = {"reaction_id": rid, "population": score["population"], "reference_status": ref["reference_status"],
                    "model_equation": ref["model_equation"], "catalyst_free_equation": ref["chemical_equation_without_enzyme"],
                    "equation_group": equation_key(source["chemical_sides"]), "model_implied_ec": ref["preliminary_reaction_ec"],
                    "participants": participants, "group": availability_group([participants[s]["annotation_state"] for s in chemical_ids]),
                    "chemical_participants": len(chemical_ids),
                    "chemical_identifiers_visible": sum(participants[s]["chemical_identifier_visible"] for s in chemical_ids),
                    "p1_lexical_query": ordered["bm25_query"], "q2_dense_query": ordered["dense_query"],
                    "retrieval_participant_enrichment": ordered["participants"], "retrieval_ec_claims": ordered["ec_claims"],
                    "llm_target": query["query"], "predicted_kegg_id": score["predicted_kegg_id"],
                    "rank_one_rrf_id": score["rrf_rank_one"], "rank_one_dense_id": ret["dense"][0]["kegg_id"],
                    "retrieval_status": score["retrieval_status"], "selection_status": score["selection_status"],
                    "strict_reference_ids": score["reference_ids"], "strict_reference_ranks": score["reference_ranks"], "correct": None}
        if score["population"] == "strict":
            prepared["correct"] = {"rrf": score["retrieval_only_correct"], "llm": score["llm_correct"],
                                   "dense": prepared["rank_one_dense_id"] in score["reference_ids"]}
            if score["retrieval_only_correct"] != score["llm_correct"]:
                keys = set(score["reference_ids"]) | {score["rrf_rank_one"], score["predicted_kegg_id"]}
                key = (score["rrf_rank_one"], score["predicted_kegg_id"])
                discordant.append({**prepared, "comparison": ANALYSIS_NOTES[key],
                                   "accepted_reference_records": {k: source["validated_assignments"][i]
                                                                  for i, k in enumerate(score["reference_ids"])},
                                   "candidates": {kid: candidate_data(ret, kid) for kid in sorted(keys)},
                                   "full_llm_visible_candidates": [{k: item[k] for k in VISIBLE} for item in ret["selection_candidates"]],
                                   "llm_original_answer": frozen["selection"]["record"]["validation"]["answer"]})
        else:
            unresolved.append({**prepared, "candidate_details": {kid: candidate_data(ret, kid)
                               for kid in sorted(set(score["plausible_ids"]) | {score["predicted_kegg_id"]})},
                               "reference_review": source["focused_review"],
                               "llm_original_answer": frozen["selection"]["record"]["validation"]["answer"]})
        audited.append(prepared)
    return audited, discordant, unresolved


def performance(rows):
    strict = [r for r in rows if r["population"] == "strict"]
    result = {"eligible": len(rows), "strict": len(strict), "unresolved": len(rows)-len(strict)}
    for label, fn in (("bm25_top10", lambda r: (r["strict_reference_ranks"]["bm25"] or 0) in range(1, 11)),
                      ("dense_top10", lambda r: (r["strict_reference_ranks"]["dense"] or 0) in range(1, 11)),
                      ("rrf_top10", lambda r: (r["strict_reference_ranks"]["rrf"] or 0) in range(1, 11)),
                      ("dense_rank_one", lambda r: r["correct"]["dense"]),
                      ("rrf_rank_one", lambda r: r["correct"]["rrf"]),
                      ("llm_final", lambda r: r["correct"]["llm"])):
        result[label] = reactions.proportion(sum(fn(r) for r in strict), len(strict))
    return result


def summarize(audit, discordant, unresolved, species_public, rx_public):
    strict = [r for r in audit if r["population"] == "strict"]
    require((len(audit), len(strict), len(discordant), len(unresolved)) == (57, 49, 4, 8), "Unexpected analysis population")
    paired = {f"{a}_vs_{b}": pair(strict, a, b) for a, b in (("dense", "rrf"), ("dense", "llm"), ("rrf", "llm"))}
    require(paired["rrf_vs_llm"]["second_correct"] == rx_public["metrics"]["selection"]["exact_match_accuracy"]["numerator"]
            and paired["rrf_vs_llm"]["both_correct"] == rx_public["metrics"]["paired"]["cells"]["both_correct"],
            "Paired results did not reproduce Prompt 14C")
    chemical, catalysts, distinct = Counter(), Counter(), defaultdict(dict)
    for r in audit:
        for sid, data in r["participants"].items():
            group = data["role_group"]
            (chemical if group == "chemical" else catalysts)[data["annotation_state"]] += 1
            distinct[group][sid] = data
    groups = {name: performance([r for r in audit if r["group"] == name]) for name in GROUPS}
    require(sum(group["eligible"] for group in groups.values()) == 57
            and sum(group["strict"] for group in groups.values()) == 49, "Availability strata are not exhaustive")
    clusters = defaultdict(list)
    for r in strict:
        clusters[r["equation_group"]].append(r)
    grouped = {method: {
        "each_equation_equal_weight_percent": 100*float(sum(
            (Fraction(sum(r["correct"][method] for r in group), len(group)) for group in clusters.values()), Fraction(0))/len(clusters)),
        "all_rows_correct_groups": sum(all(r["correct"][method] for r in group) for group in clusters.values()),
        "any_row_correct_groups": sum(any(r["correct"][method] for r in group) for group in clusters.values()),
    } for method in ("dense", "rrf", "llm")}
    p13 = species_public["conditions"]["B_any_all"]["failure_attribution"]
    return {
        "source_populations": {"eligible": len(audit), "strict": len(strict), "unresolved": len(unresolved),
                               "structural_exclusions": 37},
        "paired": paired, "all_eligible_and_strict": performance(audit), "by_availability": groups,
        "participant_incidences": {"chemical": dict(chemical), "catalyst": dict(catalysts)},
        "distinct_participants": {name: dict(Counter(x["annotation_state"] for x in items.values()))
                                  for name, items in distinct.items()},
        "handoff_outcomes_distinct_participants": {name: dict(Counter(x["handoff_outcome"] for x in items.values()))
                                                   for name, items in distinct.items()},
        "participant_missing_by_stage_distinct_chemicals": dict(Counter(
            x["failure_attribution"] for x in distinct["chemical"].values() if x["annotation_state"] == STATUS[2])),
        "chemical_crossreference_disagreement_distinct": sum(
            x["annotation_state"] == STATUS[1] for x in distinct["chemical"].values()),
        "chemical_evidence_coverage": {"all_chemicals_visible": sum(r["chemical_identifiers_visible"] == r["chemical_participants"] for r in audit),
                                       "some_chemicals_visible": sum(0 < r["chemical_identifiers_visible"] < r["chemical_participants"] for r in audit),
                                       "no_chemicals_visible": sum(not r["chemical_identifiers_visible"] for r in audit),
                                       "eligible_with_parsed_ec_claim": sum(bool(r["retrieval_ec_claims"]) for r in audit),
                                       "eligible_with_assisted_ec_claim": sum(any(x["eligible_assisted"] for x in r["retrieval_ec_claims"]) for r in audit)},
        "equation_group_sensitivity": {"groups": len(clusters), "group_sizes": dict(Counter(str(len(v)) for v in clusters.values())),
                                       "methods": grouped},
        "species_prompt13_any_mapping_failure_attribution": p13,
        "unresolved_descriptive": {"selected": sum(r["selection_status"] == "selected" for r in unresolved),
            "prediction_in_plausible_set": sum(r["predicted_kegg_id"] in r["reference_review"] for r in unresolved),
            "plausible_id_in_top10": sum(any(r["candidate_details"][kid]["llm_evidence"] for kid in r["reference_review"]) for r in unresolved)},
        "discordant_cases": {"selection_gains": sum(r["correct"]["llm"] for r in discordant),
                             "selection_losses": sum(not r["correct"]["llm"] for r in discordant)},
        "overlap_provenance": {"audit": read(OVERLAP), "dataset": read(TRAINING),
                               "method": read(SELECTED_METHOD)["method"]},
    }


def markdown_cases(cases):
    lines = ["# Four discordant grounded selection cases", ""]
    for case in cases:
        lines.extend([f"## {case['reaction_id']}", "", case["model_equation"], "", case["catalyst_free_equation"],
                      "", f"Model-implied EC {case['model_implied_ec']}.", "", case["comparison"]["observed"],
                      "", case["comparison"]["interpretation"], "",
                      "| KEGG | Equation | BM25 rank / score | Dense rank / score | RRF rank / score |",
                      "|---|---|---|---|---|"])
        for kid, detail in case["candidates"].items():
            entry = detail["llm_evidence"]
            positions = [f"{v['rank']} / {v['score']:.10g}" if v else "absent"
                         for v in detail["rank_and_score"].values()]
            lines.append("| " + " | ".join([kid, entry["equation"], *positions]) + " |")
        ans = case["llm_original_answer"]
        lines.extend(["", f"Original Qwen confidence {ans['confidence']}. Selected {ans['predicted_kegg_id']} at evidence rank {ans['selected_evidence_rank']}.",
                      "", ans["reasoning_summary"], "", "Exact TARGET text", "", "```text", case["llm_target"], "```", "",
                      "| Species | Normalized names | Activated ID | Published ID | Mapping and handoff |",
                      "|---|---|---|---|---|"])
        for sid, sp in case["participants"].items():
            lines.append("| " + " | ".join([sid, ", ".join(sp["normalized_names"]), sp["activated_id"] or "—",
                         sp["published_id"] or "—", sp["annotation_state"] + " / " + sp["handoff_outcome"]]) + " |")
        lines.append("")
    return "\n".join(lines)


def markdown_unresolved(rows):
    lines = ["# Unresolved reference review", "", "Coverage only. No correctness is assigned.", "",
             "| Reaction | Classification | Plausible ID and BM25/dense/RRF ranks | Prediction and ranks | Retained discrepancy and review question |",
             "|---|---|---|---|---|"]
    for row in rows:
        def describe(kid):
            ranks = row["candidate_details"][kid]["rank_and_score"]
            return f"{kid} (" + "/".join(str(v["rank"]) if v else "absent" for v in ranks.values()) + ")"
        review = row["reference_review"]
        lines.append("| " + " | ".join([row["reaction_id"], row["reference_status"],
                     ", ".join(describe(k) for k in review), describe(row["predicted_kegg_id"]),
                     " ".join(f"{d['reason']} {d['human_question']}" for d in review.values())]) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve(), "Use primary aaaim Python")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    require(git("branch", "--show-current") == "benchmark/cook-antotate-case-study"
            and git("merge-base", START, "HEAD") == START, "Unexpected worktree or starting lineage")
    extra = [HERE / rel for rel, _ in reactions.INPUTS.values()]
    extra += [reactions.RESULTS, HERE / "species_evaluation_results.json", HANDOFF, OVERLAP, TRAINING, SELECTED_METHOD, PRELIMINARY]
    extra += [p for p in reactions.PRIVATE.glob("*") if p.is_file()]
    extra += [SOURCE / n for n in ("pcbi.1014227.s001.txt", "pcbi.1014227.s004.txt", "pcbi.1014227.s005.sbml",
                                   "cook_antotate_reaction_reference_annotations.csv")]
    before = protected(extra)
    inputs = source_inputs()
    audit, cases, unresolved = audit_rows(inputs)
    aggregate = summarize(audit, cases, unresolved, inputs[6], inputs[7])
    private = {"species-to-reaction-evidence.json": audit, "discordant-selection-cases.json": cases,
               "unresolved-reference-review.json": unresolved}
    descriptions = {"discordant-selection-cases.md": markdown_cases(cases), "unresolved-reference-review.md": markdown_unresolved(unresolved)}
    if not args.verify:
        require(not any(p.exists() for p in [RESULTS, *(PRIVATE / name for name in private | descriptions)]),
                "Refusing to overwrite Prompt 15 results")
        for name, value in private.items():
            write_new(PRIVATE / name, value)
        for name, content in descriptions.items():
            (PRIVATE / name).write_text(content, encoding="utf-8", newline="\n")
    for name, value in private.items():
        require(digest(read(PRIVATE / name)) == digest(value), f"Private readback differs: {name}")
    require(all((PRIVATE / name).read_text(encoding="utf-8") == content for name, content in descriptions.items()),
            "Private report readback differs")
    require(protected(extra) == before, "Protected inputs changed")
    results = {"schema": "cook-antotate-integrated-error-analysis-v1", "starting_commit": START,
               "lineage": inputs[8], "analysis": aggregate,
               "verification": {"protected_files": len(before), "protected_manifest_sha256": digest(before),
                                "private_sha256": {name: file_sha(PRIVATE / name) for name in private | descriptions},
                                "inference_invocations": 0, "retrieval_invocations": 0}}
    if args.verify:
        require(read(RESULTS) == results, "Integrated aggregate differs")
    else:
        write_new(RESULTS, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
