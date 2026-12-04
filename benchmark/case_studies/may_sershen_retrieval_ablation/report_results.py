"""Derive paired tables and a human-readable analysis from frozen retrieval outputs.

Chemistry comments below are post-retrieval review, never query inputs.
"""
import collections
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

from run_experiment import CONDITIONS, METHODS, read_csv, write_csv, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHEMISTRY = {
    "v1": ("H2O", "Reverse KEGG orientation accepted; simplified reaction omits water."),
    "v2": ("none", "Citrate/isocitrate identity is compatible; model lacks explicit charge/formula."),
    "v3": ("NADP+, CO2, NADPH, H+", "NADP-dependent reference is supported by original EC 1.1.1.42; substrate/product equation alone cannot establish cofactor specificity. Paper explicitly omits NADP/NADPH."),
    "v4": ("NADP+, CO2, NADPH, H+", "Duplicate chemistry of v3 with distinct enzyme variable; not an independent reaction identity."),
    "v5": ("CO2", "Decarboxylation is compressed to AKG-to-SUCCSAL in SBML."),
    "v6": ("NAD+, H2O, NADH, H+", "Original EC supports NAD-dependent reference, but SBML omits the entire cofactor pair."),
    "v7": ("none", "FAD equation matches reference chemistry; original EC 1.3.99.1 is obsolete. No updated EC is supplied to queries."),
    "v8": ("H2O", "Reverse KEGG orientation accepted; malate stereochemistry comes from reviewed species identity."),
    "v9": ("H+", "NAD+ is the manually reviewed input identity; model omits proton."),
    "v10": ("none", "Exact metabolite transformation; GLX and SUCC have no exact mapping in the supplied ChEBI-to-KEGG resource."),
    "v11": ("none", "Duplicate chemistry of v10 with distinct enzyme variable; not an independent reaction identity."),
    "v12": ("H2O", "Reverse KEGG orientation accepted; GLX lacks an exact compound mapping."),
    "v13": ("H2O, ammonia, H+", "Reference is reverse-oriented glycine dehydrogenase chemistry. Model omits nitrogen substrate; nearby glycolate chemistry is a confounder. GLY is reviewed glycine, not glycolate."),
    "v16": ("H+, H2O", "Equation-level match after scaling KEGG by 1/2. Paper describes non-proton-translocating quinone-mediated respiration; equation-level NADH oxidase matching does not prove this enzyme identity."),
    "v19": ("H2O", "KEGG equation is ATP hydrolysis in reverse and omits model's four protons; it does not encode compartment-specific proton coupling."),
}


def percentage(value):
    return f"{100 * float(value):.1f}%"


def main():
    metrics = read_csv(HERE / "metrics.csv")
    lookup = {(x["condition"], x["method"]): x for x in metrics}
    rows = read_csv(HERE / "reaction_level_results.csv")
    by_key = {(x["reaction_id"], x["condition"], x["method"]): x for x in rows}
    positives = sorted({x["reaction_id"] for x in rows if x["reference_positive"] == "True"}, key=lambda x: int(x[1:]))
    original_hits = {rid for rid in positives if int(by_key[rid, "Baseline", "rrf"]["reference_rank"]) <= 10}
    original_misses = [rid for rid in positives if rid not in original_hits]
    rank = lambda rid, c, m: int(by_key[rid, c, m]["reference_rank"]) if by_key[rid, c, m]["reference_rank"] else None
    hit = lambda rid, c, m: rank(rid, c, m) is not None and rank(rid, c, m) <= 10
    for row in rows:
        missing, concern = CHEMISTRY.get(row["reaction_id"], ("not_applicable", "No single accepted KEGG reference; qualitative candidate inspection only."))
        row["model_omits_reference_participants"] = missing
        row["reference_quality_notes"] = concern
        row["original_rrf_top10_hit"] = row["reaction_id"] in original_hits
    write_csv(HERE / "reaction_level_results.csv", rows)
    matrix, chemistry = [], []
    for rid in positives:
        base = by_key[rid, "Baseline", "rrf"]
        values = {"reaction_id": rid, "reaction_name": base["reaction_name"], "equation": base["reaction_equation"], "expected_kegg_id": base["expected_kegg_ids"], "original_rrf_top10_hit": rid in original_hits}
        values.update({f"{m}_{c}_rank": rank(rid, c, m) for m in METHODS for c in CONDITIONS})
        matrix.append(values)
        chemistry.append({"reaction_id": rid, "reaction_name": base["reaction_name"], "equation": base["reaction_equation"], "expected_kegg_id": base["expected_kegg_ids"],
            "reference_in_catalog": base["reference_in_catalog"], "reference_definition": base["reference_definition"], "reference_equation": base["reference_equation"],
            "omitted_reference_participants": CHEMISTRY[rid][0], "quality_notes": CHEMISTRY[rid][1]})
    write_csv(HERE / "reference_rank_matrix.csv", matrix)
    write_csv(HERE / "reference_chemistry_review.csv", chemistry)
    baseline = json.loads((HERE / "baseline_reproduction.json").read_text())
    queries = [json.loads(x) for x in (HERE / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    truncation = {c: [x["reaction_id"] for x in queries if x["condition"] == c and x["truncated"]] for c in CONDITIONS}
    write_json(HERE / "truncation_summary.json", {c: {"n_truncated": len(truncation[c]), "reaction_ids": truncation[c],
        "maximum_tokens": max(x["wordpiece_tokens_including_special"] for x in queries if x["condition"] == c)} for c in CONDITIONS})
    rrf_table = ["| Condition | BM25 R@10 | Bi-encoder R@10 | RRF R@10 | RRF change | Original nine recovered | Original six lost |", "|---|---:|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        r = lookup[c, "rrf"]
        rrf_table.append(f"| {c} | {percentage(lookup[c, 'bm25']['recall_at_10'])} | {percentage(lookup[c, 'biencoder']['recall_at_10'])} | {percentage(r['recall_at_10'])} | {100 * float(r['delta_recall_at_10']):+.1f} pp | {r['recovered_of_original_nine_rrf_misses']} | {r['lost_of_original_six_rrf_hits']} |")
    best_value = max(float(lookup[c, "rrf"]["recall_at_10"]) for c in CONDITIONS)
    best = [c for c in CONDITIONS if float(lookup[c, "rrf"]["recall_at_10"]) == best_value]
    sources = [
        "Historical Phase 3C was a frozen-ranking evidence adapter, not an arbitrary-model retrieval API: [phase3c_grounded.py:134](../../scripts/phase3c_grounded.py#L134), [query population at :165](../../scripts/phase3c_grounded.py#L165), and [exact-query guard at :175](../../scripts/phase3c_grounded.py#L175).",
        "Historical query construction used SBML names (species ID fallback) and directly supplied ChEBI/KEGG evidence. It did not resolve ChEBI labels or map ChEBI to KEGG: [phase3_retrieval.py:73](../../scripts/phase3_retrieval.py#L73), especially :86–102. Direct KEGG annotations were assembled from SBML URIs: [build_species_evidence.py:76](../../scripts/build_species_evidence.py#L76), :104–125.",
        "The case-study-compatible public adapter is preserved verbatim from commit `509ec09c120570c231de93374d59085b36ee1468`: [species_evidence.py:36](historical_sources/species_evidence.py#L36), [:106](historical_sources/species_evidence.py#L106), and [build_queries at :113](historical_sources/species_evidence.py#L113). It accepts supplied KEGG compound identities but does not look up ChEBI-to-KEGG mappings or ChEBI names. Its participant traversal uses reactants/products, excluding modifiers (:121–135).",
        "The matching adaptation recomputes full-catalog retrieval with the selected model: [retrieval.py:20](historical_sources/retrieval.py#L20), [document template at :46](historical_sources/retrieval.py#L46), [BM25 at :60](historical_sources/retrieval.py#L60), [fusion at :85](historical_sources/retrieval.py#L85), and [encoding/retrieval at :188](historical_sources/retrieval.py#L188). Historical RRF completion and top-100 inputs are specified in [phase3b_release.py:139](../../scripts/phase3b_release.py#L139).",
        "Canonical label and mapping resources already existed ([database_search.py:100](../../../core/database_search.py#L100), [:262](../../../core/database_search.py#L262)), but the retrieval-query builders do not invoke them. Their existence in other workflows is not evidence that Phase 3C retrieval performed those lookups.",
    ]
    # Relative links above start at the case-study directory: two parents reach benchmark.
    readme = ["# May–Sershen controlled reaction retrieval ablation", "", "## Result", "",
        f"The original RRF baseline reproduced at 6/15 reference-positive reaction rows (40% Recall@10). All 22 query strings, all 22 fused top-ten lists, and the archived component ranks for all 220 evidence records {'matched exactly' if baseline['fused_top10_all_exact'] and baseline['archived_component_ranks_all_exact'] else 'did not all match; inspect baseline_reproduction.json'}. All 13 distinct expected reference IDs exist in the frozen 12,312-reaction catalog.", "",
        f"Best RRF Recall@10 was {percentage(best_value)}, achieved by {', '.join(best)}. These are exploratory results for one model, not an estimate of generalization. Fifteen positive rows represent thirteen distinct reference reaction IDs: v3/v4 and v10/v11 repeat chemistry.", "",
        "A adds canonical ChEBI labels; B adds exact ChEBI-to-KEGG compound mappings; C adds original reaction-local EC numbers. No condition removes baseline information. No LLM calls, training, rule-based reaction matching, catalog/document changes, production-default changes, or frozen-benchmark edits were performed.", "",
        *rrf_table, "", "Full R@1/5/10/20/50, MRR, paired recoveries, and losses for each of the 24 condition/method pairs are in [metrics.csv](metrics.csv). Absolute R@10 changes use the same method's Baseline. Separate columns count recovery of the original nine RRF misses and loss of the original six RRF hits.", "",
        "## Answers to the experimental questions", "",
        "1. **Consistency with Phase 3C:** the May run used a later arbitrary-model API adaptation, with the same selected encoder, frozen KEGG catalog, templates, BM25 configuration and RRF. It was not the original frozen-validation replay implementation. The archive lacks a source commit; exact reproduction establishes behavioral compatibility with the pinned adapter, not proof of its original revision.",
        "2. **Why metadata was missing:** neither query builder automatically resolved ChEBI labels or ChEBI-to-KEGG mappings; KEGG compound support was for directly supplied evidence. Modifiers and their EC-labelled species were omitted from query construction. The assets are available; missing lookups and modifier traversal explain the absent fields.",
        "3. **Which conditions improve:** every enrichment improves RRF R@10 over 40%; A reaches 86.7%, B and C 93.3%, and AB/AC/BC/ABC 100%. AC also places 13/15 references first and all 15 within rank 5 (MRR 0.9333). This is a descriptive comparison, not a tuned or confirmatory selection.",
        "4. **Recovery of original failures:** A recovers 7/9 (v3/v4 remain rank 30); B recovers 8/9 (v6 remains rank 27); C recovers 8/9 (v7 remains rank 15). Each two-factor condition and ABC recovers all nine with RRF.",
        "5. **Harm:** no enriched RRF condition loses an original RRF top-ten success. Against each component's own baseline, C and BC lose bi-encoder hits v1 and v19; AB, AC and ABC lose the bi-encoder hit v19. BM25 loses none of its two baseline hits, although A and AC fail to retrieve v16, which was an original RRF hit. These distinctions are included in paired metrics.",
        "6. **Source of improvement:** canonical names improve the bi-encoder from 8/15 to 15/15, and BM25 from 2/15 to 12/15. Compound IDs and EC context mostly benefit BM25 (both 14/15 individually); the bi-encoder reaches 9/15 with B and falls to 6/15 with C or BC. RRF can combine useful signals (AC reaches 15/15 when neither component does), but can suppress dense hits: v7 and v13 were dense top-ten baseline hits lost by baseline RRF; v3/v4 are dense rank 2 with A but fused rank 30.",
        "7. **Remaining failures:** none of the original positive rows remains outside the RRF top ten under AB, AC, BC or ABC. Reference ambiguity, missing exact mappings for GLX/SUCC, incomplete reaction chemistry and truncation remain limitations. Recovering a reviewed ID does not validate enzyme mechanism or final LLM selection. A/B/C still have the failures listed above; error_analysis.md contains the evidence.",
        "8. **Subsequent benchmark candidates:** nominate canonical-name enrichment for the dense retriever; exact compound-ID and reaction-local EC enrichment for BM25; and AB/AC fusion representations with paired loss and truncation checks. AC merits evaluation because it reaches 15/15 without truncation here. Test separately versioned representations on Phase 3 before changing defaults; preserve the frozen benchmark and do not infer generalizable gains from this model.", "",
        "## Implementation provenance", "", *[x + "\n" for x in sources],
        "The supplied May–Sershen run did not record its source-code commit. Therefore the exact original revision cannot be established. Its configuration and asset hashes identify the later public adapter family, and the pinned pre-Phase-4 adapter reproduces the archived queries and rankings. The historical Phase 3C and retrieval scripts in this checkout are byte-identical to commits `a45158c` and `0b73760`, respectively (`git diff` verified). No Phase 4 or Phase 5 code is imported.", "",
        "The selected encoder is the fine-tuned epoch-1 BAAI/bge-small-en-v1.5 checkpoint, initialized at revision `5e62ea33e012fda8c02802b906664c915ebd1bb1`; original checkpoint SHA-256 `8773b04f09916889b74c956e708044fe2c653fa764fe73c422ecc376ecae81c1`. Archive SHA-256 `3412a3fa546347d8209ab62ca7ef55fb490e148b5f90c25cf33616328a0d0f53`; catalog SHA-256 `00acb4de1bbfb1ddae0298a09d218f93eb22241844179439ff34a2912fba046c`. Full asset hashes, inference metadata, code commits, and environment are in [provenance.json](provenance.json).", "",
        "Fixed settings: CPU float32; CLS pooling and L2 normalization; maximum 256 WordPiece tokens; unchanged Definition/Names/Equation/Enzyme/Class/Brite documents with reaction IDs redacted; biochemical-regex-v1 BM25 tokenizer, k1=1.2, b=0.75; equal-weight RRF, k=60, one-indexed component top-100 ranks, ascending KEGG-ID tie breaks. MRR uses full-catalog ranks. As in historical RRF, IDs outside both top-100 inputs occupy an arbitrary ID-sorted zero-score tail; those reference ranks are explicitly flagged and must not be read as semantic ordering.", "",
        "## Why the metadata was absent", "",
        "Canonical names were not automatically resolved in either historical query path. This SBML has no species names, so IDs such as ICIT were retained even though the species table also contained chemical labels. KEGG compound evidence was supported when supplied directly, but neither path automatically mapped a ChEBI identity into KEGG compound evidence. This case supplied ChEBI-only annotations, so its baseline contained no KEGG compound IDs. Enzyme EC numbers remained in SBML modifier IDs, but modifiers were not traversed by the query builder. These are implementation choices, not missing catalog/checkpoint assets.", "",
        "The assessment SBML and reviewed species table were reconstructed from the original archive. NAD is the reviewed NAD+ identity; phosphate remains withheld, and Biomass/Degrade remain unannotated. All twenty accepted identities resolve to canonical names. Eighteen have one-to-one exact compound mappings; GLX/CHEBI:36655 and SUCC/CHEBI:30031 have none in the supplied mapping. There are no one-to-many mappings among these inputs; the script preserves all alternatives if encountered. No hierarchy/protonation expansion or reference-guided identity repair is used. Both resource hashes are recorded; the archive did not record the original ChEBI-resource versions, so those enrichment resource versions are current local snapshots, not claimed historical assets.", "",
        "ECs are parsed solely from reaction-associated enzyme variables and verified against the original SBML's reactants. Original obsolete EC numbers are retained, including 1.3.99.1, 1.6.5.3 and 3.6.3.14; corrected ECs in the review are evaluation commentary only. Some enzymes are also associated with artificial half-reactions/sinks, so an EC is contextual evidence, not proof of exact chemical identity or a hard filter.", "",
        "## Truncation and interpretation", "",
        f"AB truncates {len(truncation['AB'])}/22 queries and ABC truncates {len(truncation['ABC'])}/22; other conditions do not truncate. Enrichment is appended in fixed A, B, C order, so late metadata can be removed by the historical 256-token limit. The longest input is {max(x['wordpiece_tokens_including_special'] for x in queries)} tokens. [queries.jsonl](queries.jsonl) records untruncated lengths, retained lengths, original and enriched strings, additions and local enzyme provenance; [truncation_summary.json](truncation_summary.json) lists affected reactions. This is a representation ablation, not a claim that all metadata survives tokenization or that more metadata must improve retrieval.", "",
        "Seven no-accepted-match reactions remain in all ranking outputs, without being counted as false annotations. Retrieval does not choose a final annotation. Simplified/cofactor-omitting equations and the equation-level NADH oxidase reference remain review limitations; see [reference_chemistry_review.csv](reference_chemistry_review.csv). Original reference IDs and acceptance criteria are preserved throughout.", "",
        "## Reproduce", "", "From repository root, with Python 3.12 and the packages/versions in provenance.json:", "", "```powershell", "python benchmark/case_studies/may_sershen_retrieval_ablation/run_experiment.py --threads 8 --batch-size 32", "python benchmark/case_studies/may_sershen_retrieval_ablation/report_results.py", "python benchmark/case_studies/may_sershen_retrieval_ablation/plot_results.py", "powershell.exe -NoProfile -ExecutionPolicy Bypass -File benchmark/case_studies/may_sershen_retrieval_ablation/render_figures.ps1", "python -m pytest benchmark/case_studies/may_sershen_retrieval_ablation/test_experiment.py -q -p no:cacheprovider", "```", "",
        "The scripts require local assets named in provenance.json; transformer loading is offline-only. The adapter snapshots are exported from the pinned Git commit and checked against the selected inference archive manifest. `_cache/` contains the extracted model, document embeddings and complete label-free catalog permutations; these are ignored by Git. Compressed-source inputs are copied into `inputs/` for audit. Queries and label-free rankings are frozen before the reference reaction CSV is opened for evaluation. No commits or pushes were performed.", "",
        "## Outputs", "", "- [error_analysis.md](error_analysis.md): all nine original failures, paired ranks and supported explanations.", "- [reference_rank_matrix.csv](reference_rank_matrix.csv): all 15 positive rows, 24 method/condition ranks.", "- [species_enrichment.csv](species_enrichment.csv), [queries.jsonl](queries.jsonl), [rankings.jsonl](rankings.jsonl), [reaction_level_results.csv](reaction_level_results.csv): exact inputs, top-100 outputs, full-catalog reference ranks and qualitative comments.", "- [figures/recall_at_10.png](figures/recall_at_10.png) and [figures/reference_rank_heatmap.png](figures/reference_rank_heatmap.png), with editable SVG vector masters for publication. Figures use Python's standard library and Windows System.Drawing, with no plotting-package dependency.", ""]
    (HERE / "README.md").write_text("\n".join(readme), encoding="utf-8")
    analysis = ["# Reaction-level error analysis", "", "All expected references are present in the frozen catalog. Absence from the top ten is a ranking failure, not a catalog absence. The nine original missed rows represent seven distinct chemical reference IDs. Explanations below use controlled query interventions; residual chemical incompleteness is observed from reference definitions after retrieval and is not automatically proven to cause a remaining ranking failure.", "", "## Paired outcomes", "", *rrf_table, ""]
    for rid in original_misses:
        row = by_key[rid, "Baseline", "rrf"]
        analysis += [f"## {rid}: {row['reaction_equation']} → {row['expected_kegg_ids']}", "", "| Method | " + " | ".join(CONDITIONS) + " |", "|---|" + "---:|" * len(CONDITIONS)]
        for method in METHODS:
            analysis.append("| " + method + " | " + " | ".join(str(rank(rid, c, method)) if rank(rid, c, method) else "absent" for c in CONDITIONS) + " |")
        independent = [c for c in ("A", "B", "C") if hit(rid, c, "rrf")]
        combinations = [c for c in ("AB", "AC", "BC", "ABC") if hit(rid, c, "rrf")]
        baseline_component_hits = [m for m in ("bm25", "biencoder") if hit(rid, "Baseline", m)]
        analysis += ["", f"RRF enters the top ten with single enrichments: {', '.join(independent) or 'none'}; combined enrichments: {', '.join(combinations) or 'none'}."]
        if baseline_component_hits:
            analysis.append(f"Baseline {', '.join(baseline_component_hits)} already retrieved the reference in its top ten, while RRF did not: direct evidence of fusion suppressing a component hit.")
        else:
            analysis.append("Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.")
        explanation = {"A": "missing canonical-name lexical/semantic context", "B": "missing supported compound identifiers", "C": "missing reaction-local enzyme context"}
        if independent:
            analysis.append("The single-factor recoveries support contributions from " + "; ".join(explanation[c] for c in independent) + ". They do not establish a unique biological cause or generalize beyond this query representation.")
        elif combinations:
            analysis.append("Recovery requires a combined representation in RRF here; attribution to one absent field alone is not experimentally supported.")
        else:
            analysis.append("None of the tested RRF enrichments recovers this row at top ten. Incompleteness, tokenization and semantic mismatch remain hypotheses unless component comparisons below isolate a concrete ranking effect.")
        fusion_losses = [c for c in CONDITIONS if not hit(rid, c, "rrf") and any(hit(rid, c, m) for m in ("bm25", "biencoder"))]
        if fusion_losses:
            analysis.append("At least one component has a top-ten hit that RRF suppresses under: " + ", ".join(fusion_losses) + ".")
        analysis += [f"Reference participants omitted by model: {CHEMISTRY[rid][0]}. {CHEMISTRY[rid][1]}", "", f"Catalog definition: `{row['reference_definition']}`.", "", f"Original query:\n\n```text\n{row['original_query']}\n```", "", "Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.", ""]
    analysis += ["## Previously successful retrievals", "", "| Condition | Lost original RRF hits | Recovered original misses |", "|---|---|---|"]
    for c in CONDITIONS:
        lost = [rid for rid in sorted(original_hits, key=lambda x: int(x[1:])) if not hit(rid, c, "rrf")]
        recovered = [rid for rid in original_misses if hit(rid, c, "rrf")]
        analysis.append(f"| {c} | {', '.join(lost) or 'none'} | {', '.join(recovered) or 'none'} |")
    analysis += ["", "## What to evaluate next", "", "Use these case-study outcomes to nominate query representations for a separately versioned Phase 3 evaluation, preserving the existing frozen benchmark. Compare component retrievers and RRF, including paired losses, rather than promoting the best case-study condition into production. Evaluate provenance-preserving canonical names and exact compound mapping, explicit reaction-local EC context, and metadata placement under the existing token limit as distinct hypotheses. Do not tune the case study repeatedly and treat its best result as confirmatory evidence. Missing mapping coverage and enzyme-versus-equation reference ambiguity need independent review.", ""]
    (HERE / "error_analysis.md").write_text("\n".join(analysis), encoding="utf-8")
    # Verify snapshots and record report/plot/test source hashes separately from run provenance.
    scripts = [HERE / name for name in ("run_experiment.py", "report_results.py", "plot_results.py", "render_figures.ps1", "test_experiment.py")]
    write_json(HERE / "report_provenance.json", {"scripts": [{"path": x.name, "sha256": hashlib.sha256(x.read_bytes()).hexdigest()} for x in scripts],
        "post_retrieval_chemistry_review": True, "reaction_references_never_used_to_construct_queries": True})
    print("Reports generated; best RRF:", best, percentage(best_value))


if __name__ == "__main__":
    main()
