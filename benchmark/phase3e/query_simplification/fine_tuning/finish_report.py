"""Write the interpretation, restoration notes and proposed roadmap changes."""
import platform
import sys
from time import perf_counter

import pandas as pd

from train_identifier_free import ABLATION, CACHE, HERE
from run_ablation import TREE, read, retrieval, save
from report_ablation import md
from replay import git


def pp(number):
    return f"{100 * number:+.2f} pp"


def final_reports(primary, selection, metrics, pairs, errors, case, tokens, training, start):
    epoch = selection["selected_epoch"]
    headline = metrics[(metrics.method == "rrf") & (metrics.aggregation == "reaction_micro")].set_index("configuration")
    dense = metrics[(metrics.method == "dense") & (metrics.aggregation == "reaction_micro")].set_index("configuration")
    macro = metrics[(metrics.method == "rrf") & (metrics.aggregation == "cluster_macro")].set_index("configuration")
    may = case[(case.cohort == "reviewed_matches") & (case.method == "rrf")].groupby("configuration")[[
        "recall_at_1", "recall_at_5", "recall_at_10"]].sum()
    study_lines = []
    for arm in ("T0", "T1", "T2", "T3"):
        study_lines.append(f"| {arm} | {int(dense.loc[arm].hits_at_10)}/969 | {int(headline.loc[arm].hits_at_10)}/969 | "
                           f"{macro.loc[arm].recall_at_10:.2%} | {may.loc[arm].recall_at_1}/15 | {may.loc[arm].recall_at_10}/15 |")
    fut = pairs[(pairs.method == "rrf") & (pairs.metric == "recall_at_10")].set_index(
        ["policy", "before", "after", "aggregation"])
    comparison = []
    for before, after in (("T0", "T1"), ("T2", "T3"), ("T1", "T3"), ("T0", "T3")):
        a = fut.loc["P1", before, after, "reaction_micro"]
        b = fut.loc["P1", before, after, "cluster_macro"]
        c = fut.loc["P0", before, after, "cluster_macro"]
        comparison.append(f"- {before} → {after} recovered {int(a.recovered)} and lost {int(a.lost)} reaction-level fused "
                          f"Top-10 hits. Micro change {pp(a.delta)} (95% CI {pp(a.ci_lower)} to {pp(a.ci_upper)}). "
                          f"Cluster-macro change {pp(b.delta)} (95% CI {pp(b.ci_lower)} to {pp(b.ci_upper)}), "
                          f"with {int(b.clusters_better)} clusters up and {int(b.clusters_worse)} down. "
                          f"Under no-EC P0 the cluster-macro change was {pp(c.delta)}.")
    focal = errors[(errors.model_id == "BIOMD0000000211") & (errors.reaction_id == "vGPDH")]
    focus_lines = [f"- {r.before} → {r.after}, {r.reference}. BM25 {r.before_bm25_rank} → {r.after_bm25_rank}, "
                   f"dense {r.before_dense_rank} → {r.after_dense_rank}, RRF {r.before_rrf_rank} → {r.after_rrf_rank}."
                   for r in focal.itertuples()]
    concentration = []
    for (before, after, direction), group in errors[errors.transition != "unchanged"].groupby(
        ["before", "after", "transition"]):
        by_cluster = group.cluster_id.value_counts()
        by_model = group.model_id.value_counts()
        concentration.append(f"- {before} → {after}, {direction}. {len(group)} reference transitions across "
                             f"{len(by_model)} models and {len(by_cluster)} clusters. Largest contributing "
                             f"model {by_model.index[0]} ({by_model.iloc[0]}), cluster {by_cluster.index[0]} ({by_cluster.iloc[0]}).")
    md(HERE, "error_analysis.md", "# Paired error analysis\n\n" + "\n".join(comparison) +
       "\n\n## BIOMD0000000211 / vGPDH\n\n" + "\n".join(focus_lines) +
       "\n\nThe validation reaction had 179 original and 142 identifier-free tokens. Both fit the encoder budget. "
       "Component ranks show whether the reference entered the fusion window. A rank shift alone cannot identify "
       "which token or mechanistic feature changed its score.\n\n## Concentration by model and cluster\n\n" +
       "\n".join(concentration) +
       "\n\nReference transitions are counted per accepted identifier. A reaction-level hit can persist when one of its references moves out of the Top 10.")
    method_rows = []
    for before, after in (("T1", "T3"), ("T2", "T3"), ("T0", "T3")):
        dense_change = pairs[(pairs.policy == "P1") & (pairs.before == before) & (pairs.after == after) &
                             (pairs.method == "dense") & (pairs.metric == "recall_at_10") &
                             (pairs.aggregation == "reaction_micro")].iloc[0]
        method_rows.append(f"- {before} → {after} dense micro change {pp(dense_change.delta)} "
                           f"(95% CI {pp(dense_change.ci_lower)} to {pp(dense_change.ci_upper)}).")
    v = tokens[tokens.population == "validation"]
    t = tokens[tokens.population == "training"]
    before_after = fut.loc["P1", "T1", "T3", "cluster_macro"]
    no_ec = fut.loc["P0", "T1", "T3", "cluster_macro"]
    cluster_changes = pd.read_csv(HERE / "per_cluster_changes.csv")
    cluster_changes = cluster_changes[(cluster_changes.method == "rrf") &
                                      (cluster_changes.before == "T1") & (cluster_changes.after == "T3")]
    strongest = cluster_changes.loc[cluster_changes.delta_recall_at_10.idxmax()]
    ec_metrics = pd.read_csv(HERE / "ec_sensitivity_metrics.csv")
    p0 = ec_metrics[(ec_metrics.policy == "P0") & (ec_metrics.method == "rrf") &
                    (ec_metrics.aggregation == "reaction_micro")].set_index("configuration")
    p0_delta = fut.loc["P0", "T1", "T3", "reaction_micro"]
    recommendation = (
        "Retain the production Phase 3B weights. Carry identifier-free P1 and identifier-free Q2 (T1) into integration "
        "review, with the vGPDH regression explicit. Keep T3 epoch 1 as a research comparator. Its stronger Top-1 results "
        "and recovery of vGPDH warrant retaining it, while the concentration of its gains and the no-EC results "
        "weigh against replacing the checkpoint. Validation was reused for selection and May has 15 positives."
    )
    md(HERE, "method_recommendation.md", f"""# Checkpoint and representation recommendation

{recommendation}

T3 selected epoch {epoch} under the archived hierarchy. This is a selection within the new training arm.
T3 fused validation Recall@10 was {int(headline.loc['T3'].hits_at_10)}/969 with {macro.loc['T3'].recall_at_10:.2%}
cluster macro. Against the off-the-shelf identifier-free configuration T1, the cluster-macro change was
{pp(before_after.delta)} (95% CI {pp(before_after.ci_lower)} to {pp(before_after.ci_upper)}). Removing lexical
EC evidence gave a corresponding change of {pp(no_ec.delta)}. The largest P1 gain came from
{strongest.cluster_id}, where {int(strongest.recovered_top10)}/{int(strongest.n)} reactions recovered.
Fused Top-1 hits were {int(headline.loc['T3'].hits_at_1)} for T3, {int(headline.loc['T1'].hits_at_1)} for T1,
and {int(headline.loc['T2'].hits_at_1)} for T2. Without EC, T3 reached {int(p0.loc['T3'].hits_at_10)}/969
fused Top-10 hits, versus {int(p0.loc['T1'].hits_at_10)}/969 for T1 and {int(p0.loc['T2'].hits_at_10)}/969
for T2. The no-EC T3–T1 reaction-micro change was {pp(p0_delta.delta)}
(95% CI {pp(p0_delta.ci_lower)} to {pp(p0_delta.ci_upper)}).

{chr(10).join(comparison)}

{chr(10).join(method_rows)}

Identifier-free inference retained the Phase 3E.1 token savings. Identical T1 and T3 serialization and tokenizer
behavior yielded {int(v.modified_truncated.sum())}/969 truncated validation queries against
{int(v.original_truncated.sum())}/969 originally. The eligible training count was {int(t.modified_truncated.sum())}/3466
after removal. May–Sershen T3 achieved fused {may.loc['T3'].recall_at_1}/15 Recall@1 and
{may.loc['T3'].recall_at_10}/15 Recall@10. The seven no-match reactions supplied candidate-behavior evidence only.
""")
    md(HERE, "README.md", f"""# Phase 3E.2 matched identifier-free fine-tuning

| Arm | Dense R@10 | Fused R@10 | Fused cluster macro | May fused R@1 | May fused R@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(study_lines)}

T0 is production Phase 3B with original Q2. T1 is the same encoder with identifier-free Q2. T2 is the archived
Q2 epoch-2 comparator. T3 uses identifier-free Q2 for training and inference and selected epoch {epoch}.
All used Phase 3E.1's verified identifier-free P1 lexical orders. The no-EC sensitivity used P0 with mapped KEGG
compounds. Native May EC was reaction-local admissible evidence whose causal or biochemical provenance can be uncertain.
The sensitivity omits it. Validation has been used repeatedly for method development and checkpoint selection.
The ten validation reactions without a catalog-accepted reference remain in the denominator.
May was evaluated after T3 checkpoint selection. Retrieval is upstream of annotation selection.

## Reproduction and restoration

Run these commands from the original AAAIM checkout, replacing SCRIPT_DIR with the fine_tuning directory in the
isolated worktree. Use the existing archive and follow the companion Phase 3E.1 local artifact instructions.

    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/train_identifier_free.py . ../AAAIM-phase3d-archive --verify-only
    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/train_identifier_free.py . ../AAAIM-phase3d-archive
    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/rank_checkpoints.py . ../AAAIM-phase3d-archive validation
    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/score_checkpoints.py . select
    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/rank_checkpoints.py . ../AAAIM-phase3d-archive may
    & .\\aaaim\\Scripts\\python.exe SCRIPT_DIR/score_checkpoints.py . report

The ignored _artifacts directory holds checkpoints, matrices, raw frozen queries and rankings. To restore a
copy, preserve these relative paths and verify using Get-FileHash -Algorithm SHA256 and checkpoint_manifest.json,
ranking_freeze_validation.json and ranking_freeze_may.json. Matrix manifests bind the matching checkpoint,
tokenizer, catalog, normalization and inference settings. An RRF archive prefix stores 200 indices. Append its
catalog-ordered complement to recover the full order for MRR. Component arrays preserve the complete orders.

Bootstrap intervals used 10,000 paired cluster draws with seed 37. Micro resampling weights reactions, model macro
weights model means, and cluster macro weights cluster means equally. The archived comparator was scored from
verified CUDA float32 rankings. T0 and T1 reuse verified production CPU rankings. New T3 evaluation used CUDA
float32 with TF32 off, as recorded in Phase 3D.7c. Cross-backend comparisons can differ near numerical ties.

Figures are sourced by loss_curve_source.csv, checkpoint_metrics.csv, validation_metrics.csv,
paired_comparisons.csv and tokenization_diagnostics.csv.
""")
    md(HERE, "proposed_goals_update.md", f"""# Proposed goals.md updates

Under Phase 3E.1, mark the offline ablation complete. Record the verified A0 reproduction, identical BM25
scores and rankings, and the reduction from 421 to 41 truncated validation queries. Note that fused validation
Recall@10 changed from 950/969 to 949/969. Keep the published Phase 3E.1 branch artifacts as the source.

Under Phase 3E.2, mark the matched training and offline evaluation complete. Report T3 selected epoch {epoch},
validation fused Recall@10 {int(headline.loc['T3'].hits_at_10)}/969, cluster macro {macro.loc['T3'].recall_at_10:.2%},
and May–Sershen fused Recall@1 {may.loc['T3'].recall_at_1}/15 and Recall@10 {may.loc['T3'].recall_at_10}/15.
Record the recommended configuration and repeated validation use. Preserve the held-out seal.
Recommend retaining the production Phase 3B weights, with identifier-free P1 and identifier-free Q2 as the
integration candidate. Record the positive Top-1 results and the cluster concentration and no-EC sensitivity
that limit the case for replacing the checkpoint.

Set Phase 3E.3 selector evidence enrichment as the next experimental task after review. Keep live selection behind
its existing separate execution approval and budget.
""")
    runtime = read(HERE / "training_runtime.json")
    rank = {stage: read(CACHE / f"{stage}_ranking_runtime.json") for stage in ("validation", "may")}
    new = training[training.representation == "Q2 without ChEBI"]
    old = training[training.representation == "Q2"]
    seconds = new.training_seconds.sum()
    total_query = sum(row["query_seconds"] for stage in rank.values() for row in stage["new_checkpoints"])
    total_docs = sum(row["document_seconds"] for stage in rank.values() for row in stage["new_checkpoints"])
    md(HERE, "runtime_memory_report.md", f"""# Runtime and memory

T3 training epoch time totaled {seconds:.1f} s for 10,398 example exposures
({10398/seconds:.1f} examples/s). Archived Q2 recorded {old.training_seconds.sum():.1f} s
({10398/old.training_seconds.sum():.1f} examples/s). Peak allocated/reserved training VRAM was
{new.peak_allocated_vram_bytes.max()/2**30:.2f}/{new.peak_reserved_vram_bytes.max()/2**30:.2f} GiB for T3
and {old.peak_allocated_vram_bytes.max()/2**30:.2f}/{old.peak_reserved_vram_bytes.max()/2**30:.2f} GiB for Q2.

Validation ranking took {rank['validation']['seconds']:.1f} s and May ranking took {rank['may']['seconds']:.1f} s.
The new document encoding totaled {total_docs:.1f} s and query encoding totaled {total_query:.1f} s.
P0 lexical scoring took {sum(r['p0_bm25_seconds'] for r in rank.values()):.1f} s, with identical queries reused.
Analysis and publication took {perf_counter() - start:.1f} s. Component timings include actual synchronization.
The same GPU model and CUDA series were used. Concurrent workloads and installed library or driver versions
limit throughput comparisons. Four new checkpoint-specific document matrices were verified against their respective
weight digests and checked for finite unit-norm vectors.
""")
    save(HERE / "experiment_config.json", {"training_epochs": [0, 1, 2, 3], "selected_epoch": epoch,
         "arms": {"T0": "Phase 3B original Q2", "T1": "Phase 3B Q2 without ChEBI", "T2": "archived Q2 epoch 2",
                  "T3": "matched Q2 without ChEBI"},
         "retrieval": retrieval.CONFIG, "bootstrap": {"seed": 37, "draws": 10000, "unit": "cluster",
              "weighting": "resample cluster sums and denominators for micro, model sums and counts for model macro, "
                           "and cluster means for cluster macro"},
         "checkpoint_selection": selection["hierarchy"], "held_out_sealed": True})
    save(HERE / "provenance.json", {"phase3e1_commit": git(TREE, "HEAD"), "python": sys.version,
         "platform": platform.platform(), "provider_calls": 0, "held_out_payload_decoded": False,
         "validation_used_for_selection": True, "may_used_for_selection": False, "training_arms_run": 1,
         "files": {p.relative_to(HERE).as_posix(): retrieval.sha256(p) for p in
                   [*HERE.glob("*.*"), *(HERE / "figures").glob("*.*")] if p.name not in ("provenance.json", "ranking_freeze.json")}})

