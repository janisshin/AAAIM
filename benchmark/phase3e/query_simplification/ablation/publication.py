"""Build tables, interpretation, and publication figures from frozen scores."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARMS = ("A0", "A1", "A2", "A3")
COLORS = ("#26456E", "#54A2A0", "#D48B35", "#A95574")


def markdown(out, name, content):
    (out / name).write_text(content.strip() + "\n", encoding="utf-8")


def figures(out, diagnostic, micro, delta):
    root = out / "figures"
    root.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})

    def finish(fig, name):
        for suffix in ("pdf", "png"):
            fig.savefig(root / f"{name}.{suffix}", bbox_inches="tight", dpi=300, facecolor="white")
        plt.close(fig)

    x = np.arange(3)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True, layout="constrained")
    for ax, method, title in zip(axes, ("bm25", "dense", "rrf"), ("BM25", "Dense", "RRF")):
        for i, arm in enumerate(ARMS):
            row = micro.loc[arm, method]
            ax.bar(x + (i - 1.5) * .19, [row[f"recall_at_{n}"] * 100 for n in (1, 5, 10)],
                   width=.18, color=COLORS[i], label=arm)
        ax.set(title=title, xticks=x, xticklabels=["@1", "@5", "@10"], ylim=(0, 105), xlabel="Recall depth")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reaction-micro recall (%)")
    axes[-1].legend(frameon=False, ncols=2, loc="lower right")
    finish(fig, "recall")

    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    for label, col, color in (("Q2", "original_tokens", COLORS[0]), ("Q2 without ChEBI", "modified_tokens", COLORS[2])):
        xy = np.sort(diagnostic[col])
        ax.step(xy, (np.arange(len(xy)) + 1) / len(xy) * 100, where="post", label=label, color=color, lw=2)
    ax.axvline(256, color="#606060", ls="--", label="256-token limit")
    ax.set(xlabel="Tokens before truncation, including special tokens", ylabel="Cumulative share of queries (%)",
           xscale="log", ylim=(0, 101))
    ax.legend(frameon=False, loc="lower right")
    finish(fig, "token_lengths")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for i, side in enumerate(("original", "modified")):
        y = np.array([diagnostic[f"canonical_{s}_{side}"].sum() for s in ("full", "partial", "lost")])
        bottom = 0
        for state, count, color in zip(("Fully retained", "Partially retained", "Truncated"), y, COLORS):
            axes[0].bar(i, count, bottom=bottom, width=.58, color=color, label=state if not i else None)
            bottom += count
        count = int(diagnostic[f"{side}_truncated"].sum())
        bar = axes[1].bar(i, 100 * count / len(diagnostic), width=.58, color=COLORS[i * 2])
        axes[1].bar_label(bar, labels=[f"{count}/{len(diagnostic)}"], padding=4)
    for ax in axes:
        ax.set(xticks=[0, 1], xticklabels=["Q2", "Q2 without ChEBI"])
    axes[0].set_ylabel("Canonical-name entries")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncols=1)
    axes[1].set(ylabel="Queries over 256 tokens (%)", ylim=(0, 55))
    finish(fig, "information_retention")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.25), sharey=True, layout="constrained")
    maximum = max(int(delta.recovered.max()), int(delta.lost.max()), 1)
    for ax, method, label in zip(axes, ("bm25", "dense", "rrf"), ("BM25", "Dense", "RRF")):
        subset = delta.xs(method, level="method").loc[list(ARMS[1:])]
        gain = ax.bar(x - .18, subset.recovered, .34, label="Recovered", color=COLORS[1])
        loss = ax.bar(x + .18, -subset.lost, .34, label="Lost", color=COLORS[3])
        ax.bar_label(gain, padding=3)
        ax.bar_label(loss, padding=3, labels=[str(i) if i else "" for i in subset.lost])
        ax.axhline(0, color="#555555", lw=.8)
        ax.set(title=label, xticks=x, xticklabels=list(ARMS[1:]), ylim=(-maximum - 5, maximum + 5))
    axes[0].set_ylabel("Validation reactions vs. A0")
    axes[-1].legend(frameon=False, loc="upper right")
    finish(fig, "paired_top10_transitions")


def publish(out, queries, diagnostic, metrics, pairs, regression, case, lexical, comparator):
    micro = metrics[metrics.aggregation == "reaction_micro"].set_index(["configuration", "method"])
    delta = pairs[(pairs.metric == "recall_at_10") & (pairs.aggregation == "reaction_micro")].set_index(
        ["configuration", "method"])
    figures(out, diagnostic, micro, delta)
    stats = diagnostic[["original_tokens", "modified_tokens", "tokens_saved"]].describe(
        percentiles=[.05, .25, .5, .75, .9, .95, .99]).T
    stats.to_csv(out / "token_length_summary.csv", lineterminator="\n")
    counts = {side: {f"{kind}_{state}": int(diagnostic[f"{kind}_{state}_{side}"].sum())
                    for kind in ("canonical", "name", "species", "KEGG-compound", "equation", "role", "stoich", "participants")
                    for state in ("full", "partial", "lost")} for side in ("original", "modified")}
    pd.DataFrame(counts).rename_axis("field_state").to_csv(out / "field_retention_summary.csv", lineterminator="\n")
    n = len(diagnostic)
    old_truncated, new_truncated = (int(diagnostic[f"{side}_truncated"].sum()) for side in ("original", "modified"))
    canonical_a, canonical_b = (counts[side]["canonical_full"] for side in ("original", "modified"))
    canonical_total = sum(counts["original"][f"canonical_{s}"] for s in ("full", "partial", "lost"))
    markdown(out, "tokenization_summary.md", f"""# Dense tokenization and field retention

The deployed tokenizer added its normal special tokens. Q2 averaged {stats.loc['original_tokens', 'mean']:.1f} tokens
(median {stats.loc['original_tokens', '50%']:.0f}, P95 {stats.loc['original_tokens', '95%']:.0f}).
Identifier-free Q2 averaged {stats.loc['modified_tokens', 'mean']:.1f} tokens
(median {stats.loc['modified_tokens', '50%']:.0f}, P95 {stats.loc['modified_tokens', '95%']:.0f}).
Mean savings were {stats.loc['tokens_saved', 'mean']:.1f} tokens per validation reaction.

Queries above 256 tokens fell from {old_truncated}/{n} ({old_truncated/n:.1%}) to {new_truncated}/{n}
({new_truncated/n:.1%}). Removal brought {int(diagnostic.truncation_eliminated.sum())} queries within budget.

Fully visible canonical names rose from {canonical_a}/{canonical_total} to {canonical_b}/{canonical_total}.
Partial visibility changed from {counts['original']['canonical_partial']} to {counts['modified']['canonical_partial']}.
Completely truncated entries changed from {counts['original']['canonical_lost']} to {counts['modified']['canonical_lost']}.

Character spans use the archived Phase 3D representation and are translated through the exact removed character positions.
A field is full when all intersecting content-token offsets survive truncation, partial when some survive, and lost when none survive.
Repeated spans for a participant field follow the archived field grouping. Original participant names, species identifiers, KEGG
compound identifiers, equations, participant terms and coefficients are tabulated in field_retention_summary.csv.
Token length and savings percentiles are in token_length_summary.csv. The row-level source is tokenization_diagnostics.csv.
""")
    lines = ["# Serialized query examples", "", "The examples are the three largest observed validation token savings."]
    for i in diagnostic.sort_values(["tokens_saved", "original_tokens"], ascending=False).head(3).index:
        item = queries[i]
        lines.extend(["", f"## {item['model_id']} / {item['reaction_id']}", "",
                      f"Q2 went from {diagnostic.loc[i, 'original_tokens']} to {diagnostic.loc[i, 'modified_tokens']} tokens.",
                      "", "Original P1 and identifier-free P1", "", *[
                          "    " + line for field in ("P1", "P1_no_chebi") for line in [*item[field].splitlines(), ""]],
                      "Original Q2 and identifier-free Q2", "", *[
                          "    " + line for field in ("Q2", "Q2_no_chebi") for line in [*item[field].splitlines(), ""]]])
    markdown(out, "query_examples.md", "\n".join(lines))
    cluster = pairs[(pairs.metric == "recall_at_10") & (pairs.aggregation == "cluster_macro")].set_index(
        ["configuration", "method"])
    fmt = lambda value: f"{100 * value:+.2f} pp"
    summary = []
    for arm in ARMS:
        summary.append("| " + arm + " | " + " | ".join(str(int(micro.loc[arm, m].hits_at_10))
                       for m in ("bm25", "dense", "rrf")) + f" | {metrics.loc[(metrics.configuration == arm) & (metrics.method == 'rrf') & (metrics.aggregation == 'cluster_macro'), 'recall_at_10'].iloc[0]:.2%} |")
    may = pd.read_csv(out / "may_sershen_metrics.csv")
    may = may[(may.method == "rrf") & (may.aggregation == "reaction_micro")]
    may_rows = "\n".join(f"| {r.configuration} | {r.hits_at_1}/15 | {r.hits_at_5}/15 | {r.hits_at_10}/15 |"
                         for r in may.itertuples())
    unmatched = case[case.cohort == "reviewed_no_match"].groupby("configuration").apply(
        lambda f: int((f.rrf_before_top10 != f.rrf_after_top10).sum()), include_groups=False)
    markdown(out, "README.md", f"""# Phase 3E.1 ChEBI identifier removal

This development ablation applies P1 and Q2 from Phase 3D.8 before optionally removing serialized ChEBI accessions.
A0 uses both originals, A1 removes accessions from P1, A2 removes them from Q2, and A3 removes them from both.

| Configuration | BM25 R@10 / 969 | Dense R@10 / 969 | RRF R@10 / 969 | RRF cluster-macro R@10 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(summary)}

The validation population includes ten reactions without an accepted catalog reference. This partition was used for prior
method development and checkpoint selection. May–Sershen is a reviewed development case study.

| Configuration | May RRF @1 | May RRF @5 | May RRF @10 |
| --- | ---: | ---: | ---: |
{may_rows}

For the seven reviewed no-match reactions, the number of changed ordered RRF Top-10 lists was
{', '.join(f'{arm} {v}/7' for arm, v in unmatched.items())} versus A0. These rows describe candidate behavior.

Run both commands from the original checkout using its existing AAAIM environment. Replace WORKTREE_PATH with the
Phase 3E worktree path and ARCHIVE_PATH with the archive directory containing artifact_manifest.csv.

    & .\\aaaim\\Scripts\\python.exe WORKTREE_PATH/benchmark/phase3e/query_simplification/ablation/run_ablation.py . ARCHIVE_PATH
    & .\\aaaim\\Scripts\\python.exe WORKTREE_PATH/benchmark/phase3e/query_simplification/ablation/report_ablation.py . ARCHIVE_PATH

The ranking script reproduces A0 and freezes its artifacts before scoring the baseline gate. The reporting script verifies
the four-configuration freeze before joining labels. All accepted references count, with the first valid rank used for
reaction-level metrics. The reaction regressions record per-reference Top-10 transitions. Reference ranks and candidate
ordering are recoverable from the archives. In rankings.npz, alias_names and alias_targets resolve identical arrays
to shared storage. Full-depth RRF MRR includes the deterministic zero-score tail.

The figure sources are validation_metrics.csv, tokenization_diagnostics.csv, field_retention_summary.csv and
paired_comparisons.csv. Bootstrap intervals use paired draws of whole validation clusters and 10,000 resamples with seed 37.
""")
    fused_reg = regression[(regression.method == "rrf") & (regression.population == "validation")]
    detail = []
    for arm in ARMS[1:]:
        row = delta.loc[arm, "rrf"]
        c = cluster.loc[arm, "rrf"]
        subset = fused_reg[fused_reg.configuration == arm]
        model_counts = subset.model_id.value_counts().to_dict()
        cluster_counts = subset.cluster_id.value_counts().to_dict()
        ref_changes = subset.groupby("transition").size().to_dict()
        detail.append(f"- {arm} recovered {int(row.recovered)} and lost {int(row.lost)} reaction-level RRF Top-10 hits. "
                      f"Cluster-macro change was {fmt(c.delta)} ({fmt(c.ci_lower)} to {fmt(c.ci_upper)}), with "
                      f"{int(c.clusters_better)} clusters up and {int(c.clusters_worse)} down. "
                      f"Individual reference transitions by direction were {ref_changes}, by model were {model_counts}, "
                      f"and by cluster were {cluster_counts}.")
    focal = []
    for loss in fused_reg[(fused_reg.configuration == "A2") & (fused_reg.transition == "lost")].itertuples():
        focal.append(f"- {loss.model_id} / {loss.reaction_id} ({loss.reference}) stayed at BM25 rank "
                     f"{loss.bm25_before_rank:.0f}. Dense rank moved from {loss.dense_before_rank:.0f} to "
                     f"{loss.dense_after_rank:.0f}, crossing the depth-100 fusion cutoff. Fused rank moved from "
                     f"{loss.rrf_before_rank:.0f} to {loss.rrf_after_rank:.0f}. The query already fit the budget "
                     f"and shortened from {loss.original_tokens} to {loss.modified_tokens} tokens.")
    markdown(out, "error_analysis.md", f"""# Paired error analysis

{chr(10).join(detail)}

{chr(10).join(focal)}

Reaction-level recovery requires going from no accepted Top-10 hit to at least one. Per-reference transitions can
occur with an unchanged reaction-level hit. The regression table records both component reference ranks and the affected
accepted reference rank. Preserved EC, accession counts, truncation and canonical-name visibility are adjacent columns.
Changes in visibility or component positions can suggest mechanisms, but the ablation cannot assign a rank shift to one token.

The stratified table reports identifier presence, original truncation, elimination of truncation, available canonical
names, eligible EC and reaction size measured as equation terms. Model and cluster tables report their actual
denominators. May–Sershen includes the seven reviewed no-match reactions with candidate lists and identifies their cohort.
""")
    a2m, a2c = delta.loc["A2", "rrf"], cluster.loc["A2", "rrf"]
    dense = delta.loc["A2", "dense"]
    lexical_choice = "P1 without ChEBI" if not lexical["changed_score_queries"] else "original P1"
    markdown(out, "method_recommendation.md", f"""# Recommendation

Use {lexical_choice} as the shared lexical arm in Phase 3E.2. The BM25 audit found
{lexical['indexed_accessions']} indexed accessions, {lexical['changed_score_queries']} queries with score changes and
{lexical['changed_top10_queries']} with Top-10 order changes after removal.

Identifier-free Q2 yielded {old_truncated - new_truncated} fewer truncated validation queries and
{canonical_b - canonical_a} additional fully visible canonical names. With the existing encoder, dense Recall@10
changed by {fmt(dense.delta)} (paired 95% interval {fmt(dense.ci_lower)} to {fmt(dense.ci_upper)}).
Fused Recall@10 changed by {fmt(a2m.delta)} reaction-micro and {fmt(a2c.delta)} cluster-macro. The corresponding
95% intervals were {fmt(a2m.ci_lower)} to {fmt(a2m.ci_upper)} and {fmt(a2c.ci_lower)} to {fmt(a2c.ci_upper)}.
Cluster-macro recall improved in {int(a2c.clusters_better)} clusters and fell in {int(a2c.clusters_worse)}.
The per-reference losses in reaction_regressions.csv are the prespecified regression cases to carry into Phase 3E.2.
Keep production P1/Q2 pending that review.

## Proposed matched Phase 3E.2 protocol

Start the original-Q2 and identifier-free-Q2 arms from the same pinned BGE-small-en-v1.5 initialization.
Use the frozen 3,466 catalog-positive training pairs from 3,497 training reactions, identical example order and
negative draws (two BM25 hard and one random). Match Phase 3D.7c with physical batch 4, accumulation 2, learning
rate 2e-5, seed 20260909, temperature .02, clipping 1.0, 131 warmup steps and 434 optimizer steps per epoch for three
epochs. Keep the 256-token limit and the archived mixed-precision training configuration. Generate matching document
embeddings per checkpoint and compare all epochs including epoch 0. Reuse the same lexical query, catalog,
RRF and frozen validation selection hierarchy. Freeze rankings before scoring. Retain A0 and the Phase 3E.1
identifier-free arm as off-the-shelf comparators.

The archived {comparator['selected']['configuration']} passed a SHA-256 check, strict model-state load and local
tokenizer forward pass. Its checkpoint-matched document matrix also passed checksum, shape and finite-value checks.
Re-score the comparator with the shared lexical variant and matched evaluation settings as needed.
""")

