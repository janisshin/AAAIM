"""Create editable SVG and PNG outputs from the frozen validation CSVs."""
from pathlib import Path
import argparse
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = ["#215b73", "#4c968e", "#be774a", "#6970a1"]


def main(plot_libs):
    if plot_libs:
        sys.path.append(str(plot_libs))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        for suffix in ("png", "svg"):
            dst = folder / f"{name}.{suffix}"
            fig.savefig(dst, dpi=170, bbox_inches="tight", facecolor="white")
            if suffix == "svg":
                text = dst.read_text(encoding="utf-8")
                dst.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n",
                               encoding="utf-8", newline="\n")
        plt.close(fig)

    audit = pd.read_csv(HERE / "truncation_audit.csv")
    validation = audit.query("split == 'validation'")
    enriched = validation[validation.canonical_entries > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, cohort, name in zip(axes, (validation, enriched), ("All validation reactions", "New canonical names")):
        for (mode, frame), color in zip(cohort.groupby("mode"), COLORS):
            ax.hist(frame.untruncated_tokens, bins=30, histtype="step", label=mode, color=color, linewidth=1.3)
        ax.axvline(256, linestyle="--", color="#323746")
        ax.set(title=name, xlabel="Untruncated tokens", ylabel="Reactions", yscale="log")
        ax.legend()
    save(fig, "token_lengths")

    fig, ax = plt.subplots(figsize=(7.1, 4))
    frame = pd.concat([validation.groupby("mode").truncated.mean().rename("All validation"),
                       enriched.groupby("mode").truncated.mean().rename("New canonical names")], axis=1)
    frame.mul(100).plot.bar(rot=0, ax=ax, color=COLORS[:2])
    ax.set(title="Truncation at the 256-token encoder limit", xlabel="Dense representation", ylabel="Reactions (%)")
    save(fig, "truncation_frequency")

    fig, ax = plt.subplots(figsize=(7.1, 4))
    names = enriched.query("mode != 'Q0'").groupby("mode")[["canonical_full", "canonical_partial", "canonical_lost"]].sum()
    names.div(names.sum(axis=1), axis=0).mul(100).plot.bar(rot=0, stacked=True, color=COLORS[:3], ax=ax)
    ax.set(title="Canonical-name entries reaching the encoder", xlabel="Dense representation", ylabel="Entries (%)")
    ax.legend(["Fully retained", "Partially retained", "Omitted"], loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "canonical_retention")

    metrics = pd.read_csv(HERE / "metrics.csv")
    m = metrics.query("population == 'validation' and cohort == 'all' and aggregation == 'reaction_micro'")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained", sharey=True)
    for ax, (policy, frame) in zip(axes, m.groupby("policy")):
        values = frame.pivot(index="mode", columns="method", values="recall_at_10")
        values.mul(100).plot.bar(rot=0, ax=ax, color=COLORS[:2])
        ax.set(title=policy + " lexical regime", xlabel="Dense representation", ylabel="Recall@10 (%)", ylim=(0, 100))
    save(fig, "recall_at_10")

    paired = pd.read_csv(HERE / "paired_comparisons.csv")
    chosen = paired.query("population == 'validation' and cohort == 'all' and method == 'rrf' and base == 'Q1'")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained", sharey=True)
    for ax, (policy, frame) in zip(axes, chosen.groupby("policy")):
        ax.bar(frame["mode"], frame.recovered, color=COLORS[0], label="Recovered")
        ax.bar(frame["mode"], -frame.lost, color=COLORS[2], label="Lost")
        ax.axhline(0, color="#323746", linewidth=.75)
        ax.set(title=policy + " vs Q1", xlabel="Dense representation", ylabel="Validation reactions")
        ax.legend()
    save(fig, "recoveries_and_losses")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot-libs", type=Path)
    main(ap.parse_args().plot_libs)
