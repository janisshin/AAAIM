"""Generate analysis and figures from Phase 3E.2's frozen inputs and scores."""
from bisect import bisect_left
from collections import Counter
from pathlib import Path
import platform
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_identifier_free import ABLATION, CACHE, HERE, RESEARCH
from run_ablation import TREE, get_key, jsonl, read, require, retrieval, save, without_chebi
from replay import git
from report_ablation import md, table, visible
from score_checkpoints import PRIMARY_PAIRS

ARMS = ["T0", "T1", "T2", "T3"]
COLORS = ["#26456E", "#54A2A0", "#D48B35", "#A95574"]
METHODS = ["bm25", "dense", "rrf"]


def token_report(primary):
    from transformers import AutoTokenizer

    local = primary / read(HERE / "training_config.json")["initialization"]["local_directory"]
    deployed = read(ABLATION / "resource_manifest.json")["encoder_path"]
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    prod = AutoTokenizer.from_pretrained(deployed, local_files_only=True)
    assert retrieval.sha256(local / "tokenizer.json") == retrieval.sha256(Path(deployed) / "tokenizer.json")
    representation = primary / RESEARCH
    require(representation / "representation.py", read(representation / "config.json")["frozen_inputs"]["representation.py"])
    sys.path.insert(0, str(representation))
    import representation as rep

    queries = {get_key(q): q for q in jsonl(CACHE / "training_queries.jsonl.gz")}
    original = {(get_key(r), r["mode"]): r["text"] for r in jsonl(representation / "queries.jsonl.gz")
                if r["split"] == "train" and get_key(r) in queries}
    fields = ("canonical", "name", "species", "KEGG-compound", "equation", "role", "stoich")
    rows = []
    for key, q in queries.items():
        q0 = original[key, "Q0"]
        q1 = original[key, "Q1"]
        pieces, canonical, _ = rep.serialize(q0, q1, lambda _: 0)
        piece = pieces[2]
        assert piece.text == q["Q2"]
        eq, _ = rep.fields(q0)
        spans = dict(piece.spans)
        if eq:
            offset = piece.text.index(eq)
            spans["equation:whole"] = [(offset, offset + len(eq))]
        short, kept = without_chebi(piece.text, return_positions=True)
        assert short == q["Q2_no_chebi"]
        new_spans = {field: [(bisect_left(kept, a), bisect_left(kept, b)) for a, b in offsets]
                     for field, offsets in spans.items() if not field.startswith("ChEBI:")}
        r = {k: q[k] for k in ("model_id", "reaction_id", "cluster_id")}
        for side, text, field_spans in (("original", piece.text, spans), ("modified", short, new_spans)):
            n, visible_fields = visible(tokenizer, text, field_spans, rep)
            r[f"{side}_tokens"] = n
            r[f"{side}_truncated"] = n > 256
            counts = Counter((k.split(":", 1)[0], state) for k, state in visible_fields.items())
            for field in fields:
                for state in ("full", "partial", "lost"):
                    r[f"{field}_{state}_{side}"] = counts[field, state]
        rows.append({**r, "population": "training", "tokens_saved": r["original_tokens"] - r["modified_tokens"]})
    source = pd.read_csv(ABLATION / "tokenization_diagnostics.csv")
    observed = source.set_index(["model_id", "reaction_id"])
    inference = list(jsonl(ABLATION / "queries.jsonl.gz"))
    for row in inference:
        text = row["Q2_no_chebi"]
        a = tokenizer(text, truncation=True, max_length=256, return_offsets_mapping=True, verbose=False)
        b = prod(text, truncation=True, max_length=256, return_offsets_mapping=True, verbose=False)
        assert dict(a) == dict(b)
        n = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
        assert n == observed.loc[get_key(row), "modified_tokens"]
    joined = pd.concat([pd.DataFrame(rows), source], ignore_index=True)
    table(HERE, "tokenization_diagnostics.csv", joined)
    stat = []
    for label, group in joined.groupby("population"):
        for side in ("original", "modified"):
            stat.append({"population": label, "representation": side, "queries": len(group),
                         "truncated": int(group[f"{side}_truncated"].sum()),
                         "mean_tokens": group[f"{side}_tokens"].mean(), "median_tokens": group[f"{side}_tokens"].median(),
                         **{f"p{p}_tokens": group[f"{side}_tokens"].quantile(p/100) for p in (5, 25, 75, 90, 95, 99)},
                         **{f"{field}_{state}": int(group[f"{field}_{state}_{side}"].sum())
                            for field in fields for state in ("full", "partial", "lost")}})
    stats = pd.DataFrame(stat)
    table(HERE, "tokenization_summary.csv", stats)
    split_summary = []
    for population, group in stats.groupby("population"):
        early = group[group.representation == "original"].iloc[0]
        late = group[group.representation == "modified"].iloc[0]
        split_summary.append(f"- {population} ({early.queries}): mean tokens {early.mean_tokens:.1f} → "
                             f"{late.mean_tokens:.1f}. Queries over 256 tokens {early.truncated} → {late.truncated}. "
                             f"Fully visible canonical names {early.canonical_full} → {late.canonical_full}.")
    md(HERE, "tokenization_summary.md", "# Tokenization and information retention\n\n" +
       "\n".join(split_summary) + "\n\nThe two inference tokenizers produced identical effective IDs, masks and "
       "character offsets on all 991 identifier-free queries. The archived span diagnostics classify fields "
       "by visibility of intersecting content offsets. The CSVs include names, species IDs, direct KEGG IDs, "
       "equations, participant terms and explicit coefficients.")
    examples = sorted(rows, key=lambda r: -r["tokens_saved"])[:3]
    lines = ["# Training query examples"]
    for row in examples:
        pair = queries[get_key(row)]
        lines += ["", f"## {row['model_id']} / {row['reaction_id']}", "",
                  f"Token count {row['original_tokens']} → {row['modified_tokens']}.", ""]
        for rep_name in ("Q2", "Q2_no_chebi"):
            lines += [rep_name, "", *("    " + s for s in pair[rep_name].splitlines()), ""]
    md(HERE, "training_query_examples.md", "\n".join(lines))
    return joined


def training_report(primary):
    runtime = read(HERE / "training_runtime.json")
    new = pd.DataFrame(runtime["epochs"])
    historical = pd.read_csv(primary / RESEARCH / "fine_tuning/training_metrics.csv").query("arm == 'Q2'").copy()
    historical["representation"] = "Q2"
    new["representation"] = "Q2 without ChEBI"
    train = pd.concat([historical, new], ignore_index=True)
    table(HERE, "training_curves.csv", train[["representation", "epoch", "mean_training_loss",
                                            "training_seconds", "peak_allocated_vram_bytes",
                                            "peak_reserved_vram_bytes", "optimizer_updates_epoch",
                                            "skipped_optimizer_updates"]])
    old_log = pd.read_csv(primary / RESEARCH / "fine_tuning/optimizer_updates.csv").query("arm == 'Q2'").copy()
    with (HERE / "training_log.jsonl").open(encoding="utf-8") as stream:
        import json
        new_log = pd.DataFrame(json.loads(line) for line in stream)
    old_log["representation"] = "Q2"
    new_log["representation"] = "Q2 without ChEBI"
    table(HERE, "loss_curve_source.csv", pd.concat([old_log, new_log], ignore_index=True).drop(columns="arm"))
    padded = [row.get("padded_tokens") for row in runtime["epochs"]]
    training_config = read(HERE / "training_config.json")
    md(HERE, "training_summary.md", f"""# Matched fine-tuning

The new arm started from the original BGE weights. The initial model-state hash matched the archived arm.
It used the same 3,466 ordered training examples across 21 clusters, including 65 multi-positive examples,
and all 10,398 original negative identities. The only changed model inputs were identifier-free Q2 texts.

Epoch losses were {', '.join(f'{x:.5f}' for x in new.mean_training_loss)}.
The run performed {new.optimizer_updates_epoch.sum()} optimizer updates with {new.skipped_optimizer_updates.sum()}
skips and finite logged losses. The padded token counts by epoch were {padded}.
The update log records learning rates, loss, gradient norm and skip status. The archived logs record loss
and update counts. They do not record padded token counts.

The experiment used {training_config['gpu']} with torch {training_config['torch']}, CUDA {training_config['cuda']},
FP16 training autocast and the historical GradScaler initial scale of 128. Both arms used the archived
optimizer and deterministic order. Runtime comparisons can reflect library, driver, and concurrent workload differences.
""")
    return train, old_log, new_log


def build_figures(stats, metrics, pairs, old_log, new_log):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)

    def finish(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for color, frame in zip((COLORS[0], COLORS[2]), (old_log, new_log)):
        ax.plot(frame.optimizer_step, frame.mean_loss.rolling(50, min_periods=5).mean(),
                label=frame.representation.iloc[0], color=color, lw=1.7)
    for boundary in (434, 868):
        ax.axvline(boundary, color="#adadad", linestyle="--", lw=.8)
    ax.set(xlabel="Optimizer step", ylabel="Mean loss (50-update rolling window)")
    ax.legend(frameon=False)
    finish(fig, "training_loss")

    history = pd.read_csv(HERE / "checkpoint_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), layout="constrained")
    for ax, method, weighting, title in zip(axes, ("dense", "rrf"), ("reaction_micro", "cluster_macro"),
                                            ("Dense reaction-micro", "Fused cluster-macro")):
        for arm, label, color in (("T2", "Q2", COLORS[0]), ("T3", "Q2 without ChEBI", COLORS[2])):
            q = history[(history.method == method) & (history.aggregation == weighting) &
                        history.configuration.str.startswith(arm)].sort_values("configuration")
            ax.plot(range(4), 100 * q.recall_at_10, "o-", color=color, label=label)
        ax.set(title=title, xticks=range(4), xlabel="Epoch", ylabel="Recall@10 (%)")
    axes[0].legend(frameon=False)
    finish(fig, "retrieval_by_epoch")

    micro = metrics[metrics.aggregation == "reaction_micro"].set_index(["configuration", "method"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharey=True)
    x = np.arange(3)
    for ax, method in zip(axes, METHODS):
        for i, arm in enumerate(ARMS):
            row = micro.loc[arm, method]
            ax.bar(x + (i - 1.5) * .19, [100 * row[f"recall_at_{k}"] for k in (1, 5, 10)], .18,
                   label=arm, color=COLORS[i])
        ax.set(title=method.upper() if method != "dense" else "Dense", xticks=x,
               xticklabels=["@1", "@5", "@10"], ylim=(0, 105))
    axes[0].set_ylabel("Reaction-micro recall (%)")
    axes[1].legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(.5, -.14))
    finish(fig, "configuration_recall")

    macro = metrics[metrics.aggregation == "cluster_macro"].set_index(["configuration", "method"])
    fig, ax = plt.subplots(figsize=(6.3, 3.4), layout="constrained")
    for i, arm in enumerate(ARMS):
        bars = ax.bar(x + (i - 1.5) * .19, [100 * macro.loc[arm, m].recall_at_10 for m in METHODS],
                      .18, color=COLORS[i], label=arm)
    ax.set(xticks=x, xticklabels=["BM25", "Dense", "RRF"], ylim=(0, 105), ylabel="Cluster-macro Recall@10 (%)")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(.5, -.14))
    finish(fig, "cluster_macro")

    transitions = pairs[(pairs.policy == "P1") & (pairs.method == "rrf") & (pairs.metric == "recall_at_10") &
                        (pairs.aggregation == "reaction_micro")].set_index(["before", "after"]).loc[list(PRIMARY_PAIRS)]
    fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
    x = np.arange(len(transitions))
    for offset, values, color, label in ((-.18, transitions.recovered, COLORS[1], "Recovered"),
                                         (.18, -transitions.lost, COLORS[3], "Lost")):
        bars = ax.bar(x + offset, values, .35, color=color, label=label)
        ax.bar_label(bars, labels=[str(abs(v)) for v in values], padding=3)
    ax.axhline(0, color="#454545", lw=.8)
    maximum = max(transitions.recovered.max(), transitions.lost.max())
    ax.set(xticks=x, xticklabels=[f"{a} → {b}" for a, b in transitions.index],
           ylim=(-maximum - 3, maximum + 3), ylabel="Validation reactions")
    ax.legend(frameon=False, loc="upper right")
    finish(fig, "paired_recovery_loss")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
    for i, population in enumerate(("training", "validation")):
        data = stats[stats.population == population]
        for label, side, color in (("Q2", "original", COLORS[0]), ("Q2 without ChEBI", "modified", COLORS[2])):
            values = np.sort(data[f"{side}_tokens"])
            ax = axes[i, 0]
            ax.step(values, 100 * (np.arange(len(values)) + 1) / len(values),
                    where="post", label=label, color=color)
        axes[i, 0].axvline(256, color="#686868", ls="--", lw=1)
        axes[i, 0].set(title=population.capitalize(), xscale="log", xlabel="Query tokens", ylabel="Cumulative share (%)")
        ax = axes[i, 1]
        base = np.zeros(2)
        for state, color in zip(("full", "partial", "lost"), COLORS):
            y = np.array([data[f"canonical_{state}_{side}"].sum() for side in ("original", "modified")])
            ax.bar([0, 1], y, bottom=base, color=color, width=.55, label=state.capitalize())
            base += y
        ax.set(xticks=[0, 1], xticklabels=["Q2", "Q2 without ChEBI"], ylabel="Canonical-name entries")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[0, 1].legend(frameon=False, loc="lower left")
    finish(fig, "token_efficiency")


def publish(primary, selection, metrics, pairs, errors, case, diagnostic, start):
    stats = token_report(primary)
    train, old_log, new_log = training_report(primary)
    build_figures(stats, metrics, pairs, old_log, new_log)
    from finish_report import final_reports
    final_reports(primary, selection, metrics, pairs, errors, case, stats, train, start)

