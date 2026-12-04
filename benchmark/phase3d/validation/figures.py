"""Five publication figures from the approved validation outputs."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"svg.fonttype": "none", "font.size": 10, "axes.spines.top": False,
                            "axes.spines.right": False})
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
REGIMES = {"conservative": "Conservative metabolite enrichment",
           "metadata_assisted": "Metadata-assisted EC enrichment"}
COLORS = ("#366C9A", "#B45947", "#157760")


def read(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def figure(title, note, data, callback, stem):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold", x=.05, ha="left")
    fig.supxlabel(note, fontsize=9, color="#334654")
    for ax, (regime, caption) in zip(axes, REGIMES.items()):
        ax.set_title(caption, loc="left", fontsize=11, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6eaee")
        callback(ax, [r for r in data if r["regime"] == regime])
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    for fmt in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{fmt}", dpi=300, facecolor="white")
    plt.close(fig)


def config_axis(ax, labels):
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def main():
    metrics = [r for r in read("metrics.csv") if r["population"] == "all_validation"]
    paired = [r for r in read("paired_comparisons.csv") if r["method"] == "rrf"]
    strata = [r for r in read("stratified_results.csv") if r["method"] == "rrf" and r["stratum"] == "query_changed"]
    cluster = [r for r in read("paired_group_results.csv") if r["method"] == "rrf" and r["level"] == "cluster_id"]

    def components(ax, rows):
        configs = list(dict.fromkeys(r["configuration"] for r in rows))
        for j, (m, label) in enumerate(zip(("bm25","biencoder","rrf"),("BM25","Bi-encoder","RRF"))):
            values = [float(next(r["recall_at_10"] for r in rows if r["configuration"] == c and r["method"] == m)) for c in configs]
            ax.scatter(np.arange(len(configs)) + (j-1)*.16, values, color=COLORS[j], label=label, s=35)
        config_axis(ax, configs)
        ax.set_ylim(min(float(r["recall_at_10"]) for r in metrics)-.01, 1.005)
        ax.legend(frameon=False, loc="lower right", ncol=3, fontsize=8)

    def early(ax, rows):
        for j, k in enumerate((1,5,10)):
            ax.scatter(np.arange(len(rows))+(j-1)*.16, [float(r[f"recall_at_{k}"]) for r in rows],
                       label=f"Recall@{k}", color=COLORS[j], s=35)
        config_axis(ax, [r["configuration"] for r in rows])
        ax.set_ylim(.80,1.005)
        ax.legend(frameon=False, loc="lower right", ncol=3, fontsize=8)

    limit = max(int(r[k]) for r in paired for k in ("lost","recovered"))+2

    def transitions(ax, rows):
        y = np.arange(len(rows))
        ax.barh(y,[int(r["recovered"]) for r in rows],color=COLORS[2],label="Recovered")
        ax.barh(y,[-int(r["lost"]) for r in rows],color=COLORS[1],label="Lost")
        ax.set_yticks(y,[r["configuration"].replace("Shared ","")+" vs "+r["control"].replace("Shared ","") for r in rows],fontsize=9)
        ax.axvline(0,color="#374650",lw=1)
        ax.invert_yaxis()
        ax.set_xlim(-limit,limit)
        ax.legend(frameon=False,fontsize=8)

    focus = {"conservative": ("Shared AB","Shared A"), "metadata_assisted": ("Shared AC","Shared A")}
    chosen = [r for r in cluster if (r["configuration"],r["control"])==focus[r["regime"]]]
    extent = max(abs(float(r["delta_pp"])) for r in chosen)+1

    def clusters(ax, rows):
        delta = [float(r["delta_pp"]) for r in rows]
        y = np.arange(len(rows))
        ax.axvline(0,color="#374650",lw=1)
        ax.scatter(delta,y,c=[COLORS[2] if x>=0 else COLORS[1] for x in delta],s=34)
        ax.set_yticks(y,[r["group"].split("BIOMD")[-1].lstrip("0")+f" (n={r['n']})" for r in rows],fontsize=8)
        ax.set_xlim(-extent,extent)
        ax.set_xlabel(f"{rows[0]['configuration']} vs {rows[0]['control']} (percentage points)")

    def conditional(ax, rows):
        configs = list(dict.fromkeys(r["configuration"] for r in rows))
        for flag,color,shift,label in (("False","#6A7D8F",-.15,"No added text"),("True",COLORS[2],.15,"Added text")):
            data=[(configs.index(r["configuration"])+shift,float(r["recall_at_10"]),r["n"]) for r in rows if r["value"]==flag]
            ax.scatter([x for x,_,_ in data],[y for _,y,_ in data],color=color,label=label)
            for x,y,n in data:
                ax.annotate(n,(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=7)
        config_axis(ax,configs)
        ax.set_ylim(min(float(r["recall_at_10"]) for r in strata)-.02,1.03)
        ax.legend(frameon=False,loc="lower right",fontsize=8)

    figure("Full-validation Recall@10","969 eligible reactions per configuration. Higher recall is better.",
           metrics,components,"recall_at_10")
    figure("Early-rank RRF performance","All cutoffs use the same 969 eligible reactions.",
           [r for r in metrics if r["method"]=="rrf"],early,"early_ranks")
    figure("Paired Top-10 recoveries and losses","RRF counts for the approved contrasts. Positive bars enter the top ten.",
           paired,transitions,"paired_recoveries_losses")
    figure("Cluster-level change in RRF Recall@10","Each row is one frozen validation cluster, labeled by its numeric BioModels suffix.",
           chosen,clusters,"cluster_changes")
    figure("Recall conditional on evidence added","Point labels show subgroup size. Added and unchanged subgroups contain different reactions.",
           [r for r in strata if r["configuration"]!="Baseline"],conditional,"conditional_coverage")


if __name__ == "__main__":
    main()
