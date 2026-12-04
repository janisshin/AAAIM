"""Propose an internal split and report tensor equivalences without references."""
from collections import Counter, defaultdict
from itertools import combinations

from run import HERE, jsonl, key, rows, save


def main():
    queries = defaultdict(dict)
    for r in jsonl(HERE / "queries.jsonl.gz"):
        queries[key(r)][r["mode"]] = r
    audit = {(key(r), r["mode"]): r for r in rows(HERE / "truncation_audit.csv")}
    counts, enriched = Counter(), Counter()
    for k, r in queries.items():
        row = r["Q1"]
        if row["split"] != "train":
            continue
        cluster = row["cluster_id"]
        counts[cluster] += 1
        enriched[cluster] += int(audit[k, "Q1"]["canonical_entries"]) > 0
    assert sum(counts.values()) == 3497 and len(counts) == 21
    n_target = round(sum(counts.values()) * .2)
    a_target = round(sum(enriched.values()) * .2)
    chosen = min(combinations(sorted(counts), 4), key=lambda c: (
        abs(sum(counts[k] for k in c) - n_target) + abs(sum(enriched[k] for k in c) - a_target),
        abs(sum(counts[k] for k in c) - n_target), c))
    split = {"purpose": "Proposed only; no labels, fit, checkpoint selection or training performed",
             "rule": "Four whole training clusters closest to 20% of reaction and canonical-enriched counts; ties prefer reaction count then identifier order.",
             "dev_reactions": sum(counts[k] for k in chosen), "dev_enriched": sum(enriched[k] for k in chosen),
             "dev_clusters": {k: counts[k] for k in chosen},
             "fit_clusters": {k: n for k, n in sorted(counts.items()) if k not in chosen}}
    save("proposed_training_split.json", split)
    equivalents = {}
    for partition in sorted({q["Q1"]["split"] for q in queries.values()}):
        subset = [(k, q) for k, q in queries.items() if q["Q1"]["split"] == partition]
        equivalents[partition] = {"n": len(subset), "Q2_Q3_same_effective_tensors":
            sum(q["Q2"]["tensor_sha256"] == q["Q3"]["tensor_sha256"] for _, q in subset)}
        for mode in ("Q0", "Q1", "Q2", "Q3"):
            lengths = [int(audit[k, mode]["effective_tokens"]) for k, _ in subset]
            # 3 int64 tensors per production BERT input: IDs, attention mask, token-type IDs.
            equivalents[partition][mode] = {"mean_unpadded_input_tensor_bytes": 24 * sum(lengths) / len(lengths),
                                            "max_unpadded_input_tensor_bytes": 24 * max(lengths)}
    save("encoder_equivalence_and_memory.json", equivalents)


if __name__ == "__main__":
    main()
