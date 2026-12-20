"""Freeze ablation queries and rankings before evaluation."""
import sys
from time import perf_counter

import numpy as np

from run_ablation import MAY, TREE, dump_jsonl, rank_pairs, retrieval, save, without_chebi

ARMS = ("A0", "A1", "A2", "A3")
SEED = 37
DRAWS = 10000
CONFIG = {"A0": ["P1", "Q2"], "A1": ["P1_no_chebi", "Q2"],
          "A2": ["P1", "Q2_no_chebi"], "A3": ["P1_no_chebi", "Q2_no_chebi"]}


def save_rankings(path, ids, ordered, orders):
    """Store shared rankings once and provide explicit aliases for readers."""
    arrays, aliases = {}, {}
    for arm in ARMS:
        for method, array in orders[arm].items():
            name = f"{arm}_{method}"
            shared = next((key for key, saved in arrays.items() if np.array_equal(array, saved)), None)
            if shared is None:
                arrays[name] = array
            else:
                aliases[name] = shared
    np.savez_compressed(path, ids=ids, keys=ordered, alias_names=list(aliases),
                        alias_targets=list(aliases.values()), **arrays)


def load_rankings(archive):
    arrays = {f"{arm}_{method}": archive[f"{arm}_{method}"] for arm in ARMS
              for method in ("bm25", "dense", "rrf") if f"{arm}_{method}" in archive}
    arrays.update({name: arrays[target] for name, target in zip(archive["alias_names"], archive["alias_targets"])})
    return arrays


def freeze_rankings(output, depth):
    frozen = {file: retrieval.sha256(output / file) for file in
              ("queries.jsonl.gz", "rankings.npz", "ranking_index.jsonl.gz")}
    save(output / "ranking_freeze.json", {"sha256": frozen, "depth": depth,
         "encoding": "uint16 zero-based indices into the ids array in rankings.npz. "
                     "alias_names and alias_targets map identical arrays to a shared stored array.",
         "rrf_tail": "Full fusion ordering includes the ascending zero-score tail. Production emits Top 10."})


def evaluate(primary, output, worker, ordered, allowed, control, baseline, timings, start, research, manifest):
    save(output / "experiment_config.json", {"arms": CONFIG, "retrieval": retrieval.CONFIG,
         "saved_depth": len(worker.ids), "bootstrap_seed": SEED, "bootstrap_draws": DRAWS,
         "bootstrap_weighting": "Paired whole-cluster resampling. Reaction micro weights reactions, "
                                "model macro weights models, and cluster macro weights cluster means equally."})
    changed = {key: (q0, without_chebi(bm), without_chebi(dense)) for key, (q0, bm, dense) in control.items()}
    queries = [{"model_id": key[0], "reaction_id": key[1], "cluster_id": allowed.get(key, MAY),
                "population": "validation" if key in allowed else MAY,
                "equation_participants": control[key][0], "P1": control[key][1], "Q2": control[key][2],
                "P1_no_chebi": changed[key][1], "Q2_no_chebi": changed[key][2]} for key in ordered]
    dump_jsonl(output / "queries.jsonl.gz", queries)
    print("Ranking identifier-free components.", flush=True)
    both, modified_timings = rank_pairs(worker, changed, ordered, baseline, control)
    orders = {"A0": baseline, "A3": both}
    names = {kid: i for i, kid in enumerate(worker.ids)}
    fusion_times = {}
    for arm, bm, dense in (("A1", both["bm25"], baseline["dense"]), ("A2", baseline["bm25"], both["dense"])):
        clock = perf_counter()
        fused = np.empty_like(bm)
        depth = retrieval.CONFIG["component_depth"]
        for row, (b, d) in enumerate(zip(bm, dense)):
            order = retrieval.fusion([[worker.ids[i] for i in b[:depth]], [worker.ids[i] for i in d[:depth]]],
                                     worker.ids, k=retrieval.CONFIG["rrf_k"])
            fused[row] = [names[kid] for kid in order]
        fusion_times[arm] = perf_counter() - clock
        orders[arm] = {"bm25": bm, "dense": dense, "rrf": fused}
    save_rankings(output / "rankings.npz", worker.ids, ordered, orders)
    dump_jsonl(output / "ranking_index.jsonl.gz", ({"row": i, "model_id": key[0], "reaction_id": key[1],
               "cluster_id": allowed.get(key, MAY), "population": "validation" if key in allowed else MAY}
               for i, key in enumerate(ordered)))
    freeze_rankings(output, len(worker.ids))
    from run_ablation import peak_working_set
    save(output / "runtime.json", {"baseline_component_seconds": timings,
         "ablation_component_seconds_including_reuse": modified_timings, "mixed_arm_fusion_seconds": fusion_times,
         "seconds_through_freeze": perf_counter() - start, "process_peak_working_set_bytes": peak_working_set(),
         "model_device": "cpu", "query_encoding_batch": 1,
         "reused_bm25_orders": sum(control[k][1] == changed[k][1] for k in ordered),
         "reused_dense_orders": sum(control[k][2] == changed[k][2] for k in ordered)})
    print("All four configurations frozen.", flush=True)

