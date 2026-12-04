"""Phase 3D.7b: prepare label-free queries, then freeze rankings separately."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import tracemalloc

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE))
sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import numpy as np
import pandas as pd

from core.reaction import retrieval as engine
from core.reaction.grounded import digest
from core.reaction.query_enrichment import Participant, ReactionContext
from core.reaction.species_evidence import build_queries
from representation import LIMIT, MODES, serialize, span_status

MAY = "May-Sershen"
sha = engine.sha256


def key(row):
    return row["model_id"], row["reaction_id"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    (HERE / path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def table(name, data):
    pd.DataFrame(data).to_csv(HERE / name, index=False, lineterminator="\n")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def dump(name, data):
    with (HERE / name).open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for item in data:
            stream.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def require(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen input mismatch: {path}")


class Inputs:
    def __init__(self, root, ec_tree):
        self.root = root
        self.ec = ec_tree / "benchmark/phase3d/ec_eligibility"
        self.integration = WORKTREE / "benchmark/phase3d/integration"
        self.val = root / "benchmark/phase3d/validation"
        self.audit_dir = root / "benchmark/phase3d/metadata_audit"
        self.case = root / "benchmark/case_studies/may_sershen_retrieval_ablation"
        self.enc = self.case / "_cache/encoder"
        self.ec_commit = self.git(ec_tree, "rev-parse", "HEAD")
        assert self.ec_commit == "88cb4a0a674a4a02ad72d810fe53ff5e81dc5fbf"
        self.ec_prov = read(self.ec / "provenance.json")
        self.ec_cfg = read(self.ec / "config.json")
        self.int_prov = read(self.integration / "provenance.json")
        require(self.ec / "config.json", self.ec_prov["configuration_sha256"])
        require(self.ec / "queries.jsonl.gz", self.ec_cfg["queries_sha256"])
        for filename, checksum in self.ec_prov["frozen_files"].items():
            require(self.ec / filename, checksum)
        sys.path.extend([str(root), str(self.audit_dir)])
        import audit
        self.audit = audit
        self.audit_prov = read(self.audit_dir / "benchmark_provenance.json")
        split = root / "benchmark/phase3/splits.csv"
        assert audit.sha(split, True) == self.audit_prov["verified"]["benchmark/phase3/splits.csv"]
        self.allowed = {key(r): r for r in audit.scope(split)}
        self.val_keys = {k for k, r in self.allowed.items() if r["split"] == "validation"}
        assert len(self.allowed) == 4466 and len(self.val_keys) == 969

    @staticmethod
    def git(directory, *args):
        return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()


def chemistry(inputs):
    audit = inputs.audit
    models = {k[0] for k in inputs.allowed}
    files = audit.ROOT_FILES
    names = {(r["model_id"], r["species_id"]): r["species_name"] for r in audit.mixed_csv(
        inputs.root / files["species_names"], models, ["model_id", "species_id", "species_name"])}
    evidence = defaultdict(lambda: defaultdict(list))
    for r in audit.mixed_csv(inputs.root / files["species_evidence"], models,
                             ["model_id", "species_id", "annotation", "annotation_type"]):
        evidence[r["model_id"], r["species_id"]][r["annotation_type"]].append(r["annotation"])
    original = {key(r): audit.baseline_row(r["reaction_equation"], r["substrate_names"], r["product_names"],
                                          r["model_id"], names, evidence)
                for r in audit.mixed_csv(inputs.root / files["reaction_text"], models,
                    ["model_id", "reaction_id", "reaction_equation", "substrate_names", "product_names"])
                if key(r) in inputs.allowed}
    assert original.keys() == inputs.allowed.keys()
    val_prov = read(inputs.val / "provenance.json")
    path = inputs.audit_dir / "participant_metadata.csv"
    require(path, val_prov["audit_projections_sha256"][path.name])
    participants = defaultdict(list)
    for r in rows(path):
        assert key(r) in inputs.allowed and r["split"] == inputs.allowed[key(r)]["split"]
        if (r["chemical_proxy"] == r["baseline_participant"] == "True" and
                r["stoichiometry_kind"] != "math" and r["new_name"]):
            participants[key(r)].append(Participant(r["species_id"], r["role"], float(r["stoichiometry_attribute"]),
                                                    r["compartment"], canonical=r["new_name"]))
    pairs = {k: (baseline, ReactionContext(tuple(participants[k])).queries(baseline, "shared-a")[1])
             for k, baseline in original.items()}
    val_freeze = read(inputs.val / "ranking_freeze.json")
    path = inputs.val / "queries.jsonl.gz"
    require(path, val_freeze["files"][path.name])
    for r in jsonl(path):
        assert key(r) in inputs.val_keys
        if r["fields"] in {"", "A"}:
            assert pairs[key(r)][r["fields"] == "A"] == r["query"]
    may_prov = read(inputs.case / "provenance.json")
    for asset in may_prov["assets"]:
        if asset["path"].endswith(("final_species.csv", "MaySershenTBME2016_reaction_assessment.xml")):
            require(inputs.root / asset["path"], asset["sha256"])
    reviewed = pd.read_csv(inputs.case / "inputs/final_species.csv", dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    for r in build_queries(inputs.case / "inputs/MaySershenTBME2016_reaction_assessment.xml",
                           reviewed, enrichment="shared-a"):
        pairs[MAY, r["reaction_id"]] = (r["query"], r["query_enrichment"]["dense_query"])
    assert sum(k[0] == MAY for k in pairs) == 22
    return pairs


def token_inputs(tokenizer, texts):
    opts = dict(return_special_tokens_mask=True, return_offsets_mapping=True, verbose=False)
    full = tokenizer(texts, truncation=False, **opts)
    actual = tokenizer(texts, truncation=True, max_length=LIMIT, **opts)
    return full, actual


def packet(bundle, index):
    return {field: bundle[field][index] for field in ("input_ids", "attention_mask", "token_type_ids")}


def add_row(split, k, mode, piece, base, canon, full, actual, i, q0_count, q1_count, managed):
    real = packet(actual, i)
    active = set(map(tuple, actual["offset_mapping"][i]))
    all_offsets = list(map(tuple, full["offset_mapping"][i]))
    status = {}
    for token in sorted(base.spans.keys() | {f"canonical:{sid}" for sid in canon}):
        fields = piece.spans.get(token, [])
        # Count repeated evidence once when at least one complete occurrence survives.
        states = [span_status([field], all_offsets, active) for field in fields]
        status[token] = "full" if "full" in states else "partial" if "partial" in states else "lost"
    orig = {k: v for k, v in status.items() if not k.startswith("canonical:")}
    added = {k: v for k, v in status.items() if k.startswith("canonical:")}
    n, effective = len(full["input_ids"][i]), len(real["input_ids"])
    local = {"model_id": k[0], "reaction_id": k[1], "split": split, "mode": mode,
             "original_tokens": q0_count, "appended_tokens": q1_count, "untruncated_tokens": n,
             "effective_tokens": effective, "special_tokens": sum(actual["special_tokens_mask"][i]),
             "removed_tokens": n - effective, "originally_truncated": q0_count > LIMIT,
             "newly_truncated_by_appending": q0_count <= LIMIT < q1_count,
             "worsened_by_appending": q1_count > max(q0_count, LIMIT),
             "truncated": n > LIMIT, "budget_managed": managed and mode == "Q3",
             "original_fields": len(orig), "canonical_entries": len(added)}
    for field_name, values in (("original", orig), ("canonical", added)):
        for state in ("full", "partial", "lost"):
            local[f"{field_name}_{state}"] = sum(v == state for v in values.values())
    for group in ("direction", "role", "stoich", "name", "species", "ChEBI", "KEGG-compound"):
        vals = [v for k, v in orig.items() if k.split(":", 1)[0] == group]
        for state in ("full", "partial", "lost"):
            local[f"{group}_{state}"] = vals.count(state)
    diagnostics = {**{field: local[field] for field in ("model_id", "reaction_id", "split", "mode")},
                   "fields": status, "omitted_by_serialization": sorted(set(status) - set(piece.spans)),
                   "input": real, "special_tokens_mask": actual["special_tokens_mask"][i],
                   "offset_mapping": actual["offset_mapping"][i]}
    query = {**{field: local[field] for field in ("model_id", "reaction_id", "split", "mode")},
             "text": piece.text, "tensor_sha256": digest(real)}
    return local, diagnostics, query


def prepare(inputs):
    start = perf_counter()
    pairs = chemistry(inputs)
    from transformers import AutoTokenizer
    engine.verify_model_dir(inputs.enc)
    tokenizer = AutoTokenizer.from_pretrained(inputs.enc, local_files_only=True)
    assert tokenizer.is_fast and tokenizer.model_max_length == LIMIT
    assert tokenizer.padding_side == tokenizer.truncation_side == "right"
    assert tokenizer.num_special_tokens_to_add(pair=False) == 2
    lexical = {(key(r), r["policy"]): r for r in jsonl(inputs.ec / "queries.jsonl.gz") if r["policy"] in {"P0", "P1"}}
    assert {k for k, _ in lexical} == inputs.val_keys | {k for k in pairs if k[0] == MAY}
    for (k, p), r in lexical.items():
        assert pairs[k][1] == r["dense"]
    inputs_s = perf_counter() - start
    start = perf_counter()
    # Start with training; validation queries are serialized by the same frozen code.
    order = sorted(pairs, key=lambda k: (inputs.allowed.get(k, {}).get("split", MAY) != "train", k))
    lengths, diag, queries, construct, tokenize = [], [], [], [], []
    for k in order:
        start_construct = perf_counter()
        def count(text):
            return len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
        reps, canonical, managed = serialize(*pairs[k], count)
        construct.append(perf_counter() - start_construct)
        start_token = perf_counter()
        full, actual = token_inputs(tokenizer, [p.text for p in reps])
        tokenize.append(perf_counter() - start_token)
        a, b = map(len, full["input_ids"][:2])
        split = inputs.allowed.get(k, {}).get("split", MAY)
        for i, (mode, piece) in enumerate(zip(MODES, reps)):
            local, det, query = add_row(split, k, mode, piece, reps[0], canonical, full, actual, i, a, b, managed)
            query["cluster_id"] = inputs.allowed.get(k, {}).get("cluster_id", MAY)
            if split != "train":
                query["fixed_bm25_sha256"] = {p: lexical[k, p]["bm25_sha256"] for p in ("P0", "P1")}
            lengths.append(local)
            diag.append(det)
            queries.append(query)
    table("truncation_audit.csv", lengths)
    dump("encoder_inputs.jsonl.gz", diag)
    dump("queries.jsonl.gz", queries)
    config = {"base_commit": Inputs.git(WORKTREE, "rev-parse", "HEAD"), "ec_commit": inputs.ec_commit,
              "case_study_branch_commit": Inputs.git(inputs.root, "rev-parse", "benchmark/may-sershen-case-study"),
              "representations": MODES, "lexical_policies": ["P0", "P1"], "max_length": LIMIT,
              "effective_content_limit": LIMIT - 2, "special_tokens": ["[CLS]", "[SEP]"],
              "retrieval": engine.CONFIG, "dtype": "float32", "device": "cpu", "cpu_threads": 8,
              "batch_size": 32, "bootstrap_draws": 10000, "bootstrap_seed": 37,
              "scope": {"train": 3497, "validation": 969, MAY: 22},
              "frozen_inputs": {name: sha(HERE / name) for name in ("representation.py", "representation_specification.md",
                                  "truncation_audit.csv", "queries.jsonl.gz", "encoder_inputs.jsonl.gz")}}
    save("config.json", config)
    save("prepare_runtime.json", {"input_load_seconds": inputs_s, "construction_seconds": sum(construct),
                                  "token_diagnostics_seconds": sum(tokenize), "stage_seconds": perf_counter() - start})
    print(f"Froze {len(queries):,} label-free representation rows.")


def gate():
    config = read(HERE / "config.json")
    for name, checksum in config["frozen_inputs"].items():
        require(HERE / name, checksum)
    return config


def rank(inputs):
    from importlib.metadata import version
    import torch
    from threadpoolctl import threadpool_limits
    cfg = gate()
    torch.set_num_threads(cfg["cpu_threads"])
    threadpool_limits(limits=4, user_api="blas")
    start = perf_counter()
    cfg_hash = sha(HERE / "config.json")
    valid = [r for r in jsonl(HERE / "queries.jsonl.gz") if r["split"] != "train"]
    assert {key(r) for r in valid if r["split"] == "validation"} == inputs.val_keys
    ids, old_dense, bm25 = load_rankings(inputs)
    assert len(ids) == 12312
    old_idx = {(key(r), r["policy"]): r for r in jsonl(inputs.ec / "ranking_index.jsonl.gz")
               if r["policy"] in {"P0", "P1"}}
    old_queries = {(key(r), r["policy"]): r for r in jsonl(inputs.ec / "queries.jsonl.gz")
                   if r["policy"] in {"P0", "P1"}}
    matrix = next(p for p in (inputs.case / "_cache").glob("documents_*.npy")
                  if sha(p) == inputs.int_prov["document_embeddings_sha256"])
    engine.verify_model_dir(inputs.enc)
    worker = object.__new__(engine.ReactionRetriever)
    catalog = WORKTREE / "data/kegg/kegg_reaction_features.lzma"
    require(catalog, engine.CATALOG_SHA256)
    worker.resources = engine.RetrievalResources(str(catalog), str(inputs.enc), batch_size=cfg["batch_size"])
    worker.model, worker.tokenizer = engine.load_encoder(str(inputs.enc), "cpu")
    worker.embeddings = np.load(matrix)
    assert worker.embeddings.dtype == np.float32 and worker.embeddings.shape == (12312, 384)
    index, dense, runtime = {}, [], {}
    start_load = perf_counter() - start
    for row in valid:
        k, tensor = key(row), row["tensor_sha256"]
        for policy in ("P0", "P1"):
            assert old_queries[k, policy]["bm25_sha256"] == row["fixed_bm25_sha256"][policy]
        if row["mode"] == "Q1":
            assert row["text"] == old_queries[k, "P1"]["dense"]
            old = old_idx[k, "P1"]
            if tensor not in index:
                index[tensor] = len(dense)
                dense.append(old_dense[old["dense_index"]])
                runtime[tensor] = old["dense_seconds"]
            else:
                assert np.array_equal(dense[index[tensor]][:100], old_dense[old["dense_index"]][:100])
    reused = len(dense)
    jobs = {}
    for row in valid:
        if row["tensor_sha256"] not in index:
            jobs.setdefault(row["tensor_sha256"], row["text"])
    print(f"Using {reused} verified dense rankings and encoding {len(jobs)} previously unseen inputs.", flush=True)
    todo = list(jobs.items())
    for pos in range(0, len(todo), cfg["batch_size"]):
        batch = todo[pos:pos + cfg["batch_size"]]
        start_encode = perf_counter()
        vectors = worker.encode([q for _, q in batch])
        elapsed = (perf_counter() - start_encode) / len(batch)
        for (item, _), vector in zip(batch, vectors):
            start_dot = perf_counter()
            scores = worker.embeddings @ vector
            index[item] = len(dense)
            dense.append(np.argsort(-scores, kind="stable").astype(np.uint16))
            runtime[item] = (elapsed, perf_counter() - start_dot)
    config_archive = inputs.integration / "frozen_top100.jsonl.gz"
    require(config_archive, inputs.int_prov["candidate_freeze_sha256"])
    previous = {(tuple(k) if isinstance(k, list) else (MAY, k), preset): (q, ranks)
                for _, preset, k, q, ranks in jsonl(config_archive)
                if preset in {"baseline", "hybrid-b-a", "hybrid-bc-a"}}
    fused, index_rows, parity = {}, [], []
    pos_id = {y: i for i, y in enumerate(ids)}
    for row in valid:
        k, tensor = key(row), row["tensor_sha256"]
        d = index[tensor]
        if row["mode"] in {"Q0", "Q1"}:
            prior = "baseline" if row["mode"] == "Q0" else "hybrid-bc-a"
            old_hash, old_rank = previous[k, prior]
            assert digest(row["text"]) == old_hash[1]
            parity.append({**{f: row[f] for f in ("model_id", "reaction_id", "split", "mode")},
                           "dense_top10_exact": [ids[i] for i in dense[d][:10]] == old_rank[1][:10],
                           "dense_top100_exact": [ids[i] for i in dense[d][:100]] == old_rank[1][:100]})
        for policy in ("P0", "P1"):
            b = old_idx[k, policy]["bm25_index"]
            if (b, d) not in fused:
                tick = perf_counter()
                order = engine.fusion([[ids[i] for i in r[:100]] for r in (bm25[b], dense[d])], ids)
                fused[b, d] = (np.asarray([pos_id[i] for i in order], np.uint16), perf_counter() - tick)
            index_rows.append({**{f: row[f] for f in ("model_id", "reaction_id", "split", "cluster_id", "mode", "tensor_sha256")},
                               "lexical_policy": policy, "lexical_index": b, "dense_index": d,
                               "lexical_seconds": old_idx[k, policy]["bm25_seconds"], "dense_seconds": runtime[tensor],
                               "fusion_seconds": fused[b, d][1]})
    table("phase3d6_dense_parity.csv", parity)
    dump("ranking_index.jsonl.gz", index_rows)
    np.savez_compressed(HERE / "dense_rankings.npz", ids=np.asarray(ids), dense=np.asarray(dense, np.uint16))
    require(HERE / "config.json", cfg_hash)
    save("provenance.json", {"config_sha256": cfg_hash,
         "phase3d7a_ranking_sha256": inputs.ec_prov["frozen_files"]["component_rankings.npz"],
         "phase3d7a_queries_sha256": inputs.ec_cfg["queries_sha256"],
         "phase3d6_candidate_sha256": inputs.int_prov["candidate_freeze_sha256"],
         "frozen_rankings": {name: sha(HERE / name) for name in ("dense_rankings.npz", "ranking_index.jsonl.gz")},
         "catalog_sha256": engine.CATALOG_SHA256, "checkpoint_manifest_sha256": engine.MANIFEST_SHA256,
         "checkpoint_archive_sha256": engine.ARCHIVE_SHA256, "tokenizer_sha256": sha(inputs.enc / "tokenizer.json"),
         "document_embeddings_sha256": sha(matrix), "document_embeddings_bytes": worker.embeddings.nbytes,
         "python": sys.version, "torch": torch.__version__, "transformers": version("transformers"),
         "numpy": np.__version__, "platform": platform.platform(),
         "reused_dense": reused, "new_dense": len(jobs), "unique_fused_pairs": len(fused),
         "startup_seconds": start_load, "rank_stage_seconds": perf_counter() - start,
         "held_out_payload_decoded": False, "network_used": False, "live_llm_calls": 0})
    print("Rankings frozen; no reference labels opened.", flush=True)


def load_rankings(inputs):
    with np.load(inputs.ec / "component_rankings.npz") as archive:
        return archive["ids"].tolist(), archive["dense"], archive["bm25"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "rank"))
    ap.add_argument("reviewed_checkout", type=Path)
    ap.add_argument("ec_worktree", type=Path)
    args = ap.parse_args()
    inputs = Inputs(args.reviewed_checkout.resolve(), args.ec_worktree.resolve())
    {"prepare": prepare, "rank": rank}[args.stage](inputs)
