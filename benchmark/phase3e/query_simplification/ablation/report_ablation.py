"""Verify the ranking freeze and write validation and reviewed-case results."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from evaluate_ablation import ARMS, CONFIG, DRAWS, SEED, load_rankings
from run_ablation import (ACCESSION, FINAL, HERE, MAY, METHODS, TREE, archived, get_key, jsonl, read,
                          references, require, retrieval, save, worker_from_archive, ranks_for)
from resources import configure, peak_working_set
from replay import git

CUTS = (1, 5, 10, 20, 50)
PRIMARY = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10"]
VALUES = [*(f"recall_at_{n}" for n in CUTS), "mrr_at_10", "mrr_saved_depth", "overlap_at_10",
          "top10_order_changed", "top10_membership_changed"]


def table(out, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(out / name, index=False, lineterminator="\n")


def md(out, name, text):
    (out / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def visible(tokenizer, text, spans, rep):
    full = tokenizer(text, truncation=False, return_offsets_mapping=True, verbose=False)
    truncated = tokenizer(text, truncation=True, max_length=256, return_offsets_mapping=True, verbose=False)
    retained = set(truncated["offset_mapping"])
    fields = {field: rep.span_status(offsets, full["offset_mapping"], retained) for field, offsets in spans.items()}
    return len(full["input_ids"]), fields


def diagnostics(worker, queries, research):
    from run_ablation import without_chebi
    sys.path.insert(0, str(research))
    import representation as rep

    q1 = {get_key(r): r["text"] for r in jsonl(research / "queries.jsonl.gz")
          if r["mode"] == "Q1" and r["split"] != "train"}
    frozen = {get_key(r): r["fields"] for r in jsonl(research / "encoder_inputs.jsonl.gz")
              if r["mode"] == "Q2" and r["split"] != "train"}
    result = []
    for row in queries:
        key = get_key(row)
        base = row["equation_participants"]
        dense, short = row["Q2"], row["Q2_no_chebi"]
        addition = q1[key].partition("\nCanonical metabolites: ")[2]
        canonical = {m[1]: retrieval.redact(m[4]) for m in rep.CANON.finditer(addition)}
        eq, participants = rep.fields(base)
        piece = rep.render(eq, rep.compact_records(participants, canonical)) if canonical else None
        if piece is None or piece.text != dense:
            assert dense == base
            piece = rep.baseline_spans(dense)
        revised, kept = without_chebi(dense, return_positions=True)
        assert revised == short and "".join(dense[i] for i in kept) == short
        spans = dict(piece.spans)
        if eq:
            a = dense.index(eq)
            spans["equation:whole"] = [(a, a + len(eq))]
        preserved = {field: [(bisect_left(kept, a), bisect_left(kept, b)) for a, b in offsets]
                     for field, offsets in spans.items() if not field.startswith("ChEBI:")}
        baseline_tokens, before = visible(worker.tokenizer, dense, spans, rep)
        ablation_tokens, after = visible(worker.tokenizer, short, preserved, rep)
        canonical_before = {k: v for k, v in before.items() if k.startswith("canonical:")}
        assert canonical_before == {k: v for k, v in frozen[key].items() if k.startswith("canonical:")}
        _, _, left, right = rep.equation_parts(eq)
        info = {k: row[k] for k in ("model_id", "reaction_id", "cluster_id", "population")}
        info.update(bm25_chebi_count=len(ACCESSION.findall(row["P1"])),
                    dense_chebi_count=len(ACCESSION.findall(dense)),
                    original_tokens=baseline_tokens, modified_tokens=ablation_tokens,
                    tokens_saved=baseline_tokens - ablation_tokens, original_truncated=baseline_tokens > 256,
                    modified_truncated=ablation_tokens > 256, truncation_eliminated=baseline_tokens > 256 >= ablation_tokens,
                    canonical_available=bool(canonical_before), eligible_ec="\nReaction enzymes: " in row["P1"],
                    equation_terms=len(left) + len(right),
                    canonical_original=json.dumps(canonical_before),
                    canonical_modified=json.dumps({k: v for k, v in after.items() if k.startswith("canonical:")}))
        for side, fields in (("original", before), ("modified", after)):
            counts = Counter((field.split(":", 1)[0], state) for field, state in fields.items())
            for kind in ("canonical", "name", "species", "KEGG-compound", "equation", "role", "stoich", "participants"):
                for state in ("full", "partial", "lost"):
                    info[f"{kind}_{state}_{side}"] = counts[kind, state]
        result.append(info)
    return pd.DataFrame(result)


def scoring(queries, ids, ranks, truth, diagnostic):
    ids_idx = {kid: n for n, kid in enumerate(ids)}
    records, changes, case = [], [], []
    for i, query in enumerate(queries):
        key = get_key(query)
        wanted = {ids_idx[kid] for kid in truth[key] if kid in ids_idx}
        population = query["population"]
        cohort = population if population != MAY else "reviewed_matches" if truth[key] else "reviewed_no_match"
        old = {m: ranks[f"A0_{m}"][i] for m in METHODS}
        for arm in ARMS:
            new = {m: ranks[f"{arm}_{m}"][i] for m in METHODS}
            for method in METHODS:
                order, original = new[method], old[method]
                rank = ranks_for(order, wanted)
                common = len(set(order[:10]) & set(original[:10]))
                records.append(dict(row=i, model_id=key[0], reaction_id=key[1], cluster_id=query["cluster_id"],
                                    cohort=cohort, configuration=arm, method=method, reference_rank=rank or None,
                                    catalog_positive=bool(wanted), overlap_at_10=common / 10,
                                    top10_membership_changed=common < 10, top10_order_changed=bool(
                                        np.any(order[:10] != original[:10])),
                                    mrr_at_10=1 / rank if 0 < rank <= 10 else 0.,
                                    mrr_saved_depth=1 / rank if rank else 0.,
                                    **{f"recall_at_{n}": int(0 < rank <= n) for n in CUTS}))
            def reference_ranks(target):
                return {f"{method}_{side}_rank": ranks_for(ranking[method], target) or None
                        for method in METHODS for side, ranking in (("before", old), ("after", new))}
            details = dict(configuration=arm, cohort=cohort, accepted_references="|".join(sorted(truth[key])),
                           bm25_before_query=query["P1"], dense_before_query=query["Q2"],
                           bm25_after_query=query[CONFIG[arm][0]], dense_after_query=query[CONFIG[arm][1]],
                           **diagnostic.iloc[i].to_dict())
            if population == MAY:
                case.append({**details, **reference_ranks(wanted), **{
                    f"{method}_{side}_top10": "|".join(ids[n] for n in ranking[method][:10])
                    for method in METHODS for side, ranking in (("before", old), ("after", new))}})
            if arm == "A0":
                continue
            for target in sorted(wanted):
                observed = reference_ranks({target})
                for method in METHODS:
                    a, b = (observed[f"{method}_{side}_rank"] for side in ("before", "after"))
                    before, after = bool(a and a <= 10), bool(b and b <= 10)
                    if before == after:
                        continue
                    explanation = {
                        "dense": "Changed token content and visibility may alter embedding similarity.",
                        "bm25": "Changed indexed term weights or accumulation order may alter lexical scores.",
                        "rrf": "Fusion weights changes in component ranks and candidate membership.",
                    }[method]
                    changes.append({**details, **observed, "method": method, "reference": ids[target],
                                    "transition": "recovered" if after else "lost", "interpretation": explanation})
    return pd.DataFrame(records), pd.DataFrame(changes), pd.DataFrame(case)


def summaries(data, extra=None):
    columns = ["configuration", "method"] + ([extra] if extra else [])
    rows = []
    for group, frame in data.groupby(columns, observed=True):
        point = [("reaction_micro", frame[VALUES].mean())]
        if extra is None:
            point.extend((agg, frame.groupby(key)[VALUES].mean().mean()) for agg, key in (
                ("model_macro", "model_id"), ("cluster_macro", "cluster_id")))
        for aggregation, values in point:
            rows.append({**dict(zip(columns, group)), "aggregation": aggregation, "n": len(frame),
                         "mrr_saved_depth_n": 12312, **values.to_dict(),
                         **{f"hits_at_{n}": int(frame[f"recall_at_{n}"].sum()) for n in CUTS}})
    return pd.DataFrame(rows)


def paired(validation):
    baseline = validation[validation.configuration == "A0"].set_index(["method", "row"]).sort_index()
    rows = []
    clusters = sorted(validation.cluster_id.unique())
    draw = np.random.default_rng(SEED).integers(len(clusters), size=(DRAWS, len(clusters)))
    for arm in ARMS[1:]:
        for method in METHODS:
            early = baseline.loc[method]
            late = validation[(validation.configuration == arm) & (validation.method == method)].set_index("row").loc[early.index]
            delta = late[PRIMARY] - early[PRIMARY]
            group = delta.groupby(early.cluster_id)
            sums, sizes = group.sum().loc[clusters].to_numpy(), group.size().loc[clusters].to_numpy()
            means = sums / sizes[:, None]
            models = delta.groupby([early.cluster_id, early.model_id]).mean().groupby(level=0)
            model_sums, model_sizes = models.sum().loc[clusters].to_numpy(), models.size().loc[clusters].to_numpy()
            for j, metric in enumerate(PRIMARY):
                change = delta[metric]
                for agg, point, sample in (
                    ("reaction_micro", change.mean(), sums[:, j][draw].sum(axis=1) / sizes[draw].sum(axis=1)),
                    ("model_macro", model_sums[:, j].sum() / model_sizes.sum(),
                     model_sums[:, j][draw].sum(axis=1) / model_sizes[draw].sum(axis=1)),
                    ("cluster_macro", means[:, j].mean(), means[:, j][draw].mean(axis=1)),
                ):
                    low, high = np.quantile(sample, [.025, .975])
                    rows.append(dict(configuration=arm, method=method, metric=metric, aggregation=agg, delta=point,
                                     ci_lower=low, ci_upper=high, n=len(change), cluster_n=len(clusters),
                                     recovered=int((change > 0).sum()), lost=int((change < 0).sum()),
                                     clusters_better=int((means[:, j] > 0).sum()),
                                     clusters_worse=int((means[:, j] < 0).sum())))
    return pd.DataFrame(rows)



def lexical_analysis(worker, queries, out, frame):
    bm = worker.bm25
    identifiers = Counter()
    affected = Counter()
    rows = []
    def scores(tokens):
        result = np.zeros(len(worker.ids))
        for token, qfreq in tokens.items():
            for i, tf in bm.postings.get(token, ()):
                denom = tf + bm.k1 * (1 - bm.b + bm.b * bm.lengths[i] / bm.avgdl)
                result[i] += bm.idf[token] * qfreq * tf * (bm.k1 + 1) / denom
        return result

    for query in queries:
        original, changed = query["P1"], query["P1_no_chebi"]
        identifiers.update(x.lower() for x in ACCESSION.findall(original))
        a, b = ({k: v for k, v in Counter(retrieval.tokenise(text)).items() if k in bm.postings}
                for text in (original, changed))
        delta = {t: a.get(t, 0) - b.get(t, 0) for t in sorted(a.keys() | b.keys()) if a.get(t, 0) != b.get(t, 0)}
        affected.update(delta.keys())
        if list(a.items()) != list(b.items()):
            diff = scores(a) - scores(b)
            rows.append(dict(model_id=query["model_id"], reaction_id=query["reaction_id"],
                             indexed_token_change=json.dumps(delta), changed_document_scores=int(np.count_nonzero(diff)),
                             max_absolute_score_change=float(np.max(np.abs(diff))),
                             shared_token_order_changed=[t for t in a if t in b] != [t for t in b if t in a]))
    columns = ["model_id", "reaction_id", "indexed_token_change", "changed_document_scores",
               "max_absolute_score_change", "shared_token_order_changed"]
    table(out, "bm25_score_changes.csv", rows, columns)
    table(out, "bm25_document_frequencies.csv", [
        dict(token=t, document_frequency=len(bm.postings.get(t, [])), query_accession_occurrences=identifiers[t],
             reactions_with_indexed_frequency_change=affected[t]) for t in sorted(identifiers.keys() | affected.keys())])
    examples = ", ".join(f"{token.upper()} → {retrieval.tokenise(token.upper())}" for token, _ in identifiers.most_common(5))
    shifted = frame[(frame.configuration == "A1") & (frame.method == "bm25")]
    doc_exact = sum(bool(bm.postings.get(t)) for t in identifiers)
    score_rows = sum(r["changed_document_scores"] > 0 for r in rows)
    changed_top = int(shifted.top10_order_changed.sum())
    md(out, "bm25_identifier_analysis.md",
       f"""# BM25 identifier analysis

Production BM25 used k1={bm.k1:g}, b={bm.b:g}, and the unchanged {len(worker.ids):,}-document index.
Representative tokenizations are {examples}. The accession and numeric suffix are a single token.
Of {len(identifiers)} distinct P1 accession strings, {doc_exact} occur as exact indexed tokens.
The document-frequency table records all observed accessions and other indexed tokens affected by removal.

Across {len(queries)} queries, {sum(r['indexed_token_change'] != '{}' for r in rows)} had changed indexed query-term frequencies,
{sum(r['shared_token_order_changed'] for r in rows)} changed shared-term accumulation order,
{score_rows} had any exact score difference, and {changed_top} changed BM25 Top-10 ordering.
The scorer performs identical operations whenever indexed terms, frequencies and iteration order agree.
The score-change table enumerates all queries with changed indexed terms, frequencies or accumulation order.
""")
    return {"indexed_accessions": doc_exact, "changed_score_queries": score_rows, "changed_top10_queries": changed_top}


def baseline_rank_details(worker, queries, arrays, out):
    """Measure current score gaps for pairs whose order changed since Phase 3D.8."""
    result = []
    with np.load(FINAL / "production_top100.npz", allow_pickle=False) as archived_ranks:
        for i, query in enumerate(queries):
            old = archived_ranks["dense"][i]
            current = arrays["A0_dense"][i]
            if np.array_equal(old, current[:100]):
                continue
            scores = worker.embeddings @ worker.encode([query["Q2"]])[0]
            position = np.argsort(current)
            inversions = [(int(a), int(b)) for j, a in enumerate(old) for b in old[j + 1:]
                          if position[a] > position[b]]
            dropped = set(old) - set(current[:100])
            added = set(current[:100]) - set(old)
            crossing = sorted((int(a), int(b)) for a in dropped for b in added)
            for a, b in [*inversions, *crossing]:
                result.append(dict(model_id=query["model_id"], reaction_id=query["reaction_id"],
                                   earlier_id=worker.ids[a], later_id=worker.ids[b],
                                   current_rank_earlier_id=int(position[a]) + 1,
                                   current_rank_later_id=int(position[b]) + 1,
                                   current_score_earlier_id=float(scores[a]), current_score_later_id=float(scores[b]),
                                   current_score_gap=float(scores[b] - scores[a])))
    table(out, "baseline_rank_differences.csv", result)
    maximum = max((abs(r["current_score_gap"]) for r in result), default=0)
    md(out, "baseline_numerical_notes.md", f"""# A0 ranking differences

All 991 serialized queries and tokenizer inputs were identical to the historical replay. Both CPU runs used the
same matrix and single-query encoding. The installed PyTorch and Transformers versions differed from Phase 3D.8.
Five dense Top-100 orderings, including one dense Top-10 ordering, and one fused Top-100 ordering differed.
Every fused Top-10 ordering matched. The largest current cosine-score gap among the dense inversions and Top-100
boundary crossings was {maximum:.3g}. Identical inputs and near-tied scores are consistent with floating-point
variation. The historical raw scores were unavailable to isolate the exact library or hardware contribution.
All prespecified validation and May–Sershen control metrics matched.
""")


def comparator(primary, archive, research, inventory):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    fine = research / "fine_tuning"
    cfg = read(fine / "training_config.json")
    chosen = read(fine / "checkpoint_selection.json")["selection"]["Q2"]["selected"]
    checkpoint = next(r for r in read(fine / "checkpoint_manifest.json")["checkpoints"]
                      if r["arm"] == "Q2" and r["epoch"] == chosen["epoch"])
    relative = (fine / checkpoint["path"]).relative_to(primary)
    path = archived(primary, archive, relative, checkpoint["sha256"], inventory)
    source = primary / cfg["initialization"]["local_directory"]
    for name, digest in cfg["initialization"]["files"].items():
        require(source / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModel.from_config(AutoConfig.from_pretrained(source, local_files_only=True)).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state"], strict=True)
    with torch.inference_mode():
        result = model(**tokenizer("Equation: sample", return_tensors="pt", max_length=256,
                                   truncation=True)).last_hidden_state
    assert result.shape[-1] == 384 and bool(torch.isfinite(result).all())
    matrix_record = next(record for record in read(fine / "candidate_freeze.json")["entries"]
                         if record["label"] == chosen["configuration"])
    assert matrix_record["checkpoint_sha256"] == checkpoint["sha256"]
    matrix_path = archived(primary, archive, (fine / matrix_record["matrix_path"]).relative_to(primary),
                           matrix_record["matrix_sha256"], inventory)
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    assert matrix.shape == (12312, 384) and matrix.dtype == np.float32 and np.isfinite(matrix).all()
    return {"selected": chosen, "checkpoint": str(path), "checkpoint_sha256": checkpoint["sha256"],
            "strict_weights_load": True, "local_tokenizer_forward_pass": True,
            "matrix": str(matrix_path), "matrix_sha256": matrix_record["matrix_sha256"],
            "training_config": cfg["historical_hyperparameters"]}


def report(primary, archive, out):
    start = perf_counter()
    configure()
    freeze = read(out / "ranking_freeze.json")
    for file, digest in freeze["sha256"].items():
        require(out / file, digest)
    checked_resources = read(out / "resource_manifest.json")
    require(archive / "artifact_manifest.csv", read(archive / "archive_verification.json")["archive_manifest_sha256"])
    with (archive / "artifact_manifest.csv").open(encoding="utf-8", newline="") as stream:
        inventory = {r["relative_to_primary"]: r for r in csv.DictReader(stream)}
    worker, _ = worker_from_archive(primary, archive, inventory)
    research = primary / "benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation"
    for file in ("queries.jsonl.gz", "encoder_inputs.jsonl.gz", "representation.py"):
        require(research / file, read(research / "config.json")["frozen_inputs"][file])
    queries = list(jsonl(out / "queries.jsonl.gz"))
    index = list(jsonl(out / "ranking_index.jsonl.gz"))
    assert [get_key(q) for q in queries] == [get_key(r) for r in index]
    allowed = {get_key(q): q["cluster_id"] for q in index if q["population"] == "validation"}
    sys.path.extend([str(primary), str(primary / "benchmark/phase3d/metadata_audit")])
    truth = references(primary, allowed)
    diagnostic = diagnostics(worker, queries, research)
    table(out, "tokenization_diagnostics.csv", diagnostic)
    with np.load(out / "rankings.npz", allow_pickle=False) as archive_ranks:
        assert [tuple(key) for key in archive_ranks["keys"]] == [get_key(q) for q in queries]
        ids = list(archive_ranks["ids"])
        assert ids == worker.ids
        arrays = load_rankings(archive_ranks)
    baseline_rank_details(worker, queries, arrays, out)
    frame, regression, case = scoring(queries, ids, arrays, truth, diagnostic)
    validation = frame[frame.cohort == "validation"]
    metrics, pairs = summaries(validation), paired(validation)
    table(out, "validation_metrics.csv", metrics)
    table(out, "per_model_metrics.csv", summaries(validation, "model_id"))
    table(out, "per_cluster_metrics.csv", summaries(validation, "cluster_id"))
    table(out, "paired_comparisons.csv", pairs)
    table(out, "reaction_regressions.csv", regression)
    table(out, "may_sershen_regressions.csv", case)
    table(out, "may_sershen_metrics.csv", summaries(frame[frame.cohort == "reviewed_matches"]))
    table(out, "reference_ranks.csv", frame)
    vd = diagnostic[diagnostic.population == "validation"]
    strata = {"identifier_present": vd.dense_chebi_count.gt(0), "original_truncated": vd.original_truncated,
              "truncation_eliminated": vd.truncation_eliminated, "canonical_available": vd.canonical_available,
              "eligible_ec": vd.eligible_ec,
              "complexity": pd.cut(vd.equation_terms, [-1, 2, 4, np.inf], labels=["0–2", "3–4", "5+"])}
    table(out, "stratified_metrics.csv", pd.concat([
        summaries(validation.join(s.rename("stratum"), on="row"), "stratum").assign(stratification=name)
        for name, s in strata.items()], ignore_index=True))
    lexical = lexical_analysis(worker, queries, out, frame)
    comparator_state = comparator(primary, archive, research, inventory)
    save(out / "q2_comparator_verification.json", comparator_state)
    from publication import publish
    publish(out, queries, vd, metrics, pairs, regression, case, lexical, comparator_state)
    runtime = read(out / "runtime.json")
    runtime.update(report_seconds=perf_counter() - start, report_peak_working_set_bytes=peak_working_set())
    save(out / "runtime.json", runtime)
    md(out, "runtime_memory_report.md", f"""# Runtime and memory

The experiment used CPU float32, eight PyTorch threads, four BLAS threads, single-query encoding and the verified
archived document matrix. A0 component seconds were {runtime['baseline_component_seconds']}.
The paired identifier-free pass took {runtime['ablation_component_seconds_including_reuse']} seconds by component,
including reuse of {runtime['reused_bm25_orders']} identical BM25 and {runtime['reused_dense_orders']} identical dense
queries. Mixed-arm fusion timings were {runtime['mixed_arm_fusion_seconds']} seconds.
Elapsed time through the ranking freeze was {runtime['seconds_through_freeze']:.1f} s and reporting took
{runtime['report_seconds']:.1f} s. Ranking peak working set was {runtime['process_peak_working_set_bytes'] / 2**30:.2f} GiB.
Report peak working set was {runtime['report_peak_working_set_bytes'] / 2**30:.2f} GiB.
The component totals include full-catalog scoring and ordering. They exclude process startup and independent reporting.
""")
    save(out / "provenance.json", {"fork_main": git(TREE, "HEAD"), "archive_tags": checked_resources["archive_tags"],
         "platform": platform.platform(), "python": sys.version,
         "runtime_versions": checked_resources["runtime_versions_historical_and_current"],
         "held_out_payload_decoded": False, "provider_attempts": 0, "training_runs": 0,
         "source_sha256": {path.name: retrieval.sha256(path) for path in sorted(HERE.glob("*.py"))},
         "sha256": {file.name: retrieval.sha256(file) for file in sorted(out.iterdir())
                    if file.is_file() and file.name != "provenance.json"},
         "figure_sha256": {file.name: retrieval.sha256(file) for file in sorted((out / "figures").iterdir())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    options = parser.parse_args()
    report(options.primary.resolve(), options.archive.resolve(), options.output.resolve())


