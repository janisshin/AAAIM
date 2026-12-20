"""Freeze the REG-001 population by verified reuse, without retrieval or inference."""

from collections import Counter
from contextlib import ExitStack, contextmanager
import json
import lzma
import pickle
import subprocess
import sys
from unittest.mock import patch

from audit_normalization import check, load_json
from local_qwen import QwenSession, offline
from prompt10b_identity import S001
import prompt11_handoff as handoff
from prompt11_recovery import prediction_resources, read_checkpoints, read_frozen
import prompt11_run as historical_retrieval
from prompt12a_persistence import request_binding
from prompt12a_support_probe import positional_support_schema
import prompt12b as historical_selection
from prompt12b_persistence import SelectionCheckpoints, classify
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, validate, write_new


START = "cb264ecd98f6b7f4c5e2aab3014e4143dccfec5d"
REG001 = "ba906649e201096bbad6a9b5ab0d7b581af847ec"
PATCH_HEAD = "276414364aa6e30ed923e4eed3fd3822f592f8fe"
PRIVATE = HERE / "_prompt14b3_private"
OUTPUTS = {
    "baseline": "reaction-baseline-reg001-frozen.json",
    "structure": "structural-filter-audit.json",
    "equivalence": "eligible-equivalence-audit.json",
}
KIND = "reaction_baseline_reg001_frozen"
ZERO_CALLS = dict.fromkeys(("retrieval", "dense_encoding", "ranking", "selection_request", "selection_execution"), 0)
AUDIT = historical_retrieval.audit
SIZING = historical_selection.a
STATUS_GROUPS = {
    "selected": "llm_selection",
    "abstained": "llm_biological_abstention",
    "invalid_json": "invalid_model_response",
    "schema_invalid": "invalid_model_response",
    "candidate_schema_invalid": "invalid_model_response",
    "evidence_noncompliant": "invalid_model_response",
    "incomplete": "invalid_model_response",
    "provider_error": "provider_or_runtime_failure",
    "context_budget_rejected": "provider_or_runtime_failure",
}


def corrected_queries(source, accepted_rows, population):
    """Use the production policy and return its rows in the original model order."""
    import pandas as pd
    from core.reaction.species_evidence import build_queries

    built = build_queries(str(source), pd.DataFrame(accepted_rows), include_exchange_reactions=False)
    by_id = {row["reaction_id"]: row for row in built}
    check(len(built) == len(by_id) == len(population) and set(by_id) == set(population),
          "Corrected production query population differs from source")
    return [by_id[rid] for rid in population]


def route(queries, verify_eligible):
    """Exclude before asking for any historical retrieval or selection inputs."""
    for ordinal, query in enumerate(queries, 1):
        if query.get("exchange_skipped"):
            check(set(query) == {"reaction_id", "display_name", "exchange_skipped"},
                  "Excluded production row contains query data")
            yield {"reaction_id": query["reaction_id"], "status": "exchange_skipped",
                   "outcome": "deterministic_structural_exclusion", "predicted_kegg_id": None,
                   "biological_abstain": None, "provenance": {"origin": "production_one_sided_filter",
                   "source_ordinal": ordinal, "invocations": ZERO_CALLS}}, None
        else:
            yield verify_eligible(ordinal, query)


@contextmanager
def verification_only():
    from core.reaction import grounded, retrieval
    from transformers import AutoModel, AutoModelForCausalLM, GenerationMixin

    def forbidden(*args, **kwargs):
        raise PermissionError("Prompt 14B.3 forbids biological retrieval, model loads and inference")

    with offline(), ExitStack() as stack:
        for owner, names in (
            (grounded, ("execute_payload", "load_retriever", "annotate_grounded")),
            (retrieval, ("load_encoder", "load_retriever", "fusion", "evidence_for")),
            (retrieval.BM25, ("rank",)),
            (retrieval.ReactionRetriever, ("__init__", "retrieve", "encode", "dense_ranking")),
            (QwenSession, ("load", "generate")),
            (AutoModel, ("from_pretrained",)),
            (AutoModelForCausalLM, ("from_pretrained",)),
            (GenerationMixin, ("generate",)),
            (AUDIT, ("components",)),
            (historical_retrieval, ("execute", "cached_worker")),
        ):
            for name in names:
                stack.enter_context(patch.object(owner, name, forbidden))
        yield


def assert_reg001_scope():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO)

    revision = git("rev-parse", "HEAD").decode().strip()
    check(git("branch", "--show-current").decode().strip() == "benchmark/cook-antotate-case-study",
          "Wrong Cook–Antotate branch")
    check(git("merge-base", START, revision).decode().strip() == START, "Starting commit lineage differs")
    paths = git("diff", "--name-only", PATCH_HEAD + "^", PATCH_HEAD).decode().splitlines()
    # annotation_workflow.py has different surrounding code on the target branch.
    # Comparing zero-context hunks by content validates the exact patch despite line offsets.
    def edits(delta):
        return [line for line in delta.splitlines() if line.startswith((b"+", b"-"))
                and not line.startswith((b"+++", b"---"))]

    for path in paths:
        upstream = git("diff", "--no-color", "--unified=0", PATCH_HEAD + "^", PATCH_HEAD, "--", path)
        local = git("diff", "--no-color", "--unified=0", START, "--", path)
        if local:
            check(edits(upstream) == edits(local), f"Unexpected REG-001 edit: {path}")
        else:
            check(path.startswith(".github/") and (REPO / path).read_bytes().splitlines() ==
                  git("show", f"{PATCH_HEAD}:{path}").splitlines(), f"Missing REG-001 path: {path}")
    unchanged_core = set(git("diff", "--name-only", START, "--", "core").decode().splitlines())
    check(unchanged_core == {path for path in paths if path.startswith("core/")}, "Unrelated production changes")
    return {"starting_commit": START, "upstream_merge_commit": REG001, "upstream_patch_head": PATCH_HEAD,
            "integrated_paths": paths, "integrated_source_sha256": {p: file_sha(REPO / p) for p in paths}}


def protected():
    """Hash historical files and evaluation artifacts without reading evaluation content."""
    from prompt14b2_reference import protected as earlier, SOURCE, PRELIMINARY

    names = ("pcbi.1014227.s001.txt", "pcbi.1014227.s004.txt", "pcbi.1014227.s005.sbml",
             "cook_antotate_reaction_reference_annotations.csv")
    paths = [SOURCE / name for name in names]
    paths.extend([PRELIMINARY, S001])
    paths.extend(p for p in (HERE / "_prompt14b2_private").glob("*") if p.is_file())
    for root in (HERE / "_local_deps", HERE.parent / "metadata_audit"):
        paths.extend(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return earlier(paths)


def load_history():
    handoff_artifact, accepted = handoff.load_handoff()
    check((handoff_artifact["sha256"], file_sha(handoff.OUT)) == SIZING.HANDOFF, "Species handoff changed")
    run = historical_retrieval
    retrieval_manifest, retrieval_approval, retrieval_proof = map(
        load_json, (run.MANIFEST, run.APPROVAL, run.RUN / "freeze-proof.json"))
    historical, retrieved = read_frozen(
        run.OUT, model_sha256=MODEL_SHA256, algorithm_sha256=handoff_artifact["algorithm_sha256"],
        parent_sha256=handoff_artifact["sha256"], serialized_sha256=SIZING.FROZEN[1])
    check(historical["sha256"] == SIZING.FROZEN[0] == retrieval_proof["canonical_seal"]
          and retrieval_approval["approved"] and retrieval_approval["contract"] == retrieval_manifest
          and digest(retrieval_manifest) == retrieval_approval["contract_sha256"] == retrieved["approval_sha256"]
          and all(file_sha(HERE / name) == sha for name, sha in retrieval_manifest["code_sha256"].items()),
          "Historical retrieval approval, implementation or seal changed")
    check(read_checkpoints(run.RUN, retrieved["population"]) == retrieved["reactions"]
          and digest(retrieved["reactions"]) == retrieval_proof["ordered_checkpoint_records_sha256"],
          "Historical retrieval checkpoint records differ")
    current = AUDIT.source_resources()
    previous = retrieval_manifest["resource_identity"]
    check({k: v for k, v in current.items() if k != "source_sha256"} ==
          {k: v for k, v in previous.items() if k != "source_sha256"}, "Retrieval resources or runtime changed")
    changed = {path for path, sha in current["source_sha256"].items() if previous["source_sha256"][path] != sha}
    check(changed == {"core/reaction/grounded.py", "core/reaction/species_evidence.py"}
          and prediction_resources(previous) == retrieved["resources"], "Unexpected retrieval implementation change")
    matrix = AUDIT.PRIVATE / "documents.npy"
    matrix_meta = load_json(AUDIT.PRIVATE / "matrix-manifest.json")
    check(file_sha(matrix) == matrix_meta["matrix_sha256"] == retrieval_manifest["document_matrix_sha256"]
          == retrieved["initialization"]["fresh_matrix_sha256"] and matrix_meta["resources"] == previous
          and matrix_meta["index_sha256"] == retrieved["initialization"]["bm25_index_sha256"]
          and matrix_meta["corpus_sha256"] == retrieved["initialization"]["bm25_corpus_sha256"],
          "Historical matrix, lexical index or corpus binding changed")
    selection = historical_selection
    contract, approved = selection.contract(), load_json(selection.APPROVAL)
    selected = load_json(selection.FINAL)
    final_proof = load_json(selection.EVIDENCE / "final_verification.json")["freeze"]
    selected_payload = validate(selected, "reaction_selection_frozen", MODEL_SHA256, historical["algorithm_sha256"])
    check(approved["approved"] and approved["contract"] == contract
          and digest(contract) == approved["contract_sha256"] == selected_payload["contract_sha256"]
          and selected["parent_sha256"] == historical["sha256"]
          and selected["sha256"] == final_proof["canonical_seal"]
          and file_sha(selection.FINAL) == final_proof["serialized_sha256"]
          and selected_payload["completion"] == "complete"
          and selected_payload["population"] == retrieved["population"]
          and digest(selected_payload["requests"]) == selected_payload["ordered_checkpoint_digest"]
          == final_proof["ordered_checkpoint_digest"], "Historical selection approval or seal changed")
    cp = SelectionCheckpoints(selection.RUN, contract)
    prepared = load_json(selection.PRIVATE / "requests.private.json")
    parents = {
        "species_handoff": dict(zip(("canonical_seal", "serialized_sha256"), SIZING.HANDOFF)),
        "retrieval": dict(zip(("canonical_seal", "serialized_sha256"), SIZING.FROZEN)),
        "selection": final_proof,
        "retrieval_approval_sha256": retrieval_approval["contract_sha256"],
        "selection_approval_sha256": approved["contract_sha256"],
    }
    return accepted, retrieved, selected_payload, contract, prepared, cp, parents, retrieval_manifest


def check_eligible(ordinal, query, old, selected, prepared, cp, manifest, catalog, dense_tokenizer, qwen):
    rid = query["reaction_id"]
    check(old["reaction_id"] == rid and digest(old["query"]) == digest(query), f"{rid}: reaction/evidence/query differs")
    source = manifest["queries"][ordinal - 1]
    check(source["reaction_id_sha256"] == digest(rid)
          and all(source[k] == v for k, v in (old["query_hashes"] | old["diagnostics"]).items()),
          f"{rid}: historical query binding differs")
    enriched = query["query_enrichment"]
    dense_tokens = dense_tokenizer([enriched["dense_query"]], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt")["input_ids"][0].tolist()
    check(digest(dense_tokens) == source["dense_token_ids_sha256"], f"{rid}: dense tokenizer changed")
    evidence = old["selection_candidates"]
    check(len(evidence) == 10 and all(
        all(item[k] == str(catalog[item["kegg_id"]].get(k.upper()) or "") for k in
            ("name", "definition", "equation", "enzyme", "rclass", "brite")) for item in evidence),
        f"{rid}: catalog evidence changed")
    messages, original, _, _ = SIZING.transport(old | {"query": query})
    schema = positional_support_schema(original, evidence)
    rendered, encoded, count = qwen.encode(messages, SIZING.OUTPUT)
    binding = request_binding(reaction_id=rid, messages=messages, rendered=rendered, original=original,
                              candidates=evidence, input_tokens=count, candidate_schema=schema)
    check(prepared == {"binding": binding, "messages": messages, "original": original,
                       "schema": schema, "stratum": old["stratum"]}
          and binding == cp.contract["requests"][ordinal - 1], f"{rid}: Qwen request, tokens or schema changed")
    state = cp.read(ordinal)
    check(state == selected and state["status"] == "terminal", f"{rid}: sealed selection checkpoint differs")
    record = state["record"]
    raw, saved = record["transport"], record["validation"]
    repeated = classify(raw, original, evidence, schema)
    fingerprints = raw["stop"] != "eos" or (
        raw.get("messages_sha256") == binding["messages_sha256"]
        and raw.get("rendered_sha256") == binding["rendered_sha256"]
        and raw.get("schema_sha256") == binding["candidate_schema_sha256"]
        and raw["usage"].get("input_tokens") == count)
    check(fingerprints and saved == (repeated | {"transport_fingerprints_valid": True}),
          f"{rid}: stored response or transport bindings differ")
    status = saved["status"]
    check(status in STATUS_GROUPS, f"{rid}: unknown historical response status {status}")
    answer = saved.get("answer") or {}
    proof = {"reaction_id": rid, "source_ordinal": ordinal, "verdict": "equivalent",
             "representation_sha256": digest(query["reaction_equation"]),
             "species_evidence_sha256": digest(query["species_evidence"]),
             "lexical_query_sha256": digest(enriched["bm25_query"]), "dense_query_sha256": digest(enriched["dense_query"]),
             "dense_token_ids_sha256": digest(dense_tokens), "qwen_token_ids_sha256": digest(encoded.input_ids[0].tolist()),
             "qwen_token_comparison": "identical rendered input and frozen tokenizer identity; historical token count matches",
             "binding": binding, "retrieval_record_sha256": digest(old), "selection_checkpoint_sha256": digest(state)}
    baseline = {"reaction_id": rid, "status": status, "outcome": STATUS_GROUPS[status],
                "predicted_kegg_id": answer.get("predicted_kegg_id"),
                "biological_abstain": answer.get("abstain") if status in {"selected", "abstained"} else None,
                "provenance": {"origin": "verified_historical_reuse", "source_ordinal": ordinal,
                               "retrieval_record_sha256": digest(old), "selection_checkpoint_sha256": digest(state)},
                "retrieval": old, "selection": state}
    return baseline, proof


def construct(verify=False):
    import libsbml
    from transformers import AutoTokenizer

    integrity, patch_info = protected(), assert_reg001_scope()
    check(file_sha(S001) == MODEL_SHA256, "S001-derived prediction input changed")
    check(integrity[str(REPO.parents[2] / "benchmark/case_studies/cook_antotate/cook_antotate_reaction_reference_annotations.csv")]
          == "f186c6a491f703fde47fe4cf5c45e16baddb0c46f862af2d98a6e3a5028e5202", "Local reference export changed")
    document = libsbml.readSBMLFromFile(str(S001))
    model = document.getModel()
    check(model is not None and not any(x.isSetAnnotation() for x in [model, *model.getListOfAllElements()]),
          "Expected unannotated S001-derived input")
    reactions = list(model.getListOfReactions())
    population = [reaction.getId() for reaction in reactions]
    with verification_only():
        accepted, retrieved, selected, contract, prepared, cp, parents, manifest = load_history()
        check(population == retrieved["population"] and len(prepared) == len(population),
              "Historical population or order changed")
        queries = corrected_queries(S001, accepted["handoff_rows"], population)
        structure = [{"reaction_id": r.getId(), "ordinal": i, "reactants": r.getNumReactants(),
                      "products": r.getNumProducts(), "status": "exchange_skipped" if q.get("exchange_skipped") else "eligible",
                      "invocations": ZERO_CALLS | {"selection_request": 0 if q.get("exchange_skipped") else 1}}
                     for i, (r, q) in enumerate(zip(reactions, queries, strict=True), 1)]
        check(all((not row["reactants"] or not row["products"]) == (row["status"] == "exchange_skipped")
                  for row in structure), "Production skip result differs from SBML side counts")
        counts = Counter(row["status"] for row in structure)
        check(len(structure) == 94 and counts == {"eligible": 57, "exchange_skipped": 37}, "Structural counts differ")
        with lzma.open(AUDIT.CATALOG, "rb") as catalog_stream:
            catalog = pickle.load(catalog_stream)  # load_history verifies the frozen catalog SHA
        dense_tokenizer = AutoTokenizer.from_pretrained(AUDIT.ENCODER, local_files_only=True)
        qwen = SIZING.TokenizerOnly(REPO, historical_selection.CONFIG, lambda *args, **kwargs: None, "reaction_selection")
        qwen.prepare()

        failures = []

        def compare(ordinal, query):
            offset = ordinal - 1
            old = retrieved["reactions"][offset]
            try:
                check(reactions[offset].toSBML() == old["original_source_reaction_xml"],
                      f"{query['reaction_id']}: original SBML reaction XML differs")
                return check_eligible(ordinal, query, old, selected["requests"][offset], prepared[offset],
                                      cp, manifest, catalog, dense_tokenizer, qwen)
            except (RuntimeError, ValueError, KeyError, IndexError, OSError) as exc:
                failures.append({"reaction_id": query["reaction_id"], "reason": str(exc)})
                return None, None

        outcomes = list(route(queries, compare))
        check(not failures, "Reuse gate failed; no retrieval or inference authorized: " + json.dumps(failures))
        rows, proofs = zip(*outcomes, strict=True)
        equivalence = [item for item in proofs if item is not None]
        check(len(equivalence) == 57 and [row["reaction_id"] for row in equivalence] ==
              [row["reaction_id"] for row in structure if row["status"] == "eligible"]
              and not qwen.attempts and qwen.model is None, "Eligible order or no-inference boundary changed")
    config = {"include_exchange_reactions": False, "retrieval_configuration": AUDIT.CONFIG,
              "selection_configuration": historical_selection.CONFIG,
              "retrieval_resource_manifest_sha256": digest(manifest["resource_identity"]),
              "selection_contract_sha256": digest(contract)}
    outcome_counts = dict(Counter(row["outcome"] for row in rows))
    sealed = seal(KIND, MODEL_SHA256, {"baseline_id": "cook-antotate-phase3d-reg001-reuse-v1",
        "population": population, "rows": list(rows), "parents": parents, "reg001": patch_info,
        "configuration": config, "outcome_counts": outcome_counts, "new_predictions": 0,
        "structural_audit_sha256": digest(structure), "equivalence_audit_sha256": digest(equivalence)},
        parent_sha256=parents["selection"]["canonical_seal"], algorithm_sha256=digest(config))
    artifacts = {"baseline": sealed, "structure": structure, "equivalence": equivalence}
    for key, artifact in artifacts.items():
        path = PRIVATE / OUTPUTS[key]
        if not verify:
            write_new(path, artifact)
        check(digest(load_json(path)) == digest(artifact), f"{key}: corrected readback mismatch")
    check(validate(load_json(PRIVATE / OUTPUTS["baseline"]), KIND, MODEL_SHA256, digest(config)) == sealed["payload"],
          "Corrected seal failed verification")
    check(protected() == integrity, "Protected artifacts changed")
    summary = {"baseline_id": sealed["payload"]["baseline_id"], "source_reactions": len(population),
               **counts, "equivalent_eligible": len(equivalence), "reused_predictions": len(equivalence),
               "new_predictions": 0, "excluded_invocations": ZERO_CALLS,
               "eligible_invocations": ZERO_CALLS | {"selection_request": len(equivalence)},
               "outcomes": outcome_counts,
               "historical_artifacts": parents, "reg001": patch_info, "configuration": config,
               "protected_files_verified": len(integrity), "protected_inventory_sha256": digest(integrity),
               "canonical_seal": sealed["sha256"],
               "private_artifacts": {name: {"path": f"_prompt14b3_private/{filename}",
                    "sha256": file_sha(PRIVATE / filename)} for name, filename in OUTPUTS.items()}}
    return summary


if __name__ == "__main__":
    check(sys.argv[1:] in (["--freeze"], ["--verify"]), "Specify --freeze or --verify")
    AUDIT.setup()
    verify = sys.argv[1] == "--verify"
    if not verify:
        check(not any((PRIVATE / filename).exists() for filename in OUTPUTS.values()), "Refusing baseline overwrite")
    summary = construct(verify)
    summary_path = HERE / "corrected_reaction_baseline_verification.json"
    if verify:
        check(load_json(summary_path) == summary, "Public aggregate differs")
    else:
        write_new(summary_path, summary)
    print(json.dumps(summary, indent=2))
