"""Build the private offline review bundle from verified case-study freezes."""
from collections import Counter
import json
from pathlib import Path
import sys

from audit_normalization import check, load_json
import prompt13_common as prior
from runner import HERE, MODEL_SHA256, digest, file_sha, write_new

PRIVATE = HERE / "_prompt14a_private"
ASSETS = HERE / "reaction_reviewer"
EVIDENCE = HERE / "prompt14a_verification.json"
START = "855029a6205632088c8d38ca758de13ba5b4d502"


def protected():
    return {path: sha for path, sha in prior.protected().items()
            if not Path(path).is_relative_to(PRIVATE) and not Path(path).is_relative_to(ASSETS)
            and not Path(path).name.startswith(("prompt14a", "test_prompt14a", "reaction_review_preparation_report"))}


def script_json(value):
    # Prevent HTML parser recognition of an embedded closing script tag.
    return json.dumps(value, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")


def make_html(dataset, state):
    from prompt14a_validate import FLAGS
    template = (ASSETS / "template.html").read_text(encoding="utf-8")
    return (template.replace("/* STYLES */", (ASSETS / "review.css").read_text(encoding="utf-8"))
            .replace("/* APPLICATION */", (ASSETS / "review.js").read_text(encoding="utf-8"))
            .replace("{{DATA}}", script_json({"dataset": dataset, "initial": state, "flags": FLAGS})))


def participants(items, model, species, evidence, role):
    rows = []
    for ref in items:
        sid = ref.getSpecies()
        original = model.getSpecies(sid)
        row = {"role": role, "species_id": sid, "name": original.getName(),
               "compartment": original.getCompartment(),
               "stoichiometry": None if role == "modifier" else ref.getStoichiometry(),
               "automated": species[sid],
               "used_as_identity_evidence": bool(evidence.get(sid, {}).get("chebi") or evidence.get(sid, {}).get("kegg_compound"))}
        rows.append(row)
    return rows


def build():
    import subprocess
    from prompt13_evaluate import predictions
    import prompt13_reference as ref
    import prompt12b as selection
    import prompt11_handoff as handoff
    from prompt9_retrieval import S001
    from core.reaction.grounded import validate_evidence
    import libsbml

    prior.setup()
    check(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == START, "Unexpected starting commit")
    before = protected()
    check(not (PRIVATE / "review-dataset.json").exists(), "Review bundle already exists")
    reference = prior.read_evaluation(ref.OUT, "species_reference_mapping", ref.PROOF)
    evaluation = prior.read_evaluation(prior.PRIVATE / "species-evaluation-frozen.json",
        "species_crossreference_evaluation", prior.PRIVATE / "evaluation-freeze-proof.json")
    check(reference["sha256"] == "c53402bf35ced66bec24b5a7509957685f23134cd12033e1df677e9fa6bc75e0"
          and evaluation["sha256"] == "131bea3dbaa521a27e327b041c113e409593d6cf1389c24ba6ba573a49822473"
          and evaluation["payload"]["reference_mapping_parent_sha256"] == reference["sha256"], "Prompt 13 lineage mismatch")
    with prior.evaluation_only():
        _, _, lineage = predictions(reference["payload"])
        check(file_sha(S001) == MODEL_SHA256, "S001 checksum mismatch")
        doc = libsbml.readSBMLFromFile(str(S001))
        model = doc.getModel()
        check((model.getNumSpecies(), model.getNumReactions(), model.getNumCompartments()) == (101, 94, 1), "Source population mismatch")
        parent, hand = handoff.load_handoff()
        check(len(hand["handoff_rows"]) == 101 and sum(r["accepted_annotation"] for r in hand["handoff_rows"]) == 54,
              "Species handoff counts mismatch")
        species = {}
        for row in hand["handoff_rows"]:
            entity = hand["entities"][row["id"]]
            species[row["id"]] = {"normalized_names": entity["normalization"]["names"],
                "predicted_type": entity["predicted_type"], "identifier": row["annotation"],
                "label": row.get("annotation_label", ""), "qualifier": row["qualifier"],
                "outcome": row["handoff_outcome"], "activated": row["accepted_annotation"]}
        retrieved = load_json(selection.a.retrieval.OUT)
        selected = load_json(selection.FINAL)
        ids = [rx.getId() for rx in model.getListOfReactions()]
        check(ids == retrieved["payload"]["population"] == selected["payload"]["population"]
              and len(set(ids)) == 94, "Reaction population or source order mismatch")
        rows = []
        for ordinal, (rx, evidence, checkpoint) in enumerate(zip(model.getListOfReactions(),
                retrieved["payload"]["reactions"], selected["payload"]["requests"], strict=True), 1):
            record = checkpoint["record"]
            answer = record["validation"]["answer"]
            candidates = evidence["selection_candidates"]
            validate_evidence(candidates)
            check(checkpoint["status"] == "terminal" and record["validation"]["status"] == "selected"
                  and not answer["abstain"] and record["ordinal"] == ordinal
                  and rx.getId() == evidence["reaction_id"] == record["request"]["reaction_id"]
                  and digest(candidates) == record["request"]["ordered_evidence_sha256"], "Frozen selection join mismatch")
            chosen = candidates[answer["selected_evidence_rank"] - 1]
            check(chosen["kegg_id"] == answer["predicted_kegg_id"]
                  and chosen["evidence_id"] in answer["supporting_evidence_ids"], "Selected evidence mismatch")
            ev = evidence["query"]["species_evidence"]
            parts = [part for role, items in (("reactant", rx.getListOfReactants()),
                     ("product", rx.getListOfProducts()), ("modifier", rx.getListOfModifiers()))
                     for part in participants(items, model, species, ev, role)]
            check(all(not p["used_as_identity_evidence"] or p["automated"]["identifier"] in
                  ev[p["species_id"]]["chebi"] + ev[p["species_id"]]["kegg_compound"] for p in parts),
                  "Frozen participant evidence mismatch")
            rows.append({"id": rx.getId(), "ordinal": ordinal, "stratum": evidence["stratum"],
                "source": {"name": rx.getName(), "equation": evidence["query"]["reaction_equation"],
                           "reversible": rx.getReversible(), "compartment": rx.getCompartment(),
                           "notes": rx.getNotesString(), "annotation": rx.getAnnotationString(), "participants": parts},
                "candidates": candidates, "selection": answer,
                "provenance": {"query_hashes": evidence["query_hashes"], "request": record["request"],
                               "selection_checkpoint": checkpoint["proof"], "retrieval_record_sha256": digest(evidence)}})
    strata = Counter(row["stratum"] for row in rows)
    check(strata == {"biochemical_transformation": 57, "enzyme_degradation_sink": 37}, "Unexpected strata")
    body = {"schema": "cook-reaction-review-dataset-v1", "case_study": "cook-antotate",
            "source_sha256": MODEL_SHA256, "handoff_seal": parent["sha256"],
            "retrieval_seal": retrieved["sha256"], "selection_seal": selected["sha256"], "reactions": rows}
    dataset = body | {"sha256": digest(body)}
    from prompt14a_validate import initial_state, validate_review
    state = initial_state(dataset)
    validate_review(dataset, state)
    write_new(PRIVATE / "review-dataset.json", dataset)
    write_new(PRIVATE / "initial-review.json", state)
    html = PRIVATE / "reviewer/index.html"
    html.parent.mkdir(parents=True)
    with html.open("x", encoding="utf-8", newline="\n") as sink:
        sink.write(make_html(dataset, state))
    check(protected() == before, "Prior artifacts changed")
    write_new(EVIDENCE, {"starting_commit": START, "dataset_seal": dataset["sha256"],
        "dataset_serialized_sha256": file_sha(PRIVATE / "review-dataset.json"),
        "initial_state_sha256": file_sha(PRIVATE / "initial-review.json"), "html_sha256": file_sha(html),
        "prediction_lineage": lineage, "strata": dict(strata), "reactions": 94, "pending": 94,
        "protected_files_unchanged": len(before), "protected_inventory_sha256": digest(before),
        "inference_calls": 0, "retrieval_calls": 0})
    print(EVIDENCE)


if __name__ == "__main__":
    prior.setup()
    build()
