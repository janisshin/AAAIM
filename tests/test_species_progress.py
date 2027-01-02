import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from core import AnnotationResult, annotate_model
from core import annotation_workflow as workflow
from core.data_types import Recommendation


@pytest.fixture
def model(tmp_path):
    def write(ids):
        species = "".join(
            f'<species id="{sid}" compartment="cell" initialAmount="0" '
            'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
            for sid in ids
        )
        path = tmp_path / "model.xml"
        path.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">'
            '<model id="synthetic"><listOfCompartments>'
            '<compartment id="cell" spatialDimensions="3" size="1" constant="true"/>'
            '</listOfCompartments>'
            + (f"<listOfSpecies>{species}</listOfSpecies>" if species else "")
            + "</model></sbml>",
            encoding="utf-8",
        )
        return str(path)
    return write


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unmocked(*args, **kwargs):
        pytest.fail("Inference and database retrieval must be mocked")

    for name in ("query_llm", "query_llm_message", "get_species_recommendations_direct",
                 "get_species_recommendations_rag"):
        monkeypatch.setattr(workflow, name, unmocked)
    for name in ("chebi", "uniprot", "ncbigene"):
        monkeypatch.setattr(workflow, f"load_{name}_label_dict", dict)


def stream(events, stage, unit):
    return [event for event in events if event["stage"] == stage and event["unit"] == unit]


def counts(events, stage, unit):
    return [(e["state"], e["completed"], e["total"], e["skipped"], e["failed"])
            for e in stream(events, stage, unit)]


def candidates(ids, synonyms, *, database, **kwargs):
    terms = ["1", "2"] if database == "chebi" else ["P12345", "P23456"]
    return [
        Recommendation(id=sid, synonyms=synonyms.get(sid, []),
                       candidates=terms, candidate_names=["first", "second"],
                       match_score=[0.95, 0.85])
        if sid != "s5" else
        Recommendation(id=sid, synonyms=[], candidates=[], candidate_names=[], match_score=[])
        for sid in ids
    ]


@pytest.mark.parametrize("method", ["direct", "rag"])
def test_progress_preserves_output_and_reports_finished_batches(monkeypatch, tmp_path, model, method):
    ids = ["s1", "s2", "s3", "s4", "s5"]
    path = model(ids)
    search = Mock(side_effect=candidates)
    monkeypatch.setattr(workflow, f"get_species_recommendations_{method}", search)
    monkeypatch.setattr(workflow, "query_llm", lambda *a, **kw: "\n".join(
        f"{sid}: CHEBI:2" for sid in ids
    ))
    replies = ['s1: "first"\ns2: "first"', 's3: "first"\ns4: "first"', 's5: "UNK"']
    options = dict(method=method, chunk_size=2, top_k=2, n_return=1, ranking_chunk_size=2)

    def run(prefix, **kwargs):
        monkeypatch.setattr(workflow, "query_llm_message", Mock(
            side_effect=[{"content": reply} for reply in replies]
        ))
        return annotate_model(path, save_to=str(prefix), **options, **kwargs)

    plain = run(tmp_path / "plain")
    assert isinstance(plain, AnnotationResult)
    events = []
    prefix = tmp_path / "observed"
    csv_exists_at_completion = []

    def callback(event):
        events.append(event)
        if event["stage"] == "workflow" and event["state"] == "completed":
            csv_exists_at_completion.append(Path(f"{prefix}_species.csv").is_file())

    observed = run(prefix, progress_callback=callback)
    pd.testing.assert_frame_equal(plain.species_recommendations_df, observed.species_recommendations_df)
    assert (tmp_path / "plain_species.csv").read_bytes() == Path(f"{prefix}_species.csv").read_bytes()
    assert set(observed.species_recommendations_df["annotation"].fillna("")) == {"CHEBI:2", ""}
    assert [item.args[0] for item in search.call_args_list] == [ids, ids]
    assert {e["method"] for e in events} == {method}
    for stage in ("normalization", "ranking"):
        assert [e[1] for e in counts(events, stage, "species")] == [0, 2, 4, 5, 5]
        assert counts(events, stage, "batch") == [
            ("running", 0, 3, 0, 0), ("running", 1, 3, 0, 0),
            ("running", 2, 3, 0, 0), ("running", 3, 3, 0, 0),
            ("completed", 3, 3, 0, 0),
        ]
    assert counts(events, "candidate_retrieval", "species")[-1] == ("completed", 5, 5, 0, 0)
    assert counts(events, "candidate_retrieval", "component")[-1] == ("skipped", 0, 0, 0, 0)
    assert events[-1]["stage"] == "workflow"
    assert events[-1]["state"] == "completed"
    assert csv_exists_at_completion == [True]


def test_auto_search_counts_components_and_multi_database_parent_once(monkeypatch, tmp_path, model):
    path = model(["s1", "s2", "s3", "s4"])
    response = ('s1 (chemical): "first"\n'
                's2 (complex): "protein" (protein); "gene" (gene)\n'
                's3 (complex): "untyped"\ns4 (unknown): "UNK"')
    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {"content": response})
    timeline = []

    def search(ids, *args, **kwargs):
        result = candidates(ids, *args, **kwargs)
        timeline.append((ids, kwargs["database"]))
        return result

    monkeypatch.setattr(workflow, "get_species_recommendations_direct", search)
    events = []

    def callback(event):
        events.append(event)
        if event["stage"] == "candidate_retrieval" and event["unit"] == "species":
            timeline.append(event["completed"])

    annotate_model(path, entity_type="auto", database=["chebi", "uniprot"],
                   save_to=str(tmp_path / "auto"), progress_callback=callback)
    assert timeline == [0, (["s1"], "chebi"), 1, (["s2"], "uniprot"), 2,
                        (["s3"], "chebi"), (["s3"], "uniprot"), 3, 3, 3]
    assert counts(events, "candidate_retrieval", "species")[-1] == ("completed", 3, 4, 1, 0)
    assert counts(events, "candidate_retrieval", "component") == [
        ("running", 0, 2, 0, 0), ("running", 1, 2, 0, 0),
        ("running", 1, 2, 1, 0), ("completed", 1, 2, 1, 0),
    ]
    assert counts(events, "ranking", "species") == [("skipped", 0, None, None, 0)]
    for stage in ("validation", "qualifiers"):
        assert counts(events, stage, "stage_pass") == [("skipped", 0, 0, 0, 0)]


def test_partial_normalization_preserves_fallback(monkeypatch, tmp_path, model):
    path = model(["s1", "s2", "s3"])
    monkeypatch.setattr(workflow, "query_llm_message", Mock(side_effect=[
        {"content": 's1: "first"'}, RuntimeError("provider unavailable"), {"content": 's3: "UNK"'},
    ]))
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", candidates)
    events = []
    result = annotate_model(path, chunk_size=1, progress_callback=events.append,
                            save_to=str(tmp_path / "partial"))
    assert isinstance(result, AnnotationResult)
    for unit in ("species", "batch"):
        assert counts(events, "normalization", unit)[-1] == ("partial", 2, 3, 0, 1)
    assert counts(events, "candidate_retrieval", "species")[-1] == ("completed", 3, 3, 0, 0)


def test_empty_model_has_no_work_and_preserves_legacy_error(model):
    events = []
    frame, metrics = annotate_model(model([]), progress_callback=events.append)
    assert frame.empty
    assert metrics == {"error": "No species found in model"}
    assert counts(events, "normalization", "species") == [("skipped", 0, 0, 0, 0)]
    assert counts(events, "workflow", "stage_pass")[-1] == ("failed", 0, 1, 0, 0)
    assert not stream(events, "candidate_retrieval", "species")


def test_missing_response_fails_normalization_and_workflow(monkeypatch, model):
    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {})
    events = []
    frame, metrics = annotate_model(model(["s1"]), progress_callback=events.append)
    assert frame.empty
    assert metrics == {"error": "No response from LLM"}
    assert counts(events, "normalization", "species")[-1] == ("failed", 0, 1, 0, 1)
    assert events[-1]["stage"] == "workflow" and events[-1]["state"] == "failed"


def test_empty_selection_preserves_legacy_normalization_attempt(monkeypatch, tmp_path, model):
    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {"content": "Reason: empty"})
    events = []
    frame, metrics = annotate_model(model(["s1"]), species_ids=["missing"],
                                    progress_callback=events.append, save_to=str(tmp_path / "empty"))
    assert frame.empty
    assert metrics == {"error": "Failed to parse LLM response"}
    assert counts(events, "normalization", "species")[-1] == ("skipped", 0, 0, 0, 0)
    assert counts(events, "normalization", "batch")[-1] == ("failed", 0, 1, 0, 1)


def test_combined_mode_only_reports_species(monkeypatch, tmp_path, model):
    from core.reaction import grounded

    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {"content": 's1: "first"'})
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", candidates)
    events = []
    snapshots = []

    def run_reactions(*args, **kwargs):
        snapshots.append(list(events))
        return object()

    monkeypatch.setattr(grounded, "annotate_grounded", run_reactions)
    options = dict(reaction_retriever=object(), save_to=str(tmp_path / "both"),
                   progress_callback=events.append)
    path = model(["s1"])
    annotate_model(path, annotate="both", **options)
    assert events == snapshots[-1]
    assert events[-1]["stage"] == "workflow" and events[-1]["state"] == "completed"

    events.clear()
    annotate_model(path, annotate="both", dry_run=True, **options)
    assert counts(events, "workflow", "stage_pass") == [("skipped", 0, 1, 1, 0)]
    assert len(events) == 1

    events.clear()
    annotate_model(path, annotate="reactions", **options)
    assert events == []


@pytest.mark.parametrize("failure_stage", ["candidate_retrieval", "validation", "result_preparation"])
def test_failure_keeps_last_completed_work(monkeypatch, tmp_path, model, failure_stage):
    path = model(["s1"])
    response = json.dumps({"entities": [{"id": "s1", "names": ["first"], "components": []}]})
    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {"content": response})
    monkeypatch.setattr(workflow, "get_species_recommendations_rag", candidates)
    failure = {
        "candidate_retrieval": "get_species_recommendations_rag",
        "validation": "_filter_recommendations_by_chemistry",
    }
    if failure_stage in failure:
        monkeypatch.setattr(workflow, failure[failure_stage], Mock(side_effect=OSError("test failure")))
        prefix = tmp_path / "test"
    else:
        prefix = tmp_path / "missing directory" / "test"
    events = []
    with pytest.raises(OSError):
        annotate_model(path, method="rag", validation=True, progress_callback=events.append,
                       save_to=str(prefix))
    assert counts(events, "candidate_retrieval", "species")[-1] == (
        ("failed", 0, 1, 0, 0) if failure_stage == "candidate_retrieval"
        else ("completed", 1, 1, 0, 0)
    )
    failure_unit = "species" if failure_stage == "candidate_retrieval" else "stage_pass"
    assert counts(events, failure_stage, failure_unit)[-1][0] == "failed"
    if failure_stage == "result_preparation":
        assert counts(events, "validation", "stage_pass")[-1] == ("completed", 1, 1, 0, 0)
    assert events[-1]["stage"] == "workflow" and events[-1]["state"] == "failed"


def test_callback_exception_is_logged_and_annotation_continues(monkeypatch, tmp_path, caplog, model):
    monkeypatch.setattr(workflow, "query_llm_message", lambda *a, **kw: {"content": 's1: "first"'})
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", candidates)
    events = []

    def callback(event):
        events.append(event.copy())
        event.clear()
        if len(events) == 1:
            raise ValueError("observer failed")

    result = annotate_model(model(["s1"]), save_to=str(tmp_path / "callback"), progress_callback=callback)
    assert isinstance(result, AnnotationResult)
    assert "Species progress callback failed" in caplog.text
    assert counts(events, "workflow", "stage_pass") == [
        ("running", 0, 1, 0, 0), ("completed", 1, 1, 0, 0),
    ]
