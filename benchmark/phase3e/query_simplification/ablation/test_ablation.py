"""Regression cases for the experimental serialization and saved retrieval."""
import numpy as np
import pytest
from transformers import AutoTokenizer

from evaluate_ablation import ARMS, load_rankings
from run_ablation import (ACCESSION, FINAL, HERE, METHODS, TREE, get_key, jsonl, read,
                          require, retrieval, without_chebi)
from core.reaction.query_enrichment import ECClaim, ReactionContext, chemical_participant


def evidence(name, chebi=(), direct=(), conflict=()):
    return {"name": name, "chebi": chebi, "kegg_compound": direct, "conflicting_identifiers": conflict}


@pytest.mark.parametrize(("before", "after"), [
    ("X [species=x; ChEBI=CHEBI:1,CHEBI:2; KEGG-compound=C00001]", "X [species=x; KEGG-compound=C00001]"),
    ("x (water) [ChEBI=CHEBI:15377]", "x (water)"),
    ("x (water) [ChEBI=CHEBI:15377; KEGG-compound=C00001]", "x (water) [KEGG-compound=C00001]"),
    ("X [species=x; ChEBI=CHEBI:1]; Y [species=y]", "X [species=x]; Y [species=y]"),
    ("Equation: 2 x <=> y\nParticipants: X [species=x]", "Equation: 2 x <=> y\nParticipants: X [species=x]"),
    ("Equation: x -> y\nParticipants:", "Equation: x -> y\nParticipants:"),
])
def test_only_serialized_identifiers_are_removed(before, after):
    text, positions = without_chebi(before, return_positions=True)
    assert text == without_chebi(before) == after
    assert "".join(before[p] for p in positions) == after
    assert without_chebi(text) == after


def test_lookup_and_mapping_precede_identifier_removal():
    labels = {"1": "first canonical", "3": "conflicting canonical"}
    mapping = {"CHEBI:1": "C00001", "CHEBI:3": "C00003"}
    single = evidence("X", ("CHEBI:1",))
    ambiguous = evidence("Y", ("CHEBI:2", "CHEBI:3"))
    conflicting = evidence("Z", ("CHEBI:3",), ("C00004",))
    first, second, third = [chemical_participant(s, role, coefficient, "", ev, labels, mapping)
                            for s, role, coefficient, ev in (("x", "reactant", 2, single),
                              ("y", "reactant", 1, ambiguous), ("z", "product", 1, conflicting))]
    assert first.canonical == "first canonical" and first.compounds == ("C00001",)
    assert second.ambiguous and not second.canonical and not second.compounds
    assert third.conflict and not third.canonical and not third.compounds
    ec = ECClaim("1.2.3.4", "reaction_cvterm", "", "", "")
    excluded_ec = ECClaim("1.2.3.5", "reaction_cvterm", "", "confirmed_target_derived", "")
    context = ReactionContext((first, second, third), (ec, excluded_ec))
    base = ("Equation: 2 x + y <=> z\nParticipants: X [species=x; ChEBI=CHEBI:1]; "
            "Y [species=y; ChEBI=CHEBI:2,CHEBI:3]; Z [species=z; ChEBI=CHEBI:3; KEGG-compound=C00004]")
    p1, q2 = context.retrieval_queries(base)
    p1_short, q2_short = map(without_chebi, (p1, q2))
    assert (p1, q2) == context.retrieval_queries(base)
    assert single["chebi"] == ("CHEBI:1",)
    assert "Mapped compounds: x [reactant; stoichiometry=2; KEGG-compound=C00001]" in p1_short
    assert "X (first canonical) [species=x]" in q2_short
    assert "conflicting canonical" not in q2_short
    assert "KEGG-compound=C00004" in p1_short and "KEGG-compound=C00004" in q2_short
    assert "EC=1.2.3.4" in p1_short and "EC=1.2.3.5" not in p1_short
    for query in (p1_short, q2_short):
        assert query.startswith("Equation: 2 x + y <=> z\n")
        assert not ACCESSION.search(query)


def test_actual_tokenizer_and_historical_serialization():
    fixture = read(HERE / "resource_manifest.json")
    encoder = fixture["encoder_path"]
    retrieval.verify_model_dir(encoder)
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    diagnostic = read(HERE / "baseline_verification.json")
    assert diagnostic["status"] == "passed" and diagnostic["query_and_tokenizer_parity"]["checked"] == 991
    queries = list(jsonl(HERE / "queries.jsonl.gz"))
    long = max(queries, key=lambda r: len(r["Q2"]) - len(r["Q2_no_chebi"]))
    before = tokenizer(long["Q2"], verbose=False, return_offsets_mapping=True)
    after = tokenizer(long["Q2_no_chebi"], verbose=False, return_offsets_mapping=True)
    limit = tokenizer(long["Q2_no_chebi"], truncation=True, max_length=256, return_offsets_mapping=True)
    assert len(before.input_ids) > len(after.input_ids) and len(before.input_ids) > 256
    assert len(limit.input_ids) <= 256 and len(limit.offset_mapping) == len(limit.input_ids)
    for row in queries:
        for field in ("P1", "Q2"):
            original, modified = row[field], row[f"{field}_no_chebi"]
            assert without_chebi(original) == modified
            assert not ACCESSION.search(modified)
            if not ACCESSION.search(original):
                assert original == modified


def test_document_configuration_and_ranking_freeze():
    from pathlib import Path

    pinned = read(FINAL / "selected_method.json")
    experimental = read(HERE / "experiment_config.json")["retrieval"]
    assert experimental == retrieval.CONFIG == {name: pinned[name] for name in retrieval.CONFIG}
    resource = read(HERE / "resource_manifest.json")
    require(Path(resource["catalog_path"]), retrieval.CATALOG_SHA256)
    require(Path(resource["matrix_path"]), read(FINAL / "resource_manifest.json")["matrix_sha256"])
    frozen = read(HERE / "ranking_freeze.json")
    for file, checksum in frozen["sha256"].items():
        require(HERE / file, checksum)
    with np.load(HERE / "rankings.npz", allow_pickle=False) as stream:
        arrays = load_rankings(stream)
        assert len(stream["ids"]) == frozen["depth"] == 12312
        assert list(map(tuple, stream["keys"])) == [get_key(r) for r in jsonl(HERE / "ranking_index.jsonl.gz")]
        assert all(arrays[f"{arm}_{m}"].shape == (991, 12312) for arm in ARMS for m in METHODS)
        for method in METHODS:
            np.testing.assert_array_equal(arrays[f"A0_{method}"], arrays[f"A1_{method}"])
            np.testing.assert_array_equal(arrays[f"A2_{method}"], arrays[f"A3_{method}"])

