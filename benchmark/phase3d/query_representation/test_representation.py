"""Tests of the frozen tokenizer and experimental representation only."""
import os
from pathlib import Path

import pytest

from run import engine, packet, token_inputs, add_row
from representation import LIMIT, serialize


@pytest.fixture(scope="module")
def installed():
    if not os.environ.get("AAAIM_TEST_ENCODER_DIR"):
        pytest.skip("Set AAAIM_TEST_ENCODER_DIR to the verified local selected encoder")
    return str(Path(os.environ["AAAIM_TEST_ENCODER_DIR"]).resolve())


@pytest.fixture(scope="module")
def tokenizer(installed):
    from transformers import AutoTokenizer
    engine.verify_model_dir(installed)
    return AutoTokenizer.from_pretrained(installed, local_files_only=True)


@pytest.mark.parametrize("words,expected", [(253, 255), (254, 256), (255, 256)])
def test_length_boundary(tokenizer, words, expected):
    full, actual = token_inputs(tokenizer, ["water " * words])
    assert len(full.input_ids[0]) == words + 2
    assert len(actual.input_ids[0]) == expected
    assert actual.input_ids[0][0] == tokenizer.cls_token_id
    assert actual.input_ids[0][-1] == tokenizer.sep_token_id
    assert sum(actual.special_tokens_mask[0]) == 2


def audit(tokenizer, q0, q1):
    count = lambda s: len(tokenizer(s, verbose=False).input_ids)
    reps, canon, managed = serialize(q0, q1, count)
    assert [p.text for p in reps] == [p.text for p in serialize(q0, q1, count)[0]]
    full, actual = token_inputs(tokenizer, [p.text for p in reps])
    return reps, [add_row("test", ("m", "r"), f"Q{i}", p, reps[0], canon, full, actual, i,
                          len(full.input_ids[0]), len(full.input_ids[1]), managed)
                  for i, p in enumerate(reps)]


def test_compact_preserves_both_sides_and_supported_ids(tokenizer):
    q = "Equation: 2 ATP <=> ADP\nParticipants: ATP [species=ATP; ChEBI=CHEBI:1]; ADP [species=ADP; KEGG-compound=C00008]"
    q1 = q + "\nCanonical metabolites: ATP [reactant; stoichiometry=2; canonical=adenosine triphosphate]"
    reps, diagnostic = audit(tokenizer, q, q1)
    assert reps[2].text == reps[3].text
    assert reps[2].text.startswith("Equation: 2 ATP <=> ADP")
    assert "species=ATP" not in reps[2].text and "ATP (adenosine triphosphate)" in reps[2].text
    assert "KEGG-compound=C00008" in reps[2].text and "ChEBI=CHEBI:1" in reps[2].text
    assert diagnostic[2][0]["role_full"] == 2
    assert diagnostic[2][0]["stoich_full"] == 1
    assert diagnostic[2][0]["canonical_full"] == 1


def test_baseline_and_new_truncation_and_canonical_losses(tokenizer):
    base = "Equation: a => b\nParticipants: " + "water " * 270 + "[species=a]; b [species=b]"
    more = "\nCanonical metabolites: a [reactant; stoichiometry=1; canonical=adenosine]"
    _, diagnostic = audit(tokenizer, base, base + more)
    assert diagnostic[1][0]["originally_truncated"]
    assert diagnostic[1][0]["canonical_lost"] == 1
    base = "Equation: a => b\nParticipants: a [species=a]; b [species=b]"
    more = "\nCanonical metabolites: a [reactant; stoichiometry=1; canonical=" + "water " * 260 + "end]"
    _, diagnostic = audit(tokenizer, base, base + more)
    assert diagnostic[1][0]["newly_truncated_by_appending"]
    assert diagnostic[1][0]["canonical_partial"] == 1
    assert diagnostic[3][0]["effective_tokens"] <= LIMIT
    assert diagnostic[3][0]["canonical_partial"] == 0


def test_large_reaction_balanced_complete_records(tokenizer):
    left, right = ([f"{letter}{i}" for i in range(60)] for letter in "ab")
    q0 = ("Equation: " + " + ".join(left) + " => " + " + ".join(right) + "\nParticipants: " +
          "; ".join(f"{sid} [species={sid}]" for sid in left + right))
    q1 = q0 + "\nCanonical metabolites: a0 [reactant; stoichiometry=1; canonical=water]"
    reps, diagnostic = audit(tokenizer, q0, q1)
    assert diagnostic[3][0]["budget_managed"]
    assert diagnostic[3][0]["effective_tokens"] <= LIMIT
    eq = reps[3].text.splitlines()[0]
    lhs, rhs = eq.split("=>")
    assert "a0" in lhs and "b0" in rhs
    assert abs(lhs.count("+") - rhs.count("+")) <= 1


def test_missing_or_ambiguous_names_fall_back(tokenizer):
    q0 = "Equation: a => b\nParticipants: a [species=a; ChEBI=CHEBI:1,CHEBI:2]; b [species=b]"
    reps, diagnostic = audit(tokenizer, q0, q0)
    assert all(p.text == q0 for p in reps)
    assert all(audit_row["canonical_entries"] == 0 for audit_row, _, _ in diagnostic)


def test_shared_identity_is_retained_from_first_visible_role(tokenizer):
    long_term = "water " * 270 + "z"
    q0 = f"Equation: a + {long_term} => a\nParticipants: a [species=a]"
    _, diagnostics = audit(tokenizer, q0, q0)
    fields = diagnostics[0][1]["fields"]
    assert fields["species:a"] == "full"
    assert fields["role:reactant:a:a:1"] == "full"
    assert fields["role:product:a:a:1"] == "lost"


def test_actual_forward_encoder_tensors(tokenizer, installed):
    directory = installed
    worker = object.__new__(engine.ReactionRetriever)
    worker.resources = engine.RetrievalResources("unused", directory)
    worker.model, worker.tokenizer = engine.load_encoder(directory, "cpu")
    batch = ["water", "water " * 280]
    _, expected = token_inputs(tokenizer, batch)
    captured = []
    hook = worker.model.register_forward_pre_hook(lambda _m, _args, kwargs: captured.append(kwargs), with_kwargs=True)
    try:
        vectors = worker.encode(batch)
    finally:
        hook.remove()
    assert vectors.shape == (2, 384) and vectors.dtype.name == "float32"
    for i in range(len(batch)):
        inputs = captured[0]
        size = int(inputs["attention_mask"][i].sum())
        for name, values in packet(expected, i).items():
            assert inputs[name][i, :size].tolist() == values
        assert inputs["input_ids"][i, size:].tolist() == [tokenizer.pad_token_id] * (LIMIT - size)
