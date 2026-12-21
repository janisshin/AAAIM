# Phase 3E.3 offline selector experiment

The May–Sershen plan freezes 22 T1 candidate sets and prepares five selector arms with three independent repeats, for **330 requests**. Every arm uses the same ordered Top-10 evidence. T1 uses the Phase 3B epoch-1 encoder, identifier-free P1 and Q2, and the existing catalog. Phase 3E.2 remains the source for retrieval results and the T3 research comparator.

| Arm | TARGET ChEBI | Canonical names | Reaction-local EC | Abstention clarification |
| --- | --- | --- | --- | --- |
| S0 | Retain | — | — | — |
| S1 | Remove | — | — | — |
| S2 | Remove | Add | — | — |
| S3 | Remove | Add | Add | — |
| S4 | Remove | Add | Add | Add in system instructions |

The three repeats are interleaved across reactions and arms by a frozen seeded permutation within each repeat. The evaluation compares incremental changes in sequence and the full S0–S4 contrast. This sequential design leaves interactions unestimated.

See [field inventory](field_inventory.md), [May–Sershen failure audit](may_sershen_failure_audit.md), [complete payload examples](target_serialization_examples.md), [budget](budget_proposal.md) and [execution protocol](execution_protocol.md). Per-reaction evidence and plan files contain no adjudication labels. Provider responses, evaluation labels and ledgers belong in separate local storage.

Run prepare.py with the original AAAIM checkout as its positional argument, using the existing aaaim interpreter at aaaim/Scripts/python.exe. Pass --output to regenerate a separate set for comparison. Restore the Phase 3E.1 and 3E.2 local artifacts from their verified freezes first. evaluate.py accepts a completed authorized SQLite ledger and a separate reviewed reference map. It emits result tables and PDF/PNG figures only after all planned units have terminal records.

The 163-reaction follow-up is a separate proposed experiment. Its T1 candidate manifests and planning-only cost estimates are in [validation_followup_plan.md](validation_followup_plan.md). No paid inference has been dispatched.

