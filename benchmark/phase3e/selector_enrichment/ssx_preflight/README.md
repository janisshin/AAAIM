# Phase 3E.3 REG-001 preflight

Inference is suspended pending review. The corrected plans are the only plans prepared here for a production-parity run. The earlier local plans and the frozen paid GPT request plan remain byte-for-byte historical artifacts. The earlier plans did not enforce the public SSX gate and are superseded for production-parity evaluation. The paid plan remains withheld.

## Implementation parity

Applied the exact REG-001 code and test delta from the first-parent diff of merged commit ba906649e201096bbad6a9b5ab0d7b581af847ec. The research worktree changes only core/annotation_workflow.py, core/reaction/grounded.py, core/reaction/species_evidence.py and tests/test_public_rrf_grounded.py plus this preflight package. Upstream CI and documentation deltas were outside the integration scope. The merge was fetched read-only and was not merged into the research branch. [Upstream PR #28](https://github.com/sys-bio/AAAIM/pull/28)

The old public workflow accepted include_exchange_reactions but did not forward it to the grounded path. Experimental prepare.py called build_queries directly, with no SSX gate, and the local plan builder transformed the resulting historical request rows. REG-001 forwards the public default of false, and the grounded path preserves a status-only exchange_skipped row when either SBML side has zero species references. Direct build_queries retains its compatibility default of true. The corrected experimental path always supplies false explicitly, gates before a candidate lookup, and reuses only verified T1 evidence for eligible IDs.

## May–Sershen findings

[The 22-row structure audit](may_structure_audit.csv) lists names as stored in SBML, original and assessment reactants, products, modifiers and counts, structural status, reviewed reference status and historical retrieval/request inclusion. Empty name cells reflect the SBML. Both models contain **zero SSX reactions** under REG-001. Moving one enzyme species from reactant to modifier in v1–v20 leaves a nonempty reactant side in every case. v21 and v22 are also two-sided. No eligibility status changed.

All **15 reference-positive** and **seven reviewed no-match** reactions remain eligible. The no-match IDs are v14, v15, v17, v18, v20, v21 and v22. They remain part of selector scoring and may require abstention. The reviewed labels are used for the audit and accounting only. They do not define eligibility or enter the plan. The [skip ledger](exchange_skip_ledger.csv) has a header and zero data rows. Preflight reused evidence without calling BM25, dense retrieval, RRF or any selector. The negative-control test makes a disposable copy of v22 structurally one-sided and verifies that it enters the skip ledger before candidate lookup or any selector request. Upstream REG-001 regressions instrument component calls on one-sided and two-sided examples.

## Corrected plans

110 Qwen and 110 MetaboLLM requests, for 220 total. Each model preserves the first frozen shuffled repeat for the 22 eligible reactions across S0–S4. All prompts, candidate order, hashes, and generation settings carry over. New execution IDs bind each unit to the corrected REG-001 eligibility seal. The manifest records both corrected plan checksums. The tested intake re-evaluates assessment SBML with the production rule, verifies implementation and SBML hashes, and reconstructs the precise eligible plan before admitting its units. This package has no generation entry point.

Estimated sequential runtime from prior smoke timings is **1.14–1.33 h Qwen**, **1.21–1.22 h MetaboLLM**, or **2.36–2.55 h total**. These are extrapolations from two prior smoke calls per model. This preflight made no model calls.

## Future result accounting

Report selector performance on eligible cases, with 15 reference-positive and seven no-match denominators, and report full pipeline outcomes across 22 cases. Deterministic SSX exclusions have their own category and are never valid selector abstentions. For an eligible reaction, keep correct selections, incorrect selections, valid abstentions, schema or evidence-contract failures, and operational failures distinct under the established offline rubric. There are no new measured outcomes. The historical estimates and denominators remain intact.

Reproduce from the original checkout with its existing aaaim Python. Run preflight.py with the original checkout root as its positional argument. Read [manifest.json](manifest.json) and [eligibility_gate.json](eligibility_gate.json) for the exact seals.

