# Prompt 11 species handoff — activated and frozen

Checkpoint date: December 5, 2026, America/Los_Angeles. The user explicitly
authorized activation in Prompt 11. This checkpoint succeeded; the subsequent
reaction retrieval freeze failed, as described in the [retrieval report](reaction_retrieval_report.md).

The existing primary `aaaim` environment successfully loaded libSBML 5.21.1.
S001 still parses as 101 species, 94 reactions and one compartment, without
annotations. Runtime/checkpoint/dependency verification from Prompt 10C was
reused and checked; nothing was installed or replaced. All 101 protected prior
prediction, approval, journal, evaluation and configuration files remained
unchanged. Production `core/` and `utils/` were not modified.

## Immutable inputs and lineage

| Parent | Canonical seal |
|---|---|
| Normalization | `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830` |
| Species retrieval | `b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4` |
| Provisional ranking | `c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5` |
| Identity support | `e2125a5ce1c94a407956d79000ce8a9adcdb2c054b58ada601f9d8e8cb6e1fce` |
| Qualifier assessment; direct handoff parent | `eeb7ed1aa75cc4b1ea5467e586e91e3dadb0cb9c8319238637d505299926cb25` |

Qualifier-parent serialized SHA-256:
`ebefaaa39dcbd350c2b54e960f731b4efe4cd363410e3967e8006e33a9331d44`.
Derived S001 SBML SHA-256:
`9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.
Original S001 Antimony SHA-256:
`b32e7e8cfe755aea356dad5df5b8c812c0c04856ddcfb8ef906c6d5c7f5d01e5`.

## Activation outcomes

| Outcome | Species |
|---|---:|
| Supported chemical identity, validated `is`, activated | 54 |
| Explicit unresolved identity | 2 |
| Taxonomy blocked | 39 |
| Chemical retrieval miss | 5 |
| Unknown classification | 1 |
| Total retained | 101 |

The new artifact preserves complete Prompt 10C entity records, including IDs,
normalization, effective types, selected identifiers, retrieval ranks,
selection/bypass provenance, support/qualifier decisions and validation state.
Only handoff authorization and acceptance metadata are added. The 47 excluded
species receive explicit blank annotations and qualifier abstention rows.
There was no new species prediction, candidate substitution or manual correction.
Acceptance means automated validation-policy acceptance, not independent
biological verification.

The adapter supplies **all 101 IDs** through the existing production dataframe
interface. Production evidence extraction reproduces exactly the 54 accepted
identities. Component assertions, `hasPart`, non-identity relationships,
unresolved support and qualifier abstention cannot enter the active chemical
evidence. Supplying blank rows prevents native-SBML fallback. Tests demonstrate
this even with synthetic annotated SBML. Unannotated participant names and
equations remain in production queries. S001 was never overwritten.

| Evidence coverage | All reactions | Transformations | Degradation sinks |
|---|---:|---:|---:|
| Some eligible participant evidence | 57/94 | 57/57 | 0/37 |
| No eligible participant evidence | 37/94 | 0/57 | 37/37 |
| Complete eligible participant evidence | 0/94 | 0/57 | 0/37 |
| Eligible participant incidences | 272/380 | 272/343 | 0/37 |

Incidences count unique reactant/product species per reaction, excluding
modifiers. No eligibility discrepancy from Prompt 10C was observed.

## Frozen checkpoint

Local paths, relative to this staged directory:

- `_runs/prompt11-species-handoff/accepted-species-handoff.json`
- `_runs/prompt11-species-handoff/species-handoff-review.csv` — all 101 species.
- `_runs/prompt11-species-handoff/freeze-proof.json`
- `_approvals/species-handoff.prompt11.json` — exact configuration, source and test hashes.

Canonical seal:
`5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`.

Serialized SHA-256:
`6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0`.

Review-table SHA-256:
`8339d19c5d87c631c1cad5839fc390af46b3afe520d9ea2e279c1a6fb0697f27`.

Public [verification metadata](prompt11_evidence/handoff_verification.json)
records the exact handoff configuration, parent checksums, population and
eligibility counts. Local review and raw artifacts remain excluded from Git.
The handoff remains valid and does not need to be regenerated for recovery.
