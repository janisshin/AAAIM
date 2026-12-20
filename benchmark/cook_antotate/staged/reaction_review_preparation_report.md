# Cook–Antotate reaction review preparation

Prompt 14A prepared a prediction-visible offline reviewer for all 94 proposed reaction annotations in original S001 order. The private review state has 94 pending records. The review population includes 57 biochemical transformations and 37 enzyme degradation sinks. These strata describe how the model represents each reaction.

The dedicated `benchmark/integration_worktrees/cook_antotate` worktree was on `benchmark/cook-antotate-case-study` at approved starting commit `855029a6205632088c8d38ca758de13ba5b4d502`. Worktree inspection confirmed a separate Phase 3E checkout. The four pre-existing untracked paths were outside the deliverables. The earlier Phase 3 offline reviewer at `264881e` provided precedents for local evidence inspection and explicit export. Cook–Antotate uses a single prediction-visible workflow.

## Dataset and provenance

The builder reused the completed prediction-chain verifier, including canonical seals, serialized checksums and the 94 retrieval and selection checkpoint proofs. S001 has 101 species, 94 reactions and one compartment. The species handoff has 54 activated identities and 47 explicitly unannotated species. Prompt 13 artifacts were integrity-checked. The displayed participant identities come from the automated species handoff.

Each review row joins a source reaction, a frozen retrieval record and a verified terminal selection checkpoint. The candidate fingerprint matches the selection request, and the selected rank, KEGG accession and support ID match the frozen evidence. The ten evidence records retain their RRF order. The dataset preserves query and selection fingerprints and the digest of the original retrieval record, whose full component rankings remain available in the existing private freeze.

S001 supplies IDs, names, reaction roles, coefficients, reversibility, compartments, explicit modifiers, notes and annotations. The equation is the saved S001 equation, formatted from its original reactant and product lists by the production serializer. Participant normalization, activated ChEBI identity and label, qualifier and outcome come from the handoff. The retrieval record indicates whether the participant's identity was used. The candidate view shows the saved KEGG accession, name, definition, equation, enzyme/EC, reaction class, BRITE, evidence ID, ranks and component membership. Empty fields display “Unavailable.” The Qwen confidence and rationale are collapsed initially.

The private dataset is `staged/_prompt14a_private/review-dataset.json`, with a separate `initial-review.json`.

- Dataset canonical seal `199f5691f3dd2549883be03e5d94b7cdfede97d1c3ebf6e33b6a4e84ae290bd5`
- Dataset serialized SHA-256 `048421680c72656bb9f34cf9e49f188a19b21ff5a70194df35ab4d0894474a2a`

The [verification record](prompt14a_verification.json) contains the parent lineage, file checksums and preservation proof for 2,411 prior files. Local-only HTML and JSON are excluded from Git.

## Use and recovery

Open the private `staged/_prompt14a_private/reviewer/index.html` directly in a desktop browser. The self-contained page includes search, ID/ordinal jumps, previous/next, status and stratum filters, progress counts, an overview and expandable evidence. A reviewer can apply or revise an accept, reject, correct or uncertain decision with justification, optional flags and a separate scoped no-match note. Corrections can use a frozen alternative or a reviewer-supplied accession whose syntax is checked.

Export progress before closing and import the saved JSON to resume. Browser autosave is disabled. The page signals unapplied edits and changes since export. Import validates the schema, seals, dataset, source-ordered reaction IDs, original predictions, decisions and counts before replacing the session state. Completed export requires valid decisions throughout. The independent validator checks the same contract, checks the dataset seal and computes the export's canonical SHA-256. Its optional `--summary` mode prepares prospective descriptive outcome, stratum, correction-origin and flag counts for later review. These counts cannot establish reaction accuracy or retrieval recall. Browser-generated timestamps record local timing only. See [reviewer instructions](reaction_reviewer/README.md).

## Verification

The software regression suite passed 277 tests, including 19 new review tests. Two optional identity probes were skipped. The optional CPU encoder and full-catalog probes were deselected. Prompt 13's historical directory-equality assertion was also deselected because it rejects new checkpoint files. A replacement test verified every original entry of its saved inventory by checksum.

Installed Edge passed offline headless smoke tests using local file URLs. The actual dataset was exercised read-only, including jumps across all 94 rows, navigation, filtering and expanding frozen candidates. A separate synthetic dataset exercised the four completed outcomes, flags, safe display of markup-like text, completed export, compatible import and incompatible population rejection. Required fields were also tested by the independent software validator. Edge was the browser tested. The instructions include manual checks for other desktop browsers.

All original predictions, reviewed inputs and the mapping resource stayed byte-identical. Prompt 14A executed no inference, retrieval, prediction correction, biological adjudication or annotated model export. Prompt 14B remains pending.
