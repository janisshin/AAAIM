# REG-002 and final May–Sershen case-study plan

Implementation starts from `feature/phase3e-final-integration` at
`2ca3097f2871e03b8c29a9c33b3c0fab522061b1`. The preceding results publication
was `ddcdf510e2a15601f1cf681d1bd0a601bc556e15`. The verified replacement on
`results/may-sershen-case-study` is `afbddd125567ae853b1993e44fd4ab42c5817940`.
The earlier research and 44-request final case study are complete and preserved.
The original authorization covered Steps 0–4. Separate authorization covered
exactly 42 local requests and their evaluation in Steps 5–6, then publication
and PR preparation in Steps 7–8. Step 9 awaits separate authorization.

- [x] Step 0. Persist and separately commit the agreed plan.
- [x] Step 1. Implement deterministic biomass filtering.
- [x] Step 2. Add REG-002 regression tests and CI coverage.
- [x] Step 3. Update the selector instructions.
- [x] Step 4. Complete offline implementation verification.
- [x] Step 5. Rerun May–Sershen using Qwen and MetaboLLM.
- [x] Step 6. Evaluate the updated case-study results.
- [x] Step 7. Replace the published May–Sershen results package.
- [x] Step 8. Reconcile the roadmap and prepare the production PR.
- [ ] Step 9. Review and merge production after explicit authorization.

## Steps 1–4

Extend REG-001's empty reactant/product checks to biomass. Match the substring
`biomass` case-insensitively in reaction ID or name or in any reactant/product
species ID or name. Modifier-only and unrelated species are outside the match.
Keep `include_exchange_reactions=True` as the override. Filter before query
construction, retrieval, or inference. Retain skipped output rows and status
compatibility, add the biomass exclusion reason, leave annotations blank, and
leave source SBML and species annotation behavior intact. Broad matching can
exclude genuine reactions whose metadata mentions biomass. Degrade, Sink, Waste
and other placeholder names are not deterministic exclusions.

REG-002 exercises all six metadata locations, mixed case, ordinary chemistry
and unrelated biomass, ATP and proton drains, the override, and both REG-001
empty sides. Verify no retrieval or selector dispatch on skipped rows, audit
status and reasons, reaction-only and combined workflows, and add coverage to
the existing CPU CI workflow. Branch protection is outside this change.

Append the exact sentence pair below to the production and both local
biological prompts. Keep the existing grounding, candidate selection,
insufficient evidence, abstention and support requirements. Preserve schema and
semantic validation, Qwen's positional JSON grammar and MetaboLLM's MCQA K
option. Keep the bridge case-study-specific. Stop for review if a substantive
bridge redesign is required.

> Abstain if the target represents an artificial sink, demand, exchange, or bookkeeping reaction rather than a specific biochemical transformation. This includes reactions that represent unspecified consumption or production of a species using artificial placeholder participants.

Verify full-request and cache identities change and historic outputs cannot
be reused for the revised prompts. Check retained TARGET and evidence
against the frozen package. Preserve Phase 3B epoch-1 weights, matching
embeddings, catalog, T1, internal ChEBI resolution, canonical and local EC
evidence, BM25 and dense serialization, RRF, candidate depth/fields/order,
response schema and validation. Use saved rankings and offline regression
resources. Run the relevant mocked public-flow, validation, writer, and
REG-001/002 suites and report failures, skips and resource limits.

Both original and assessment May SBML have 22 reactions. Only v20
(`47 ATP → Biomass`) is newly skipped. Of the 21 eligible reactions, 15 are
reference-positive with the same saved fused rank-one matches and six are
reviewed no-match. The reviewed species table and reference labels stay fixed.

| Eligible no-match | Equation |
| --- | --- |
| v14 | NADH + 0.5 O2 → NAD + 2 H |
| v15 | NAD + H → NADH |
| v17 | NAD → NADH |
| v18 | FADH2 + 0.5 O2 → FAD + 2 H |
| v21 | H → Degrade |
| v22 | ATP → Degrade |

Verify v21/v22 remain eligible for selector judgment. Publish the
implementation, verification artifacts, updated selector instructions and
May preflight to the existing implementation branch. Verify the fork ref
and stop before inference.

The verified code and tests are at `8a93abc721f1a7c189af397a84f51a16f9268cc2`. See
[implementation](REG002_IMPLEMENTATION_REPORT.md),
[regression results](REG002_REGRESSION_REPORT.md),
[selector instructions](UPDATED_SELECTOR_INSTRUCTIONS.md), and
[May preflight](UPDATED_MAY_SERSHEN_PREFLIGHT.md).

## Steps 5–9

Steps 5 and 6 completed exactly 21 Qwen and 21 MetaboLLM attempts with one
deterministic exclusion, v20. The [execution and evaluation report](REG002_MAY_EXECUTION_REPORT.md)
records validation, matched-set findings, and the verified local staging
package. The [replacement publication](https://github.com/janisshin/AAAIM/tree/afbddd125567ae853b1993e44fd4ab42c5817940/benchmark/case_studies/may_sershen_final_local)
was pushed and verified in place. All 48 local and 57 published payload
checksums verified. The [PR summary](proposed_pull_request.md) is prepared
against verified upstream main. No PR has been opened or merged.

After approval, execute one pass per eligible reaction per model (21 Qwen
grammar-constrained JSON and 21 MetaboLLM MCQA, 42 total). Use the pinned
checkpoints, existing NF4 settings and greedy decoding, existing durable
runners, revised instruction, and unchanged reviewed species inputs.

Report fused Recall@1/5/10 over 15 positives, correct reference-positive
selections over 15, appropriate no-match abstentions over six, overall correct
over 21, precision, coverage, compliance, contract failures, operational
failures, exclusions over 22, input/output tokens and runtime. Review v21/v22
specifically and retain v6's cofactor ambiguity. Use the same retained set for
historical comparisons where possible. The case study is development-informed;
results do not trigger further optimization.

Replace the existing package at
`benchmark/case_studies/may_sershen_final_local/` on
`results/may-sershen-case-study`. Regenerate README/Methods, reviewed species
inputs, reaction and aggregate tables, raw and validated responses, retrieval
evidence, prediction-only SBML, biological discussion, figures/source data,
execution and publication manifests, reproducibility instructions and
checksums for the new 42-request run. Keep the previous publication in Git
history without a second competing package or rewritten history.

After replacement, reconcile `goals.md`, prepare the full Phase 3E production
PR summary and keep published results separate from production code. Opening
or merging a PR requires explicit authorization.

## Restrictions

No inference during Steps 0–4. Steps 5–6 authorized only 42 local requests.
No GPT inference, model training,
additional arms, retrieval tuning, new sink keyword filters, reference
changes, held-out access, results-branch changes, Git history rewriting,
unrelated worktree changes, or writes to upstream. No PR opening or merge.
