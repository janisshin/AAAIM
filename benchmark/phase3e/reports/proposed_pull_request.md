# Finalize grounded reaction retrieval, evidence, and SSX filtering

## Proposed PR description

- Remove literal ChEBI accessions from BM25, dense and selector queries
  while preserving internal ChEBI resolution, canonical lookup, compound
  mapping, ambiguity handling, and audit evidence.
- Use the selected identifier-free T1 P1/Q2 queries with the existing
  Phase 3B epoch-1 encoder, matching document matrix and catalog. Preserve the
  BM25 and dense ranking methods, reciprocal rank fusion, and ordered Top-10
  candidate fields.
- Enrich selector TARGET with admissible canonical chemical names and
  eligible reaction-local EC claims with their source, structural
  association and provenance uncertainty. Keep the existing schema and
  strict validator. Clarify the existing null-ID/rank and empty-support
  abstention fields and add the explicit biological instruction for
  artificial sinks, demand, exchange and bookkeeping reactions.
- Preserve REG-001's empty-side behavior and the
  `include_exchange_reactions=True` override. REG-002 adds case-insensitive
  `biomass` substring filtering before query construction. Skipped rows
  retain their auditable status and reason. Regression tests for both gates
  run in the existing CPU CI job.

The case-study bridge remains specific to the frozen May study. It used
Qwen grammar-constrained JSON and MetaboLLM MCQA through historical local
runners. The public API keeps its existing provider interface. The separate
[results publication](https://github.com/janisshin/AAAIM/tree/afbddd125567ae853b1993e44fd4ab42c5817940/benchmark/case_studies/may_sershen_final_local)
contains the 42 local outcomes. Neither model gained a correct matched-set
outcome after the revised prompt. The sink instruction expresses the
annotation policy. Full response compliance coexisted with no-match errors.

## Readiness and proposed comparison

Base is `sys-bio/AAAIM:main` at
`ba906649e201096bbad6a9b5ab0d7b581af847ec`. Head is
`janisshin/AAAIM:feature/phase3e-final-integration` at the documentation
commit containing this summary. Execution was pinned to
`292bda7bc082fb38508e4588c9fe6fdf15cc518e`. Before this final documentation,
the feature ref was `9f0077e35f0bbb9897b234b8cbd132e591b84f1f`.

Upstream main and fork main
(`540c8399b14214897c34743a4be4fb60b3a6220c`) are both ancestors through
the synchronization merge `b8291e0`. The proposed upstream base already
contains REG-001 and the inherited upstream changes, so the proposed diff
isolates Phase 3E over that base. The two main refs were read only. The
verified upstream base is an ancestor of the proposed head, so this
comparison has no merge conflict at the recorded base.

The complete diff contains the three grounded reaction production files
(`grounded.py`, `query_enrichment.py`, and `species_evidence.py`), the
public regression suite, CPU workflow, three offline verification or local
preparation scripts, API documentation, and the Phase 3E documentation and
roadmap. The roadmap carries earlier fork editorial history. Frozen
label-free request plans and parity summaries are documentation artifacts.
The diff has no raw inference responses, journals, final results package,
model weights, or unrelated research code. The worktree's pre-existing
untracked local bridge files remain outside the PR. Since the verified
execution commit the tracked diff is documentation only, with no change
to retrieval, selector, filter, tests or CI behavior.

The final mock and API check passed 142 tests with two optional resource
tests deselected and the existing AnyIO pytest alias warning. The broader
REG-002 offline suite passed 160 with the optional fresh full-catalog CPU
matrix rebuild skipped. The exact CI selection ran six REG-001/002 tests
locally. The workflow targets both groups on pushes and pull requests.
Hosted execution and branch protection are separate from this review.

Offline parity preserved all 21 retained May TARGETs and candidate lists.
May fused Recall@1, @5 and @10 was 15/15 on its reference-positive cohort.
The broad biomass substring can exclude genuine reactions that mention
biomass. The simplified v6 equation still does not discriminate the
omitted cofactor. Neither result is a held-out generalization claim.

Ready for review at these refs. Opening or merging the PR requires
separate authorization.
