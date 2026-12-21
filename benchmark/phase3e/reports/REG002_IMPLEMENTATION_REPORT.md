# REG-002 — Biomass Reaction Filtering

Starting production commit `2ca3097f2871e03b8c29a9c33b3c0fab522061b1`.
Separate plan commit `fa7392a2f113502389e8f4992aee699516c99f2a`.
Final implementation commit `8a93abc721f1a7c189af397a84f51a16f9268cc2`.
This report is in a subsequent verification-only commit. The existing
published case study remains at `ddcdf510e2a15601f1cf681d1bd0a601bc556e15`.

## Grounded filtering

Grounded reaction-only and combined annotation use the same SSX gate.
When `include_exchange_reactions=False`, an empty reactant or product list
retains the REG-001 exclusion. The existing empty-side check takes precedence
if a reaction also mentions biomass. For two-sided reactions, REG-002 looks
for the case-insensitive substring `biomass` in the reaction ID or name, or in
the ID or name of a reactant or product species. A modifier and a species
elsewhere in the model do not qualify. A genuine transformation whose
metadata contains this substring can be excluded by design.

Skipped rows retain status `exchange_skipped` and carry `exclusion_reason`
as `empty_reactants`, `empty_products` or `biomass` in the reaction table
and reaction evidence. They carry no annotation, request digest or
biological abstention. Query construction, retrieval and dispatch are skipped.
`include_exchange_reactions=True` bypasses both exclusion checks.
The legacy rule-based workflow, public entry point signatures, species
annotation and source SBML are unchanged. Artificial placeholders such as
Degrade are sent to the grounded selector when otherwise eligible.

## Files changed in the implementation commit

| File | Change |
| --- | --- |
| `core/reaction/species_evidence.py` | Add the pre-query SSX reason and biomass match. |
| `core/reaction/grounded.py` | Include skip reasons in results and append the exact sink instruction. |
| `tests/test_public_rrf_grounded.py` | Exercise REG-002 through both public workflows and the override. |
| `.github/workflows/reaction-regression.yml` | Run REG-001 and REG-002 in the existing CPU job. |
| `docs/rrf_grounded_api.md` | Document the filter, override, status, and substring limitation. |
| `scripts/prepare_phase3e_may_local.py` | Prepare 21 revised requests per historical local format without inference. |
| `scripts/verify_reg002_may.py` | Verify eligibility, saved-ranking parity, and request/cache invalidation offline. |

The [verified May preflight](UPDATED_MAY_SERSHEN_PREFLIGHT.md) excludes v20
only. The selector behavior on eligible v21 and v22 is an empirical question
for the future authorized run. No public local backend was added.
