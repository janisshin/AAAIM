# REG-002 May–Sershen execution and evaluation

Steps 5–6 ran from `292bda7bc082fb38508e4588c9fe6fdf15cc518e` on
`feature/phase3e-final-integration`. The previous publication was pinned to
`ddcdf510e2a15601f1cf681d1bd0a601bc556e15`. This completion commit updates
only the plan and report. The reviewed local package is at
`_rrf_grounded_work/reg002_may_results/`. Step 7 has not started.

## Execution and eligibility

Both the original and assessment SBMLs have 22 reactions. REG-002 excluded
only v20 (47 ATP → Biomass) before query construction. It has no revised
retrieval or inference record. The other 21 retained their previous TARGET
and ordered evidence exactly. There were 15 reference positives and six
reviewed no-match cases, v14, v15, v17, v18, v21 and v22. Saved BM25 Recall@1,
@5 and @10 was 11/15, 12/15 and 15/15. Dense recall was 9/15, 13/15 and
15/15. Fused recall was 15/15 at each cutoff.

The case-study bridge rebound the pinned historical runners to the revised
freeze and ran models sequentially in separate processes. The exact new
sink instruction appeared in every request. The original model settings,
Qwen positional JSON grammar and MetaboLLM A–J/K parser were retained.
Both journals show 21 starts, 21 captures and 21 completions. Both models
loaded on their first launch. No requests were repeated, failed
operationally, or used historical predictions. No provider requests were
made and labels were joined only after both revised raw journals were sealed.

| Measure | Qwen | MetaboLLM |
| --- | ---: | ---: |
| Correct reference-positive selections | 14/15 | 14/15 |
| Incorrect positive selections | 1 | 0 |
| Abstentions on positives | 0 | 1 |
| Appropriate no-match abstentions | 0/6 | 2/6 |
| Incorrect no-match selections | 6 | 4 |
| Format / evidence / operational violations | 0 / 0 / 0 | 0 / 0 / 0 |
| Overall correct | 14/21 | 16/21 |
| Precision | 14/21 | 14/18 |
| Coverage | 21/21 | 18/21 |
| Compliance | 21/21 | 21/21 |
| Input / output tokens | 83,162 / 8,033 | 83,351 / 60 |
| Preparation and loading | 20.307 s | 18.246 s |
| Request loop | 701.879 s | 50.652 s |
| Generation telemetry | 698.453 s | 50.052 s |

## Descriptive matched-set comparison

Dropping v20 from the previous experiment changes the historical overall
denominators from 22 to 21. Both models had incorrectly assigned R00086 to
v20. That exclusion is outside the selector metrics.

On the same 21 rows, Qwen stayed at 14/21 and MetaboLLM fell from 17/21 to
16/21. Neither model gained a correct outcome. Qwen had no
correct-to-incorrect transitions. MetaboLLM's one regression was v19, where
K replaced the previously correct R00086. The accepted record represents
ATP hydrolysis in reverse and does not encode the model's proton coupling.
MCQA supplies no rationale for the abstention. Qwen still missed v16 by
selecting the peroxide-forming R07171. Both models agreed with the v6
reference, where the omitted cofactor and shared local EC prevent
demonstrating cofactor discrimination.

On v21, Qwen switched from R07182 to R00700, still incorrect for proton
disposal, and MetaboLLM retained its appropriate abstention. Both models
still selected R00086 on v22. MetaboLLM's other appropriate abstention was
v18, also unchanged. Qwen's v17 candidate changed from R00112 to R00700
without resolving the no-match error. The remaining incomplete or lumped
reactions still show selection limitations. This single-pass comparison
does not establish generalization or a statistical prompt benefit.

## Package verification

Independent evaluation verified all 42 unique journal starts, hash-bound raw
and validated responses, both per-model 22-row outputs and the paired tables,
the unchanged reference projection, the aggregate and figure datasets, and
both prediction-only SBML exports. The figures were inspected after rendering.
The SBMLs carry 21 and 18 added valid selections, respectively, with no
new v20 annotation. All 48 artifacts in the local checksum manifest verified.

- `execution_manifest.json` SHA-256
  `23031e63993f1bf6a7976c829cbbd7a6fca32da2d6548d5850f38888613a61fd`
- `artifact_checksums.json` SHA-256
  `b07bd2113cb1449bcf5967ec7bdce01b0bd86f7ef3218a3c3a9b42c7355b4560`

There is no execution blocker. Transformers issued its existing greedy
generation notice about sampling flags; frozen settings were unchanged.
The local package is staged for review. The existing results branch, main
and upstream were not modified. No held-out inputs or GPT inference were used.
