# Cook–Antotate — Prompt 9 species retrieval and candidate evaluation

## Executive summary

Prompt 9 designated [Prompt 8 exact-ID normalization](exact_id_normalization_report.md)
as the **primary** condition. The Prompt 6 baseline remains sealed and
unchanged. Unchanged AAAIM direct retrieval returned **160 ChEBI candidates
for 56/101 species (55.45%)**, all chemical predictions. It attempted ChEBI
on 100 species, including existing cross-route checks for 39 protein/gene
predictions whose primary routes were blocked by missing taxonomy. No
UniProt or NCBI Gene search ran. All 101 species and their candidate or
empty-list provenance are frozen.

Recall@1/3/5/10 is **unavailable (n=0 independently accepted positives)**:
the published IDs are in KEGG namespaces, and no ChEBI equivalences have
been accepted. The initial unbatched selection prompt fits the existing
8,192-token budget under both sizing scenarios below. **No selection,
ancillary inference, or reaction retrieval ran.**

## Primary input and execution

- S001 SHA-256:
  `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.
- Exact-ID normalization canonical seal:
  `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830`;
  serialized SHA-256:
  `c73bcf2d7ea866c57b31d3ed0727bd2025f86c5519b00bff0deda681a71f5873`.
  The run verified approval, checkpoint/runtime manifest and code
  fingerprints, exact S001 order/coverage and the expected 61 chemical,
  36 protein, three gene, zero complex, one model-unknown, zero failed rows.
- The [retrieval configuration](species_retrieval.json) uses direct
  normalized-name/synonym search, top 10 per retrieval unit, all three
  established routes, `tax_id=null`, validation and source fidelity.
  Existing cross-database revalidation, scores/order and component-aware
  behavior were unchanged; there were no component units in this run.
- A fresh approval bound the primary seal, source checksum, code/algorithm,
  resource inventory, depth, configuration and no-default-taxonomy guard.
  The [case-study wrapper](prompt9_retrieval.py) invoked the existing
  staged `retrieve-species` and `freeze-species` commands under offline
  network denial and the non-LLM boundary. The completed run took **11.2 s**
  through review export, including preflight and freeze. There were no
  species-level operational retrieval failures in that run.
- Startup/provenance checks initially needed Windows path normalization
  and an accurate resource allowlist. Two earlier attempts were preserved
  locally after the table-label loading check stopped output serialization.
  The completed run used the same search settings, model and names, with
  the two existing label dictionaries added to the verified read set.
  No candidate output from the stopped attempts was used.

### Resource provenance

The [aggregate execution manifest](species_retrieval_results.json) records
byte sizes, SHA-256 hashes, dependency versions and the digest of the full
approved resource inventory (9 ChEBI, 16 UniProt, 49 NCBI Gene files).
Only four dictionaries were opened by retrieval/table generation:

| Resource opened | Use | Repository snapshot version (last file change) |
|---|---|---|
| `chebi/cleannames2chebi.lzma` | Direct ChEBI lookup | `ebad0d52761f92024975e3bbcb12814a86a5c03c` |
| `chebi/chebi2label.lzma` | Candidate labels | `ebad0d52761f92024975e3bbcb12814a86a5c03c` |
| `uniprot/uniprot2label_human+mouse+rat.lzma` | Eager table label dictionary, **no UniProt search** | `3cdaca649a5c45983f3af2f641ca71213996fa45` |
| `ncbigene/ncbigene2label_bigg_organisms_protein-coding_added.lzma` | Eager table label dictionary, **no gene search** | `d5574115a4be7ff7469b35d8d2e34bdfa2bfbfd8` |

These are versions of repository snapshots, not claimed upstream release
numbers. The approved formula/structure dictionaries were available but
not opened; no chemistry rejection event or cross-route correction was
recorded. No resources were substituted or downloaded. Key runtime
versions were python-libsbml 5.21.1, pandas 3.0.5, NumPy 2.5.2 and RapidFuzz
3.14.6 in the existing `aaaim` environment. No embeddings or model weights
were loaded.

## Coverage and limitations

“Supported and attempted” means at least one route actually ran. The
protein/gene figures in this column are **ChEBI revalidation only**, not
native protein/gene lookup. “Primary blocked” does not mean every route was
blocked. Cross-database checks hit the taxonomy guard on both organism
routes for each of the 100 non-unknown species, including chemicals.

| Predicted type | Species | Supported and attempted | With candidates | Without candidates | Primary taxonomy-blocked | All-species coverage | Conditional on attempt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chemical | 61 | 61 | 56 | 5 | 0 | 91.80% | 91.80% |
| Protein | 36 | 36 | 0 | 36 | 36 | 0% | 0% |
| Gene | 3 | 3 | 0 | 3 | 3 | 0% | 0% |
| Complex | 0 | 0 | 0 | 0 | 0 | N/A | N/A |
| Unknown | 1 | 0 | 0 | 1 | 0 | 0% | N/A |
| All | 101 | 100 | 56 | 45 | 39 | 55.45% | 56.00% |

The 45 empty units comprise 39 taxonomy-blocked primary routes without an
accepted alternative, five attempted chemical searches without candidates,
and one unknown classification with no supported route. There were no
other unsupported or operational-failure cases in the completed run and no
normalization failures. No alternative route was adopted. The guard does
not assume human, mouse, or any organism inferred from IDs or references.

Candidate count → number of species: **0→45, 1→11, 2→23, 3→7, 4→7,
5→3, 6→2, 7→0, 8→1, 9→1, 10→1**. The chemical distribution is identical
at positive counts and has five at zero; all nonchemical lists are empty.
Forty-five species have multiple candidates, and 28 have a score tie at
the top. Examples observed in private review include a short chemical
alias yielding unrelated chemical classes, chemical lists mixing redox
states or protonation forms, and normalized aliases that mix folate-like
and nucleotide-family terms. Those are review flags, not adjudications
or demonstrated causes of the empty lists. Individual normalized names,
empty cases, route logs and ordered candidates stay in the local review.

## Immutable candidate artifact

Paths are relative to `benchmark/cook_antotate/staged/`.

- `/_runs` is local and ignored. Candidate freeze:
  `_runs/prompt9-species-primary/frozen.json`; canonical seal
  `b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4`;
  serialized SHA-256 `bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51`.
- Retrieval parent seal:
  `da48f3886c06fa2e374549cfcdf225e0bdf4780cf0d3eddb296de41f59604690`;
  retrieval approval SHA-256:
  `c7c1ec26cdd716cd6ac84722181386b6fe17c9d066e932f70540b1fe3d99f26c`.
- Local review: `_runs/prompt9-species-primary/candidates.csv`;
  SHA-256 `748e61dd72cc6db8c73577872c72633c312b86bf814b0f8ac972a913342df960`.
  The full recommendation objects and ordered table rows were verified
  lossless and depth-limited. The table's `annotation`, `qualifier` and
  update-action columns are existing **candidate-table** fields, not accepted
  annotations, predictions of qualifiers, or instructions to update S001.

## Evaluation-only review

After freeze verification, the [evaluation script](prompt9_evaluation.py)
read the isolated Phase 1 S004 extract and its S005 consistency column.
The original reference identifiers and qualifiers are preserved. S005
agrees on all 63 published species references, which does not establish
equivalence. The published namespaces are **51 KEGG compound, 11 KEGG
drug, one KEGG glycan**; 38 species have no published reference. None of
the 63 references is in the candidate namespace.

The repository compound cross-reference snapshot
`data/kegg/chebi_to_kegg_map.lzma` (last changed at
`92d22ceffaf2e5293c1aa5f895e7c3801df803a8`, SHA-256
`5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f`)
matches the Phase 1 inventory. Across all 63 published entries: **35
unique but unverified, 15 ambiguous, one compound unmapped, and 12
drug/glycan unsupported** by this snapshot. Among the 60 Phase 1 eligible
chemical-like species: **32 unique, 15 ambiguous, one unmapped, 12
unsupported**. The remaining three published carrier-bound states require
separate granularity review. No drug/glycan accession was rewritten.

The candidate-blind review queue is
`_runs/prompt9-species-primary/evaluation-only/mapping-review.private.csv`
(also JSON). It includes each original reference, namespace, cross-reference
options and provenance, Phase 1 eligibility, and an explicitly pending
equivalence/denominator decision. It was generated without reading candidate
rankings; only then was the unchanged evaluation routine invoked with zero
accepted entities. Reviewers should adjudicate or defer mappings without
the candidate lists, considering protonation, stereochemistry, granularity
and ambiguous modeled states. Uniqueness alone is not acceptance.

| Metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| Strict same-namespace exact-ID recall | N/A (n=0) | N/A (n=0) | N/A (n=0) | N/A (n=0) |
| Cross-reference agreement across eligible accepted positives | Pending (n=0) | Pending (n=0) | Pending (n=0) | Pending (n=0) |
| Conditional on retrieved candidates, accepted positives only | Pending (n=0) | Pending (n=0) | Pending (n=0) | Pending (n=0) |

Once independently accepted, a species counts as a hit if any accepted
identity is within the cutoff. Eligible positives with an empty list remain
misses in the full-population retrieval metric, while the conditional
metric explicitly excludes empty lists. Unaccepted/missing references are
not negatives; precision is not estimated. The
[aggregate evaluation JSON](species_retrieval_evaluation.json) uses null
for all zero-denominator recall values. References were not supplied to
prediction or prompt sizing, and frozen bytes were rechecked after evaluation.

## Species selection feasibility (tokenizer only)

The [analysis script](prompt9_analysis.py) intercepted the exact existing
ranker's first provider boundary, stopping before generation or selection.
It rendered each unchanged, unbatched prompt with the verified cached
Qwen tokenizer and chat template, without prefill, model weights, candidate
truncation or batching changes. `n_return=1` is the historical setup
scenario, and `n_return=3` the ranker's default. Both are **sizing only**;
neither is authorized for inference. Both use a planning output reserve
of 4,096 tokens.

| Scenario | Ranking units | Potential count bypass | Source-exact bypass | Empty units | Frozen choices in prompt | Input tokens | Combined | Margin to 8,192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n_return=1` | 45 | 11 | 0 | 45 | 149 | 3,648 | 7,744 | 448 |
| `n_return=3` | 15 | 41 | 0 | 45 | 82 | 1,915 | 6,011 | 2,181 |

Both initial requests fit. Repair adds response-dependent feedback and
must be re-tokenized; the `n_return=1` margin is only 448 tokens. No repair
prompt or GPU load was executed. Based on the existing BF16 KV estimate,
the combined budgets imply about **1.06 GiB** or **0.83 GiB** of KV alone;
this is not a GPU peak measurement. The scoped 8 GiB GPU can still face
allocator/workspace pressure, and runtime memory limits remain unchanged.

The exact identity/qualifier inputs depend on actual selection, bypass
approval and deterministic guards. For these frozen ChEBI-only lists and
assuming every allowed choice advances under the respective bypass policy,
the two scenarios have at most 56 or 123 retained identities: up to **3 or
7** ordinary 20-unit identity calls, and **2 or 5** ordinary 30-group
qualifier calls before repairs and deterministic exclusions. Historical
planning ranges were about 2–8k input tokens for identity, and 2–5k low
effort or 4–12k+ high effort for qualifiers; those are not measured here
and some full budgets may overflow. Selection alone cannot authorize those
calls or an effort level.

The ranking array contains unit IDs and bounded `selected_ids` arrays with
empty abstentions. Positional constants could constrain only echoed unit
IDs without changing candidate choice semantics. Identity support and
qualifiers likewise echo known unit/row IDs for each existing batch.
Per-position constraints would grow with the number of requested units,
and would require backend compatibility testing and separate approval;
grouped accessions, dynamic candidate membership validation, abstention
and all existing semantic checks would remain. Nothing was implemented or
changed in those schemas.

## Reaction handoff and next decisions

All **94 reactions** remain represented. Using S001 reactants/products
(not modifiers), **57** reactions contain a chemical with candidates,
**10** contain a chemical without candidates, **94** contain a participant
whose primary route was taxonomy-blocked, and **37** have no chemical
candidate evidence available from this retrieval. These incidence sets
can overlap. There are 56 candidate-bearing and five empty-list chemicals.
Candidate availability is not accepted chemical identity: none of these
candidates was used in the reaction handoff. Phase 3D only receives valid
selected whole-species chemical identities, subject to identity/qualifier
guards.

Next, review the candidate-blind mapping queue independently and approve
the exact selection condition if desired: model/runtime, `n_return`,
deterministic-bypass acceptance, validator/repair budgets, and any identity
support/qualifier effort and scope. Favor `n_return=1` if one identity per
unit is desired and broader LLM review is preferred, but review its repair
headroom before approval. Do not select `n_return=3` merely to make the
prompt shorter: it changes how many candidate groups pass through without
ranking. Keep the primary normalization and candidate seals fixed; neither
species selection nor reaction work is authorized by Prompt 9.

## Reproducibility

From the dedicated worktree, use the existing `aaaim` interpreter. The
execution wrapper uses `--execute` and refuses to overwrite an existing
run. Rebuild public aggregates from the existing frozen inputs, without
retrieval or inference:

```powershell
& ..\..\..\aaaim\Scripts\python.exe -B benchmark/cook_antotate/staged/prompt9_analysis.py
& ..\..\..\aaaim\Scripts\python.exe -B benchmark/cook_antotate/staged/prompt9_evaluation.py
```

The local review copies are created only with `--write-private`. No source
model, detailed candidate, reference record, or prompt was added to this
publication. The baseline and exact-ID normalization artifacts, journals
and approvals were verified unchanged. The staged and Prompt 9 software
suite passed 52 tests without model inference.
