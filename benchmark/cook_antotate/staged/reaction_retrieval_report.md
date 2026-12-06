# Prompt 11 reaction retrieval — stopped after final persistence failure

Checkpoint date: December 5, 2026, America/Los_Angeles.

**The species handoff succeeded. Formal retrieval ran once on all 94 reactions,
but the final reaction artifact could not be sealed. Prompt 11 is incomplete.**
No repeat retrieval, generative inference, selection or annotation assignment
was performed. Recovery requires explicit approval.

The execution journal records 94 successful per-reaction completions with ten
candidates each: 57 transformations and 37 enzyme degradation sinks. However,
the adapter attempted to seal a payload containing
`resources.reference_runtime`. The unchanged staged isolation guard rejects
any key beginning with `reference`, `ground_truth` or `reviewed_species`.
It raised `ValueError: Evaluation-only data is forbidden in prediction artifacts`.
The rejected field contained historical CPU version metadata used for parity,
not Cook biological reference annotations. The guard was not bypassed.

The adapter did not persist candidate arrays before final sealing. When the
process exited, rankings, scores and catalog evidence held in memory were lost.
The journal and preflight queries survive, but cannot substitute for those
rankings. There is **no valid frozen reaction artifact, seal, checksum or
reaction review table**. This is a final validation/persistence failure, not
94 empty biological results or a successful completed experiment.

## Verified environment, lineage and preflight

The [handoff report](species_handoff_report.md) records successful libSBML
5.21.1 loading, S001 integrity, all five parent seals, 101 protected prior-file
checks and the new accepted-species seal. Runtime packages, native binaries,
model weights, database snapshots, previous frozen data and production source
were unchanged. Every Python command used the existing primary environment:
`C:\Users\janis\Documents\software_projects\janisshin\AAAIM\aaaim\Scripts\python.exe`.

The lower-level production `build_queries`, species evidence, P1 enrichment,
Q2 serialization, `ReactionRetriever.encode`, BM25 ranking, dense ranking,
`fusion` and `evidence_for` were used. A case-study adapter records score arrays
from production function return frames without recomputing ranking scores.
Model entry points that couple retrieval to selection were not invoked.

Explicit guards block network access, generative `generate`, LLM transports,
species ranking/support/qualifier re-execution, high-level annotation calls,
reaction selection and native model export. All prediction queries use S001
and the exact sealed automated species handoff. S004/S005 were not parsed in
prediction. No manually reviewed identity, inferred EC digits or candidate
insertion was used. Reaction equations, roles, stoichiometry, reversibility and
kinetic laws were not changed. Source/inventory ordering is preserved by keying
the production query builder's ID-sorted output back to S001 source order.

The fresh [preflight](prompt11_evidence/retrieval_preflight.json) and
[binding contract](prompt11_retrieval_config.json) specify:

| Setting | Verified condition |
|---|---|
| Sparse / dense representation | Final production P1 BM25 / compact Q2 |
| Encoder | Frozen Phase 3B fine-tuned BGE-small epoch 1 |
| Dense execution | CPU float32, computational batch maximum 64 |
| Dense tokenization | Production padding/truncation, maximum 256 tokens |
| Pooling / normalization | CLS / L2 |
| BM25 | k1 1.2, b 0.75 |
| Depth / fusion / final candidates | 100 each; equal RRF k=60; ten |
| Ties | Descending score, KEGG identifier ascending |
| Corpus | Frozen KEGG catalog, 12,312 documents |
| Compute threads | Eight Torch, four BLAS |

Checkpoint, tokenizer, chemical label/mapping, catalog, corpus, index, runtime
and production-source hashes are in the public contract and parity report.
Archive SHA-256: `3412a3fa546347d8209ab62ca7ef55fb490e148b5f90c25cf33616328a0d0f53`.
Checkpoint SHA-256: `292b479edd62b5a4c4ee82a38c2c7b8630c0c37ebb64de53a3315107d715ea74`.
Catalog SHA-256: `00acb4de1bbfb1ddae0298a09d218f93eb22241844179439ff34a2912fba046c`.
BM25 corpus SHA-256: `cac4d29fbaedb7fca6352c6089f708037799b8d3a2fe997b734bb08302b62e36`.
BM25 index SHA-256: `e2f8d2dc8be372c3352ef4e9752ddc209a61be8d7887b0f57866b63fa288e182`.

## CPU parity

The existing encoder fixture defines exact ranking equality as its portable
cross-runtime check. The final integration verification also records exact
Top-100 component/fusion agreement on 22 May–Sershen development cases.
Both synthetic rankings and **22/22 ordered Top-100 BM25, dense and RRF lists**
matched; all corresponding Top-10 lists and candidate membership matched.
No Cook reference answers, held-out labels or new tolerance were used.

The historical CPU runtime used Torch 2.13.0+cpu / Transformers 5.16.1; this
unchanged environment uses Torch 2.7.1+cu128 / Transformers 5.17.0. NumPy is
2.5.2 in both. CPU float32 device, model resources and approved serializer
settings agree. Fresh document embeddings are not byte-identical:
maximum absolute difference is `2.5331974029541016e-07`. This is a diagnostic,
not an acceptance threshold. Full historical dense similarity arrays are not
available, so no exact dense-score equality claim is made. RRF scores are
determined by the matching ranks. These fixtures establish applicable ranking
parity, not universal numerical identity.

The fresh production matrix was built under this runtime, hashed and reused
only after exact resource/runtime identity checks. The old historical matrix
was never substituted for current encoding. See [CPU parity evidence](prompt11_evidence/cpu_parity.json).

## Tests and the missed persistence condition

The complete applicable main run passed **209 tests**, with two opt-in identity
checks and one duplicate full-catalog test skipped. The separate identity
command passed all five tests, covering those two additional unique cases.
The final 21 Prompt 11 tests also passed after the final adapter changes.
Thus **211 unique tests passed before formal retrieval**. The full-catalog
fixture skip was covered by the actual fresh 12,312-document parity run.

Coverage includes eligibility, missing evidence/native fallback, unannotated
participants, P1/Q2, EC syntax, dense batching/truncation/CLS/L2, production
scores, ties, RRF, candidate provenance, genuine short/empty lists, operational
failure propagation, answer-key rejection and generation/selection guards.
Actual sealed-input/population checks ran in fresh preflight.

Those tests did **not** exercise final sealing with the complete actual
resource manifest. That omission allowed this failure. Five additional
synthetic persistence regressions now reproduce it, verify a compatible
current-resource payload, retain reference-data rejection, test immediate
exclusive checkpoints, and compile the proposed patch. All five passed:
**216 unique tests passed across main, opt-in and recovery suites**. Recovery
tests do not imply recovery execution. Evidence: [main JUnit](prompt11_evidence/regression.xml),
[recovery JUnit](prompt11_evidence/recovery-tests.xml).

## Observed execution and query diagnostics

| Measure | All | Transformations | Degradation sinks |
|---|---:|---:|---:|
| Source population | 94 | 57 | 37 |
| Journal completions reporting ten candidates | 94/94 | 57/57 | 37/37 |
| Frozen candidate records available | 0/94 | 0/57 | 0/37 |
| Reactions with some eligible chemical evidence | 57/94 | 57/57 | 0/37 |
| Complete participant evidence | 0/94 | 0/57 | 0/37 |
| Eligible participant incidences | 272/380 | 272/343 | 0/37 |
| Canonical-name enrichment used | 57/94 | 57/57 | 0/37 |
| Mapped-compound enrichment used | 55/94 | 55/57 | 0/37 |
| Eligible EC claims / all EC claims | 0/0 | 0/0 | 0/0 |
| Dense truncation | 0/94 | 0/57 | 0/37 |
| Sparse characters, min / median / max | 62 / 419 / 780 | 172 / 545 / 780 | 62 / 62 / 65 |
| Sparse terms, min / median / max | 6 / 48 / 102 | 19 / 68 / 102 | 6 / 6 / 6 |
| Dense tokens, min / median / max | 25 / 97.5 / 179 | 55 / 132 / 179 | 25 / 28 / 28 |

Canonical enrichment appears in 203 participant records; compound mapping in
219 participant records. There are 272 participant incidences with usable
chemical identities; these counts describe different enrichment conditions.
No partial or malformed EC identity was expanded. Query hashes, token counts,
evidence and enrichment are preserved locally and bound in preflight metadata.

Independent component coverage, component overlap, fused contributions, rank
distributions, actual Cook ties, top-ranked agreement, sink candidate repetition
and catalog-language patterns are **unavailable** because candidate arrays
were lost. They must not be reconstructed from journal success counts. The
journal records no per-reaction failures, short lists or empty lists; the
experiment nevertheless has one systemic final validation failure. All sinks
were processed. Their nonempty journal outcomes despite absent chemical
evidence warrant later review, but do not establish correctness or incorrectness.
Sink status alone is not a verified negative. No filter or ablation was run.

## Performance

Fresh full-catalog encoding initialization took 364.959 seconds; encoding plus
parity took 367.349 seconds, with peak process working set 1,621,749,760 bytes
(about 1.51 GiB). This is the parity process, not the failed formal process.

Formal resource reconstruction took 1.573 seconds, including encoder loading
0.691 seconds. Query construction took 0.092 seconds. Journaled per-reaction
total times sum to 5.133 seconds (transformations 3.676; sinks 1.457): BM25
1.866, dense encoding 1.851, dense ranking 0.703, fusion 0.572 seconds, with
the remainder validation/instrumentation. These sums exclude top-level checks,
final serialization and failure handling. Formal total wall time and peak
memory were not persisted and are unavailable. API/generative calls: zero.

## Evaluation and selection readiness

Existing independent evaluation metadata still has zero accepted reaction
positives and zero accepted species namespace equivalences. Recall@1/3/5/10
are **unavailable (denominator 0)**, not zero. Biological accuracy, precision,
specificity and enrichment causal effects cannot be reported. Published
reference absence is unknown. Candidate-blind species mapping review and
independent reaction/no-match adjudication remain necessary.

Reaction selection is blocked by the absent frozen candidate artifact. The
existing grounded response schema requires candidate IDs/ranks and evidence
references; its evidence validator requires exactly ten complete ordered
records. Short/empty retrieval outcomes would require an explicitly approved
policy/adapter, without fabricated padding. The case adapter preserves those
statuses, but no such outcome was logged here.

After successful recovery, review frozen context and full catalog fields,
then perform tokenizer-only sizing of complete scientific prompts and evidence.
Validate strict grounded response schema, exact IDs, evidence-rank constraints,
abstention and grammar behavior. Approve transport/prompt mapping, Qwen
configuration, effort, quantization, context/output limits, batching and repair
policy before weights load. The previously preferred local Qwen is proposed,
not approved. No different model was selected, Qwen weights were not loaded,
and no selection handoff was activated.

## Local evidence, publication and recovery boundary

The attempted output was `_runs/prompt11-reaction-retrieval/reactions-frozen.json`;
it does not exist and has no seal/checksum. Retained local evidence includes
the original `journal.jsonl`, separate `failure.json`, unchanged approval
contract and `_runs/prompt11-query-preflight/queries.private.json`.
Contract SHA-256: `546b9db3f4219d479940c8a5140acfc0c060684cc101c5fd714f77a4a6ebe369`.
[Aggregate failure evidence](prompt11_evidence/failure_results.json) binds the
original journal checksum and confirms 101 prior files remained unchanged.

Permitted source, tests, hashed configuration and aggregate findings are
published on the dedicated case-study branch. Biological models, full queries,
private review tables and journals remain local. The executed adapter and its
binding contract are preserved, including this documented defect.

The [concrete recovery proposal](prompt11_recovery_proposal.md) and unapplied
patch require approval before another retrieval attempt. Do not run the old
`--execute` command again or overwrite the failed attempt. No reaction selection,
final export, general production change or upstream PR is authorized.
