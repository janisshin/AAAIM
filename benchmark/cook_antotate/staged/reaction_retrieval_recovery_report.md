# Cook–Antotate — Prompt 11-R reaction retrieval recovery

This is the recovery addendum to the unchanged [original retrieval failure
report](reaction_retrieval_report.md). The original attempt computed all 94
lists but failed during artifact sealing: the reference isolation guard
rejected a historical CPU-runtime metadata key. Only the original execution
diagnostics survived, not candidate arrays. The recovery uses a separate run,
contract and journal, and never treats the original execution as a freeze.

## Engineering change

The case-study adapter explicitly allowlists current resource fingerprints in
prediction artifacts. Historical comparison metadata stays in the parity
evidence and approval contract. The reference isolation guard and production
scientific functions are unchanged. Before retrieving, the adapter seals and
roundtrips the actual resource/query envelope. During retrieval it writes each
validated reaction exclusively, including full BM25, dense and RRF arrays,
scores, component ranks and ten-candidate evidence. Each checkpoint has a
canonical digest and a serialized SHA-256 proof. The final artifact is built
from verified checkpoint readback, not from unverified retained process state.
The run refuses to overwrite an existing recovery directory or approval.

The software-only probe passed with 100 BM25 records, 100 dense records, a
120-candidate fused union and ten complete grounded evidence rows. It verified
candidate scores and provenance after checkpoint and artifact readback, and
recovered the same exact complete record after an induced final-sealing
failure. The tests also reject overwritten records, corrupted checksums,
invalid membership/provenance and evaluation-only fields.

The first dry envelope check found a Python tuple/list representation
difference after JSON readback. The approved JSON data and canonical digest
were unchanged. The final gate compares canonical JSON before and after the
roundtrip, and the software fixture exercises tuple normalization.
No recovery retrieval took place during either dry preflight.

Expensive computational stages should persist validated results incrementally
and exercise final serialization and sealing during preflight. Successful
computation alone does not complete an experiment when its outputs cannot be
recovered and independently verified. This is a persistence change, not a
change to scientific retrieval.

## Parent, resources and preflight

The accepted species handoff was reused byte for byte: canonical seal
`5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`;
serialized SHA-256 `6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0`.
The original executed sources remain available at
`f56bc6715128762dee24cb6f42f6b7e041b90738`; their hashes were checked against
the original contract. The [parent verification](prompt11r_evidence/parent_verification.json)
covers 138 protected files. No species stage was rerun.

The condition is unchanged: P1 BM25 and compact Q2, frozen Phase 3B epoch-1
BGE-small CPU float32, encode batch maximum 64, 256 tokens with CLS/L2, component
depth 100, equal-weight RRF with constant 60, and final depth ten. The verified
current-runtime matrix was reused byte for byte. Fresh parity passed the
synthetic fixture and all 22 existing development cases, exactly matching
ordered Top-10 and Top-100 BM25, dense and RRF IDs. No new score tolerance was
used and historical dense score arrays were unavailable. See the [parity
evidence](prompt11r_evidence/cpu_parity.json).

The [regression suite](prompt11r_evidence/regression.xml) passed 217 tests
with three opt-in skips. The separate identity check passed five tests,
including two not already counted, for **219 unique passing tests**. The
remaining skip is the unrequested full-catalog CPU dry run. All five
proposal regressions and two additional full-record persistence regressions
passed. The [regression and roundtrip proof](prompt11r_evidence/regression_evidence_final.json)
and fresh parity are bound to the [recovery contract](prompt11_retrieval_recovery_v1_config.json).

## Recovery result and independent readback

The one authorized recovery completed all **94 reactions**, in source
order: **57 biochemical transformations** and **37 degradation sinks**.
All 94 per-reaction checkpoint/proof pairs matched the journal and the
final freeze. Independent analysis verified both component arrays, complete
RRF union and exact ordering, full selection evidence and membership in the
fingerprinted catalog, query lineage, and the species parent. There were no
short/empty final lists, operational stops or validation failures. The
original journal, configuration, approval and failure report were unchanged.

- Frozen local path: `staged/_runs/prompt11-reaction-retrieval-recovery-v1/reactions-frozen.json`
- Canonical seal: `e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65`
- Serialized SHA-256: `b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da`
- Ordered checkpoint record digest: `9a6663c7e5ac74d3eec883eaf453be62918a29261aa8885faa8b7e0de2a4d1ad`
- Local review CSV SHA-256: `c505393c9c7803c3ee9707f7283adae62c47177386b67ae9bc429865c0cbbab8`

The [aggregate results](prompt11r_evidence/results.json) contain the full
diagnostics and their denominators. Private queries, approvals, journals,
candidate arrays, checkpoints and review CSV remain local. The aggregate
verifier `prompt11r_analysis.py` is read-only with respect to the freeze
and does not encode or retrieve biological queries. The persistence helper
`read_checkpoints` reassembles ordered, validated records without a retriever.
Do not invoke `--execute` again.

## Retrieval diagnostics

- **Operational coverage:** BM25 and dense each produced 100 entries for
  94/94 reactions; RRF produced ten final entries for 94/94. At depth 100
  the two component lists had median overlap 10 (mean 16.10, range 0–70);
  at depth ten the median was 1 (mean 1.82, range 0–8).
- **Fusion contribution:** 633/940 final entries came from both components,
  166 from BM25 only and 141 from dense only. Component rank medians among
  final entries were 8 of 799 BM25 memberships and 7 of 774 dense
  memberships. Component Top-1 agreed in 31/94 reactions. Fused Top-1
  equaled BM25 Top-1 in 39/94 and dense Top-1 in 56/94; these overlap.
- **Ties:** 5,469 exact adjacent BM25 score ties and 7,023 exact adjacent
  RRF score ties occurred across the saved component/fused arrays,
  affecting all 94 reactions for both methods. No dense ties were
  observed. Exact score ties were ordered by ascending KEGG ID.
- **Transformations (57):** median component overlap was 23 at depth 100
  and 3 at depth ten; final contributions were 534 both, 13 BM25-only
  and 23 dense-only (570 total). All 57 had chemical evidence and canonical
  enrichment, 55 had compound enrichment; none had complete chemical
  evidence. Q2 inputs used 55–179 tokens (median 132).
- **Degradation sinks (37):** median overlap was 3 at depth 100 and zero
  at depth ten. Final contributions were 99 both, 153 BM25-only and 118
  dense-only (370 total). No sink had eligible chemical evidence or
  canonical/compound enrichment. Six distinct fused Top-1 IDs occurred;
  one accounted for 23/37. There were 36 distinct ordered final lists.
  Simple catalog text matching found six entries mentioning `transfer`
  and none matching `degradation`, `hydrolysis`, `oxidation`, `reduction`
  or `kinase`. Neither this pattern nor sink status establishes a
  correct or incorrect match.
- **Enrichment and truncation:** 272/380 participant incidences carried
  eligible chemical evidence (272/343 in transformations, 0/37 in sinks).
  P1 used no eligible EC claims. Overall Q2 length was 25–179 tokens
  (median 97.5) and 0/94 inputs were truncated at 256 tokens.

## Performance and comparison with the original attempt

Recovery took **17.894 s** through artifact verification and local review
write, with peak process working set **1,193,787,392 bytes**. Cached worker
initialization took 1.629 s including 0.699 s encoder load; query construction
took 0.098 s. Fresh parity took 7.966 s separately, without re-encoding
the document matrix. Per-reaction computation summed to **5.458 s**
(3.810 transformations, 1.648 sinks), comprising 1.968 s BM25, 2.033 s
dense encoding, 0.734 s dense ranking and 0.582 s fusion; remaining time
in the per-reaction timer was record processing. This timer excludes
checkpoint writes.

The original journal also reported ten final candidates for all 94
reactions; its comparable per-reaction computation total was **5.133 s**.
Source population, query diagnostics/digests, scientific configuration,
accepted handoff and document matrix matched across the executions.
The original wall time and peak memory were not recorded. Neither these
comparisons nor fixture parity establish exact Cook candidate-level
reproducibility: the original candidate arrays are unavailable.

## Evaluation and selection gates

No independently accepted positive reaction references are available.
Recall@1/3/5/10 remains unavailable (denominator zero). Candidate coverage
is operational and is not biological recall. Independent evaluation can
proceed without changing the freeze or reference acceptance criteria.

All **94/94** frozen records pass the existing grounded evidence validator
and render its input without retrieval. This establishes evidence readiness,
not selection readiness for inference. Remaining work includes tokenizer-only
context sizing, grammar checks, frozen-candidate transport and prompt mapping,
then separate explicit approval of the selection configuration and execution.
No Qwen inference, reaction selection, annotation export or production
changes were made.
