# Retention and retrieval regressions

In the 969-reaction validation split, 418 Q0 inputs already exceeded 256
tokens. They retain 57.6% of measured original fields in full on aggregate.
Across all reactions, original Q0/Q1 retain 24,547 of 35,468 original field
instances in full (69.2%). Another 220 are partially visible. The remaining
10,701 are entirely outside the input. A field instance is an equation
direction, role, explicit coefficient, name, species ID, or supported
compound ID, with repeated identity occurrences consolidated.

Q1 newly truncates 29 reactions and worsens the overrun on 32 already
truncated reactions. It preserves the same original prefix as Q0. The
loss falls on appended evidence. Across 167 validation reactions with
new names, 261 of 376 unique canonical entries are fully visible, five
partial, and 110 absent. Thirty-three enriched reactions lose every
canonical entry. In the training metadata audit, Q0/Q1 truncate
1,472/1,804 of 3,497 reactions. Q1 retains 1,472 of 2,316 canonical
entries fully and loses all names in 92 enriched reactions.
[Retention summaries](information_retention_summary.csv)

Q2 makes 361 validation canonical entries fully visible and reduces the
count of enriched reactions with every canonical name omitted from 33
to eight. It retains 84.3% of original fields on those 167 reactions,
compared with 85.1% for Q1. This is a measurable trade-off, because placing
names earlier can displace later original evidence. Q3 drops more whole
records. It makes 362 names fully visible, leaves no truncation in the
167-reaction enriched subset, and retains 81.5% of original fields there.
Q3 still leaves 386 unenriched fallback queries over the budget.
An input that fits can therefore contain less original evidence.

### P1 fixed lexical regime

Q2 and Q3 both recover four dense Top-10 references and lose none relative
to Q1. Fused recall stays at 950/969, with one recovery and one loss in the
same cluster. The paired cluster bootstrap for that aggregate difference
is zero throughout because the signed changes cancel within the cluster.
This interval does not imply identical reaction outcomes or general
equivalence across new clusters.

| Example | Measured change under Q2 vs Q1 | Interpretation |
| --- | --- | --- |
| BIOMD0000000088 `re58` | Canonical entry `s152` becomes fully visible. Dense reference rank 880 → 3. | Retention and serialization both changed. The newly visible name is a plausible explanation. |
| BIOMD0000000017 `R4` | Dense rank 11 → 1 with the same measured field coverage. | The representation changes ordering or repetition of the same information. |
| BIOMD0000000064 `vALD` and BIOMD0000000211 `vAKc` | Dense ranks 12 → 5 and 21 → 5, with the same measured field coverage. | Shorter integrated text changed the encoder ranking even where visibility was unchanged. |
| BIOMD0000000071 `vGPO` | BM25 rank stays 1. Dense rank 33 → 30 and fused rank 11 → 9. | Fusion combines the short dense improvement with fixed lexical support. |
| BIOMD0000000071 `vGDH` | BM25 rank stays 1. Dense rank 160 → 360 and fused rank 10 → 11. | The reference has no dense RRF contribution in either arm. Changes to competitors explain the fused transition. |

### P0 fixed lexical regime

Q2/Q3 recover one fused Top-10 reference and lose five, for −0.41
percentage points. The paired cluster-bootstrap 95% interval is
−3.42 to +0.61 points. The recovery on `re58` is from fused 98 to 3.
The losses include `vGLK` and `vPGI` in related models and are clustered
in the same adverse group. Their measured field coverage is unchanged.
The lexical scorer is fixed, so dense ordering and fusion interactions
account for the change.

The full diagnostic table records every reaction crossing a measured
cutoff for Q2 or Q3, with prior and revised dense, lexical and fused
ranks plus gained or lost fields. Join by model, reaction and
representation to the exact query strings and encoder tensors.
[Regression diagnostics](regression_diagnostics.csv) [Queries](queries.jsonl.gz)
[Encoder inputs](encoder_inputs.jsonl.gz)

### May–Sershen

All variants and both lexical regimes keep the 15 reviewed positives in
fused Top 10. Under P1 the first-place counts are 8/15 for Q0, 15/15 for
Q1 and 14/15 for both Q2 and Q3. No query truncates. All seven no-match
rows still have candidates. Those candidate lists represent retrieval,
with no annotation correctness or abstention evaluated.
[Reaction rankings](reaction_level_results.csv)
[May no-match candidates](may_no_match_candidates.csv)
