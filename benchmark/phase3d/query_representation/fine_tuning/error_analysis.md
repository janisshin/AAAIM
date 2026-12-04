# Retrieval effects and regressions

## Checkpoint selection

The prespecified P1 cluster-macro hierarchy chose Q1 epoch 1
(83.98%) and Q2 epoch 2 (86.39%). Q1 epoch 2 has higher dense
MRR than Q1 epoch 1, while Q2 epoch 3 has higher fused MRR than
Q2 epoch 2. The primary metric takes precedence. All 969
reactions remain in the denominator. The 10 rows with no
accepted catalog document make 959 the positive-catalog
diagnostic denominator. [Checkpoint selection](checkpoint_selection.json)

| Configuration | Dense Recall@10 | P1 fused Recall@10 | P1 cluster-macro fused Recall@10 |
| --- | ---: | ---: | ---: |
| Original BGE + Q1 | 238/969 | 912/969 | 78.04% |
| Q1 epoch 1 | 908/969 | 949/969 | 83.98% |
| Original BGE + Q2 | 242/969 | 918/969 | 77.91% |
| Q2 epoch 2 | 914/969 | 951/969 | 86.39% |
| Phase 3B + Q0 | 893/969 | 945/969 | 82.41% |
| Phase 3B + Q1 | 907/969 | 950/969 | 84.54% |
| Phase 3B + Q2 | 911/969 | 950/969 | 84.54% |

The separate Phase 3B historical baseline uses its original lexical
query and archived component orders. Its fused Recall@10 is 923/969.
It combines a different lexical setup and is not a checkpoint-only
control. The matched comparisons above hold lexical evidence fixed.

## Paired effects

Against epoch zero, Q1 P1 fusion recovered 41 references and lost
four, and Q2 recovered 34 and lost one. The paired cluster-bootstrap
reaction-micro intervals are +2.62 to +10.30 points for Q1 and +2.68
to +8.24 for Q2. Dense Top-10 improvements are larger, at 671
recoveries and one loss for Q1, and 672 recoveries and zero losses
for Q2. Strong lexical support at epoch zero explains the smaller
fused change.

Compared with trained Q1, trained Q2 recovered eight dense references
and lost two, and recovered three fused references and lost one.
The fused interval spans −0.35 to +2.29 points. Compared with frozen
Phase 3B using the exact same Q2 input, trained Q2 recovered seven
and lost four dense references. Fusion recovered five and lost four.

| Selected Q2 epoch 2 vs. frozen Phase 3B + Q2 | P1 fused rank change |
| --- | ---: |
| BIOMD0000000071 `vGDH` | 11 → 10 |
| BIOMD0000000171 `P1_pho` | 17 → 1 |
| BIOMD0000000171 `P_pho` | 31 → 4 |
| BIOMD0000000171 `T1_pho` | 11 → 1 |
| BIOMD0000000171 `T_pho` | 16 → 2 |
| BIOMD0000000068 `v1` | 10 → 14 |
| BIOMD0000000088 `re56` | 5 → 13 |
| BIOMD0000000231 `v4` | 7 → 21 |
| BIOMD0000001061 `R_RBPC` | 4 → 16 |

The `T_pho` and `T1_pho` recoveries reverse earlier EC-assisted fusion
regressions under the same lexical policy. Because the dense query is
unchanged in this checkpoint contrast, the gains cannot be attributed
to new tokens. Conversely, the earlier Phase 3D.7b dense recovery
on `re58` regresses from dense rank 3 to 76 under the new checkpoint.
The changes are evidence about these ranks and the observed fusion,
not a causal attribution to particular learned biological features.
[Reaction changes](top10_transitions.csv)

Trained Q2 improves P1 fused Top 10 against frozen Q2 on short inputs
(80/84 vs 77/84) and EC-enriched inputs (919/934 vs 916/934). Frozen
Q2 retains the advantage on the canonical-enriched subset (162/167 vs
161/167), the Q1-truncated subset (447/447 vs 446/447), and the 35
reactions without EC enrichment (34 vs 32). Both retrieve 53/53 fused
references where Q2 exposes additional canonical names. The direction
varies across models, clusters and length regimes. These overlapping
subgroups support diagnosis and do not independently validate gains.
[Stratified metrics](stratified_metrics.csv) [Cluster metrics](per_cluster_metrics.csv)

Tokenizer parity checks passed for all 2,973 Q0/Q1/Q2 validation and
May inputs. With unchanged text, fine-tuning cannot recover content
outside the encoder window.

## May–Sershen

Both selected checkpoints achieve 11/15 fused Recall@1 and 15/15 at
both rank 5 and rank 10 under P1. Fused MRR is 0.844 for Q1 epoch 1
and 0.867 for Q2 epoch 2. Frozen Phase 3B/Q2 achieves 14/15 at rank
one, 15/15 at ranks 5 and 10, and MRR 0.967. Frozen Phase 3B/Q1
achieves 15/15 at rank one. Under trained Q2, `v3`, `v4` and `v19`
move from first to second relative to frozen Phase 3B/Q2. `v16` stays
second. All seven reviewed no-match reactions receive retrieved
candidates. Their rows have no reference-rank score and are not
counted in recall, MRR, or annotation correctness.
[May–Sershen results](may_sershen_results.csv)
