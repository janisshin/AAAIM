# Checkpoint and representation recommendation

Retain the production Phase 3B weights. Carry identifier-free P1 and identifier-free Q2 (T1) into integration review, with the vGPDH regression explicit. Keep T3 epoch 1 as a research comparator. Its stronger Top-1 results and recovery of vGPDH warrant retaining it, while the concentration of its gains and the no-EC results weigh against replacing the checkpoint. Validation was reused for selection and May has 15 positives.

T3 selected epoch 1 under the archived hierarchy. This is a selection within the new training arm.
T3 fused validation Recall@10 was 950/969 with 88.34%
cluster macro. Against the off-the-shelf identifier-free configuration T1, the cluster-macro change was
+3.91 pp (95% CI -12.44 pp to +24.89 pp). Removing lexical
EC evidence gave a corresponding change of +2.68 pp. The largest P1 gain came from
CLU_BIOMD0000000171, where 4/4 reactions recovered.
Fused Top-1 hits were 904 for T3, 891 for T1,
and 883 for T2. Without EC, T3 reached 932/969
fused Top-10 hits, versus 939/969 for T1 and 940/969
for T2. The no-EC T3–T1 reaction-micro change was -0.72 pp
(95% CI -4.44 pp to +0.38 pp).

- T0 → T1 recovered 0 and lost 1 reaction-level fused Top-10 hits. Micro change -0.10 pp (95% CI -0.75 pp to +0.00 pp). Cluster-macro change -0.11 pp (95% CI -0.32 pp to +0.00 pp), with 0 clusters up and 1 down. Under no-EC P0 the cluster-macro change was +0.32 pp.
- T2 → T3 recovered 2 and lost 3 reaction-level fused Top-10 hits. Micro change -0.10 pp (95% CI -0.65 pp to +0.76 pp). Cluster-macro change +1.95 pp (95% CI -0.33 pp to +6.25 pp), with 2 clusters up and 2 down. Under no-EC P0 the cluster-macro change was -1.64 pp.
- T1 → T3 recovered 6 and lost 5 reaction-level fused Top-10 hits. Micro change +0.10 pp (95% CI -0.85 pp to +3.54 pp). Cluster-macro change +3.91 pp (95% CI -12.44 pp to +24.89 pp), with 2 clusters up and 3 down. Under no-EC P0 the cluster-macro change was +2.68 pp.
- T0 → T3 recovered 5 and lost 5 reaction-level fused Top-10 hits. Micro change +0.00 pp (95% CI -1.05 pp to +3.14 pp). Cluster-macro change +3.80 pp (95% CI -12.54 pp to +24.68 pp), with 1 clusters up and 3 down. Under no-EC P0 the cluster-macro change was +3.00 pp.

- T1 → T3 dense micro change +0.52 pp (95% CI -4.16 pp to +12.04 pp).
- T2 → T3 dense micro change +0.72 pp (95% CI -4.83 pp to +10.48 pp).
- T0 → T3 dense micro change +1.03 pp (95% CI -4.80 pp to +10.61 pp).

Identifier-free inference retained the Phase 3E.1 token savings. Identical T1 and T3 serialization and tokenizer
behavior yielded 41/969 truncated validation queries against
421/969 originally. The eligible training count was 139/3466
after removal. May–Sershen T3 achieved fused 15/15 Recall@1 and
15/15 Recall@10. The seven no-match reactions supplied candidate-behavior evidence only.
