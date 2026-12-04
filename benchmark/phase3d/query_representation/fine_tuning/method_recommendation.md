# Retain the Phase 3B checkpoint with Q2 for Phase 3D.8 review

Training from original pretrained BGE helped substantially. Q1 epoch 1
improved P1 fused Recall@10 from 912/969 to 949/969. Q2 epoch 2 improved
from 918/969 to 951/969. The trained Q2 arm leads the trained Q1 arm
on dense and fused Recall@10 and on cluster-macro fused Recall@10.
Q1 epoch 1 retains a small edge in dense MRR.

Evidence for replacing the existing checkpoint is more modest. With
the same Q2 input, epoch 2 improves frozen Phase 3B dense Recall@10
by three hits and fused Recall@10 by one. P1 fusion recovers five
references and loses four. Two clusters improve, four worsen, and
four of the five recoveries occur in one cluster. The reaction-micro
95% paired cluster-bootstrap interval spans −1.15 to +3.11 percentage
points. Under the P0 sensitivity regime, the new model gains four
fused hits against frozen Phase 3B/Q2, for 940/969, matching frozen
Phase 3B/Q1. May–Sershen fused Recall@10 stays at 15/15, while the
Q2 epoch-2 checkpoint ranks 11 references first versus 14 for the
frozen checkpoint with Q2.

Carry **the existing Phase 3B epoch-1 checkpoint with Q2** into
Phase 3D.8 review. Q2 has the earlier verified canonical-name
retention benefit and keeps P1 fused coverage at 950/969 while
improving dense Top-10 coverage over frozen Phase 3B/Q1. That
comparison still exchanges one fused hit for another, loses four net
fused hits under P0, and is one first-place hit lower on May–Sershen.
Retain frozen Phase 3B/Q1 and trained Q2 epoch 2 as reference
comparators. The trained alternative has the highest measured P1
cluster-macro score, but the paired uncertainty and May early-rank
regression leave insufficient evidence to replace the existing
artifact for production.

The 969 reactions are a reused development benchmark, and the
May cohort is a single reviewed case study. The single historical
training seed supplies no between-run uncertainty estimate.
Fine-tuning changes ranking, while encoder visibility is determined
by the fixed tokenizer and query text. No end-to-end annotation
accuracy or held-out generalization claim follows.
[Paired comparisons](paired_comparisons.csv)
[May–Sershen positive metrics](may_sershen_metrics.csv)
