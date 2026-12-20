# Paired error analysis

- T0 → T1 recovered 0 and lost 1 reaction-level fused Top-10 hits. Micro change -0.10 pp (95% CI -0.75 pp to +0.00 pp). Cluster-macro change -0.11 pp (95% CI -0.32 pp to +0.00 pp), with 0 clusters up and 1 down. Under no-EC P0 the cluster-macro change was +0.32 pp.
- T2 → T3 recovered 2 and lost 3 reaction-level fused Top-10 hits. Micro change -0.10 pp (95% CI -0.65 pp to +0.76 pp). Cluster-macro change +1.95 pp (95% CI -0.33 pp to +6.25 pp), with 2 clusters up and 2 down. Under no-EC P0 the cluster-macro change was -1.64 pp.
- T1 → T3 recovered 6 and lost 5 reaction-level fused Top-10 hits. Micro change +0.10 pp (95% CI -0.85 pp to +3.54 pp). Cluster-macro change +3.91 pp (95% CI -12.44 pp to +24.89 pp), with 2 clusters up and 3 down. Under no-EC P0 the cluster-macro change was +2.68 pp.
- T0 → T3 recovered 5 and lost 5 reaction-level fused Top-10 hits. Micro change +0.00 pp (95% CI -1.05 pp to +3.14 pp). Cluster-macro change +3.80 pp (95% CI -12.54 pp to +24.68 pp), with 1 clusters up and 3 down. Under no-EC P0 the cluster-macro change was +3.00 pp.

## BIOMD0000000211 / vGPDH

- T0 → T1, R00841. BM25 1 → 1, dense 87 → 325, RRF 4 → 12.
- T2 → T3, R00841. BM25 1 → 1, dense 39 → 34, RRF 4 → 5.
- T1 → T3, R00841. BM25 1 → 1, dense 325 → 34, RRF 12 → 5.
- T0 → T3, R00841. BM25 1 → 1, dense 87 → 34, RRF 4 → 5.

The validation reaction had 179 original and 142 identifier-free tokens. Both fit the encoder budget. Component ranks show whether the reference entered the fusion window. A rank shift alone cannot identify which token or mechanistic feature changed its score.

## Concentration by model and cluster

- T0 → T1, lost. 1 reference transitions across 1 models and 1 clusters. Largest contributing model BIOMD0000000211 (1), cluster CLU_BIOMD0000000042 (1).
- T0 → T3, lost. 5 reference transitions across 4 models and 4 clusters. Largest contributing model BIOMD0000001090 (2), cluster CLU_BIOMD0000001090 (2).
- T0 → T3, recovered. 5 reference transitions across 2 models and 2 clusters. Largest contributing model BIOMD0000000171 (4), cluster CLU_BIOMD0000000171 (4).
- T1 → T3, lost. 5 reference transitions across 4 models and 4 clusters. Largest contributing model BIOMD0000001090 (2), cluster CLU_BIOMD0000001090 (2).
- T1 → T3, recovered. 6 reference transitions across 3 models and 2 clusters. Largest contributing model BIOMD0000000171 (4), cluster CLU_BIOMD0000000171 (4).
- T2 → T3, lost. 3 reference transitions across 2 models and 2 clusters. Largest contributing model BIOMD0000001090 (2), cluster CLU_BIOMD0000001090 (2).
- T2 → T3, recovered. 2 reference transitions across 2 models and 2 clusters. Largest contributing model BIOMD0000000231 (1), cluster CLU_BIOMD0000000231 (1).

Reference transitions are counted per accepted identifier. A reaction-level hit can persist when one of its references moves out of the Top 10.
