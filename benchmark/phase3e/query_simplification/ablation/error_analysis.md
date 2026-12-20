# Paired error analysis

- A1 recovered 0 and lost 0 reaction-level RRF Top-10 hits. Cluster-macro change was +0.00 pp (+0.00 pp to +0.00 pp), with 0 clusters up and 0 down. Individual reference transitions by direction were {}, by model were {}, and by cluster were {}.
- A2 recovered 0 and lost 1 reaction-level RRF Top-10 hits. Cluster-macro change was -0.11 pp (-0.32 pp to +0.00 pp), with 0 clusters up and 1 down. Individual reference transitions by direction were {'lost': 1}, by model were {'BIOMD0000000211': 1}, and by cluster were {'CLU_BIOMD0000000042': 1}.
- A3 recovered 0 and lost 1 reaction-level RRF Top-10 hits. Cluster-macro change was -0.11 pp (-0.32 pp to +0.00 pp), with 0 clusters up and 1 down. Individual reference transitions by direction were {'lost': 1}, by model were {'BIOMD0000000211': 1}, and by cluster were {'CLU_BIOMD0000000042': 1}.

- BIOMD0000000211 / vGPDH (R00841) stayed at BM25 rank 1. Dense rank moved from 87 to 325, crossing the depth-100 fusion cutoff. Fused rank moved from 4 to 12. The query already fit the budget and shortened from 179 to 142 tokens.

Reaction-level recovery requires going from no accepted Top-10 hit to at least one. Per-reference transitions can
occur with an unchanged reaction-level hit. The regression table records both component reference ranks and the affected
accepted reference rank. Preserved EC, accession counts, truncation and canonical-name visibility are adjacent columns.
Changes in visibility or component positions can suggest mechanisms, but the ablation cannot assign a rank shift to one token.

The stratified table reports identifier presence, original truncation, elimination of truncation, available canonical
names, eligible EC and reaction size measured as equation terms. Model and cluster tables report their actual
denominators. May–Sershen includes the seven reviewed no-match reactions with candidate lists and identifies their cohort.
