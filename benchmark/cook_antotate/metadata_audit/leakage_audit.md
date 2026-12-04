# Leakage and overlap audit

Prediction information is restricted to S001 and permitted external database
snapshots/catalogs. Neither S004/S005 names nor identifiers may inform
normalization, entity classification, synonyms, query enrichment or selection.
The reference tables in this directory are for scoring only. Do not pass
`reference_annotations.csv`, `evaluation_eligibility.csv`, or this directory
as prediction evidence. Prediction eligibility in the species/reaction
inventories is explicitly based on S001 IDs, stoichiometry and kinetic roles.

The conversion process clears Antimony state, compiles S001 and saves the
unannotated output before opening either reference. It checks every model
element for annotation XML/CV resources and confirms absence of identifiers.org,
ChEBI, KEGG or UniProt evidence. References are parsed afterward into separate
evaluation artifacts. The model has no native target annotation to mask.
The approved species handoff must contain actual AAAIM-selected identities,
not all retrieval candidates, manually corrected identities or reference labels.

The local 75-model registry was inspected for Cook, Antotate, the publication
identifier 1014227, and exact checksums of all three originals and the derived
S001 SBML. There were no matches. Assignment metadata in
`benchmark/phase3/splits.csv` and `benchmark/data/model_clusters.csv` has no
matching alias. Only model/cluster/split columns were used; held-out reaction
inputs, answers and rankings were not opened. `overlap_evidence.json` records
the search and its limits. The frozen Phase 3B training dataset manifest
records 3,466 examples and dataset hash
`142c9f0d404531cf2a8c59ddfabdc80a2858dddd4656a1becc1fb5c0ff292a05`;
`benchmark/scripts/phase3_biencoder.py:load_training_rows` allows train only.

These negative checks do not establish independence. S001 is unnamed and has
no BioModels accession or publication/taxonomy metadata within the model.
No validated alias permits assignment to an existing cluster. Different
serializations, related models, reaction-level training overlap and
database-derived knowledge remain unresolved. No reference-derived search
of held-out content or unrestricted chemistry overlap join was performed.
The study must not claim independent held-out generalization.

Future retrieval should use a label-free allowlist of S001 species/reactions,
hash queries, ranks, scores, configuration and resource identities, and freeze
outputs before an isolated scoring join. Scoring cannot affect later query
construction or model choice by tuning. Species and reaction model assessment
may report existing evidence, but neither local nor API selection is approved.
