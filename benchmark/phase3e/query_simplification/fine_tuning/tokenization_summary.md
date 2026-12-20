# Tokenization and information retention

- May-Sershen (22): mean tokens 66.7 → 38.7. Queries over 256 tokens 0 → 0. Fully visible canonical names 46 → 46.
- training (3466): mean tokens 296.2 → 167.5. Queries over 256 tokens 1535 → 139. Fully visible canonical names 2237 → 2295.
- validation (969): mean tokens 293.1 → 167.1. Queries over 256 tokens 421 → 41. Fully visible canonical names 361 → 376.

The two inference tokenizers produced identical effective IDs, masks and character offsets on all 991 identifier-free queries. The archived span diagnostics classify fields by visibility of intersecting content offsets. The CSVs include names, species IDs, direct KEGG IDs, equations, participant terms and explicit coefficients.
