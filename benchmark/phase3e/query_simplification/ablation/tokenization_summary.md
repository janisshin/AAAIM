# Dense tokenization and field retention

The deployed tokenizer added its normal special tokens. Q2 averaged 293.1 tokens
(median 216, P95 621).
Identifier-free Q2 averaged 167.1 tokens
(median 165, P95 248).
Mean savings were 125.9 tokens per validation reaction.

Queries above 256 tokens fell from 421/969 (43.4%) to 41/969
(4.2%). Removal brought 380 queries within budget.

Fully visible canonical names rose from 361/376 to 376/376.
Partial visibility changed from 0 to 0.
Completely truncated entries changed from 15 to 0.

Character spans use the archived Phase 3D representation and are translated through the exact removed character positions.
A field is full when all intersecting content-token offsets survive truncation, partial when some survive, and lost when none survive.
Repeated spans for a participant field follow the archived field grouping. Original participant names, species identifiers, KEGG
compound identifiers, equations, participant terms and coefficients are tabulated in field_retention_summary.csv.
Token length and savings percentiles are in token_length_summary.csv. The row-level source is tokenization_diagnostics.csv.
