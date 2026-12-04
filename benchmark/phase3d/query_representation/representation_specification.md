# Frozen dense representations

- Q0 uses the exact historical equation and participant evidence.
- Q1 uses Q0 plus the Phase 3D.6 canonical-name suffix. The benchmark rebuilds it from the audited participant projection and checks byte parity on validation. May–Sershen uses the native production query builder.
- Q2 keeps the equation as serialized in Q0 and places each accepted canonical name next to its original participant name. It omits a repeated species identifier in the participant block when the original participant name is already that exact ID. Both supported identifier namespaces are carried through verbatim. Direction, roles and coefficients are represented by the original equation. Canonical names follow the same evidence policy as Q1.
- Q3 keeps Q2 unchanged when it fits. On longer enriched queries, it budgets the full equation first, then attempts complete participant records in alternating left/right order, preserving deterministic order within each side. When the equation itself exceeds the budget, it attempts complete equation terms in alternating left/right order. It never slices a term or a participant record to fit. A shared participant is offered once. Unparseable or unenriched input preserves Q1. These fallback queries can still truncate.

Distinct names, identifiers and coefficients are not invented. Q2 and Q3
preserve Q1 when no canonical name can be added or an accepted canonical
entry cannot be associated with an original participant record. No ranking
result influenced the candidate serializers. Use the original 256-token
limit including special tokens.

Each diagnostic field has one or more character spans. Offset mappings
from the exact local tokenizer, with and without truncation, identify
which content tokens survive. An original identity repeated in the
equation and participant block is retained if any whole occurrence
survives. Token coverage does not imply recoverable meaning, especially
for unknown tokens. Record the exact token IDs, mask and segment IDs
submitted for each effective input. Padding is added on the right up to
the longest input in the production batch and excluded by the attention
mask. Identical unpadded encoder tensor contents share one rank order.

The reference label join happens after the dense candidates are frozen.
P0 and P1 BM25 come unchanged from Phase 3D.7a. The ranking procedure uses
the verified local selected checkpoint and document embeddings with CPU
float32, classification-token pooling, L2 normalization, dot-product
scoring, component depth 100 and original RRF and tie-breaking.
