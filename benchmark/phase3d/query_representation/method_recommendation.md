# Use Q2 for the Phase 3D.7c experiment

Train the compact integrated Q2 representation in Phase 3D.7c and retain
Q1 as the current-representation fallback. Q2 makes 361/376 validation
canonical names fully visible, compared with 261/376 for appended Q1.
It improves dense Recall@10 from 907/969 to 911/969 and keeps P1 fused
Recall@10 at 950/969. At rank one, P1 fusion rises from 875 to 879
references. That is enough to make Q2 the next training input candidate.

Keep the regression trade-offs visible. Under P0, Q2 loses four net
fused Top-10 hits and cluster-macro Recall@10 is slightly lower.
Under P1, Q2 shares Q1's 84.54% cluster-macro fused Recall@10 but
exchanges one hit for another. For May–Sershen, Q2 retains all 15
fused Top-10 references and loses one first-place placement under P1.
The existing encoder was trained on a historical representation.
Observed changes can reflect altered serialization and token context
as well as retention. Fine-tuning may improve or degrade these results.

Defer Q3. It reduces visible truncation and guarantees whole-entry
selection on the enriched queries it manages, but it has the same
dense and fused Top-10 counts as Q2 while losing 115 further original
field instances across validation. It retains one additional full
canonical entry there and fewer in training. Its additional budgeting
rules would be difficult to justify from these results.

Phase 3D.7c should freeze the fit/dev split, negative rules and
checkpoint selection before evaluation. Compare the tuned Q2 model,
the existing model on Q2, and the existing model on Q1 using the same
P0 and P1 lexical candidates. Production remains on its current
serialization until review. The truncation diagnostics quantify
token visibility and the retrieval results quantify reference coverage.
Neither establishes end-to-end annotation accuracy.
[Training protocol](fine_tuning_protocol.md)
