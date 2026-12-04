# Initialize both representation arms from the original pretrained encoder

Use **Strategy B** for the primary Phase 3D.7c experiment. Initialize
Q1 and Q2 from the same original BGE-small checkpoint, at revision
`5e62ea33e012fda8c02802b906664c915ebd1bb1`. The declared historical
cache and the duplicate full-run cache have matching weight,
configuration, and tokenizer file hashes. The existing cache is
complete, so no checkpoint download is needed.
[Snapshot fingerprints](provenance.json)

| Initialization | Valid interpretation | Practical trade-offs |
| --- | --- | --- |
| A · Continue Phase 3B epoch 1 | Measures incremental learning from a checkpoint already exposed to 1,723 of the 1,726 proposed dev queries, and previously selected using the external validation population. | Retains learned reaction-specific representations and provides an operational baseline. Equal A initialization for Q1 and Q2 would still support an incremental comparison, with familiarity from historical training. |
| B · Original pretrained encoder | Compares Q1 and Q2 on the same newly isolated fit queries, with no previous AAAIM task-specific training on development queries. | Must relearn reaction-specific structure from 1,743 fit examples. The original pretraining corpus remains unaudited, and shared KEGG documents can still appear across partition sides. |

Keep the current Phase 3B checkpoint as a **frozen** Q1/Q2 comparator.
Do not use it as an initialization for either primary arm. A shared
initialization, fit/dev split, optimizer, negative recipe and document
template make the Q1/Q2 comparison about query representation. With
the same training schedule, Strategy B does not require more reported
steps per run than A, though convergence could differ. The proposed
primary comparison is two bounded training runs with the same epoch
limit. A separate continued-training arm is unnecessary for the
preliminary comparison.
