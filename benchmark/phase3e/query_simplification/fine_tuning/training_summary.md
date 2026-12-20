# Matched fine-tuning

The new arm started from the original BGE weights. The initial model-state hash matched the archived arm.
It used the same 3,466 ordered training examples across 21 clusters, including 65 multi-positive examples,
and all 10,398 original negative identities. The only changed model inputs were identifier-free Q2 texts.

Epoch losses were 0.23812, 0.07755, 0.04055.
The run performed 1302 optimizer updates with 0
skips and finite logged losses. The padded token counts by epoch were [{'query': 740320, 'document': 3571048}, {'query': 740040, 'document': 3570736}, {'query': 740202, 'document': 3571113}].
The update log records learning rates, loss, gradient norm and skip status. The archived logs record loss
and update counts. They do not record padded token counts.

The experiment used NVIDIA GeForce RTX 3070 with torch 2.7.1+cu128, CUDA 12.8,
FP16 training autocast and the historical GradScaler initial scale of 128. Both arms used the archived
optimizer and deterministic order. Runtime comparisons can reflect library, driver, and concurrent workload differences.
