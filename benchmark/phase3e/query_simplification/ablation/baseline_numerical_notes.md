# A0 ranking differences

All 991 serialized queries and tokenizer inputs were identical to the historical replay. Both CPU runs used the
same matrix and single-query encoding. The installed PyTorch and Transformers versions differed from Phase 3D.8.
Five dense Top-100 orderings, including one dense Top-10 ordering, and one fused Top-100 ordering differed.
Every fused Top-10 ordering matched. The largest current cosine-score gap among the dense inversions and Top-100
boundary crossings was 1.79e-07. Identical inputs and near-tied scores are consistent with floating-point
variation. The historical raw scores were unavailable to isolate the exact library or hardware contribution.
All prespecified validation and May–Sershen control metrics matched.
