# Encoder inputs, runtime and memory

The selected model uses the local BERT WordPiece tokenizer stored in the
verified archive. It lowercases input. Both truncation and padding are on
the right. The 256-token limit includes `[CLS]` and `[SEP]`, leaving 254
content tokens. Batch padding extends to the longest retained sequence.
The tokenizer supplies `input_ids`, `attention_mask`, and
`token_type_ids`. The mask excludes padding. A forward-hook regression
test compared the actual tensors in the model call with the diagnostics,
including padding and the special-token boundary.

The model uses the first hidden state for pooling, followed by L2
normalization. CPU float32 query embeddings are scored by dot product
against the pinned 12,312 × 384 float32 document matrix. Document text,
catalog, weights and scoring rules are unchanged. BM25 used the exact
Phase 3D.7a P0 and P1 queries and ranks. The ranking phase reused 971
dense orders whose effective inputs matched and added 334 new orders.
Q2 and Q3 share effective inputs on 934/969 validation reactions,
3,354/3,497 training reactions and all 22 May reactions. All Q0 and Q1
Top-100 dense orders match Phase 3D.6.
[Provenance](provenance.json) [Dense parity](phase3d6_dense_parity.csv)

Preparation took roughly one second of query construction and four to
five seconds of tokenization across 4,488 reactions and all four
representations. This excludes input loading, field-offset accounting
and artifact writing. The ranking startup, including cached model and
matrix load, took about 3.8 seconds. Ranking, fusion, archive writing and
parity verification took about 21 seconds overall. For the P1 validation
workload, estimated BM25+dense+fusion times were 56.6 s for Q0, 58.4 s
for Q1, 56.4 s for Q2 and 56.3 s for Q3. These sum per-input timing
estimates. Dense timings mix historical identical-input reuse and fresh
CPU batches. They also exclude query-building and file I/O. The
estimates do not establish an online latency advantage.
[Preparation timings](prepare_runtime.json)
[Component timings](retrieval_runtime.csv)

The shared document matrix occupies 18.0 MiB. Three int64 input
tensors occupy at most 6,144 bytes per example, or 192 KiB for a fully
padded 32-example batch, before weights and activations. Mean unpadded
validation input memory was about 5,000 bytes for Q1, 4,863 for Q2 and
4,836 for Q3. Padding may erase those small differences. No process RSS
or model activation peak was measured for this replay.
[Tensor memory and equivalence](encoder_equivalence_and_memory.json)
