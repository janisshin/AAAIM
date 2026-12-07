| topic | finding |
| --- | --- |
| historical exposure | Phase 2 evaluated full corpus; split was outcome-informed and cluster-aware; held-out not historically untouched |
| fine-tuning | training partition3497; usable training examples3466; epoch1 selected using validation; no repeated training seeds |
| annotation provenance | mapped compounds plus complete EC in P1; historical EC provenance uncertain; potential annotation-derived information |
| runtime deviation | archived Torch2.13.0+cpu/Transformers5.16.1 vs accepted Torch2.7.1+cu128/Transformers5.17.0; validation parity not byte-exact |
| runtime parity detail | all40 validation metrics match; R2/R7/R8 top100 differ on23/10/2 reactions; R7 top10 order differs on1; R8 top10 identities/order match all969; one R8 evidence payload differs; max fused score delta0.000207039338 |
| freeze | freeze_v3 accepted by Prompt8B before held-out retrieval/selection; no retrospective pipeline change |
| strict vs relaxed | strict production contract primary; historical deterministic recovery supplementary only; same saved responses |
| model interpretation | Qwen parent adapter disabled vs Metabo adapter enabled does not isolate continued pretraining from supervised fine-tuning |
| MCQA interpretation | changes prompt, format, and output allowance; Qwen MCQA not evaluated |
| reference semantics | any exact semicolon-separated accepted reference; all eligible cases denominator; no exclusion for catalog absence |
| prior knowledge | possible MetaboLLM pretraining exposure to KEGG records not ruled out |
| uncertainty | 10000 paired whole-cluster replicates, seed20260902; validation12 clusters, heldout21; pointwise percentile intervals; no hypothesis tests |
| GPT | deferred, null results; original planned comparison remains incomplete |
| figure validation | PDF/SVG/300dpi PNG exported from same figures; PNG visual review and Prompt11 PDFium raster inspection; no dependencies installed |
