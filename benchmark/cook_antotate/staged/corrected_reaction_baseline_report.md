# Cook–Antotate corrected Phase 3D reaction baseline

Prompt 14B.3 establishes `cook-antotate-phase3d-reg001-reuse-v1` as the primary reaction baseline for later evaluation and manuscript reporting. The historical Prompt 11-R and 12B freezes remain available for replication. This checkpoint contains no accuracy calculation.

## REG-001 integration and population

The case study started at `cb264ecd98f6b7f4c5e2aab3014e4143dccfec5d`. GitHub identifies the approved PR head `276414364aa6e30ed923e4eed3fd3822f592f8fe` as the merge parent with the same tree as the merge commit `ba906649e201096bbad6a9b5ab0d7b581af847ec`. The six applied paths are the public option forwarding, grounded early exit, production query-builder guard, API documentation, public regression tests, and CPU regression workflow. The scope check compares the integrated edit lines against the approved patch. No Phase 3E work was included. [Upstream PR #28](https://github.com/sys-bio/AAAIM/pull/28) · [Upstream merge commit](https://github.com/sys-bio/AAAIM/commit/ba906649e201096bbad6a9b5ab0d7b581af847ec)

The new staged entry point calls production `build_queries` with `include_exchange_reactions=False`. It puts the production rows back into original S001 order and branches on the production `exchange_skipped` flag before any eligible-request verification. It independently checks empty reactant or product counts against the flag. The remaining 57 transformations retain their original relative order. The older Prompt 11-R and 12B runners keep their historical behavior and original seals.

| Observed population | Reactions |
|---|---:|
| Total audit rows | 94 |
| Deterministic `exchange_skipped` | 37 |
| Eligible transformations | 57 |
| Verified equivalent eligible reactions | 57 |
| Reused predictions | 57 |
| Newly computed predictions | 0 |

All 37 excluded rows have a blank KEGG identifier and unset biological abstention. Each incurred zero retrieval, dense encoding, ranking, selection request construction and selection execution. The eligible-only equivalence check reconstructed 57 request payloads locally for comparison. It invoked no retrieval, ranking, dense encoder forward pass or LLM selection.

## Equivalence for reuse

- **Source and representation.** The unannotated S001-derived SBML and the sealed species handoff were checksum-verified. For each eligible row, the original reaction XML and the full production query record match the frozen record. That record includes the equation, species evidence, P1 lexical query, Q2 dense query, compound enrichment and EC claim diagnostics. The dense tokenizer reproduced the historical per-query token-ID hash.
- **Resources and candidates.** The verifier matched the catalog, enrichment resource fingerprints, encoder archive, encoder files, software versions, lexical index and document matrix to the historical run. It verified sealed retrieval checkpoint order, component membership and score provenance, top-ten membership and ordering, and the displayed evidence against immutable catalog fields. The evidence payload independently matches the selection contract's ordered-evidence digest.
- **Selection.** For every eligible row, the historical system and user messages, rendered prompt, input token count, original schema and positional candidate schema matched the approved request binding. The pinned tokenizer, chat template, Qwen revision, inference configuration and isolated decoder were verified. The private audit records new token-ID hashes. The historical Qwen request stored the rendered-input hash and token count, so full token identity follows from identical input, tokenizer files and software rather than a saved historical token-ID array. Persisted transport and terminal proofs match the selection freeze, and independent classification of the saved response agrees with the historical terminal record.
- **Shared state.** The historical retrieval stage initializes a common fixed catalog and lexical index, and reuses the verified document embedding matrix. Candidate generation uses a singleton dense query batch and per-query lexical scores and fusion. Removing unrelated queries leaves each eligible row's index, corpus, matrix, and inputs identical. Historical selection uses batch size one, greedy constrained decoding, a per-request matcher and a new dynamic KV cache for each call. Previous reactions contribute no message history, retrieval state or decoding state. This is input, contract and lineage equivalence for reuse of recorded outputs. No fresh execution was used to estimate numerical repeatability.

The private artifact distinguishes deterministic exclusions, LLM selections, LLM biological abstentions, invalid model responses and provider/runtime failures. The 57 reused outcomes were all valid selections. The verifier parses saved provider responses solely to check existing classifications. The evaluation data are excluded from construction. A separate post-freeze comparison confirmed that all eight unresolved reference transformations remained eligible and that the local reference export had its original SHA-256.

## Verification and artifacts

The complete public grounded regression module and the staged integration tests produced **110 passes and two skips**. The two upstream REG-001 default and opt-in regression cases passed. The opt-in encoder and full-catalog smoke tests were outside this verification. The frozen artifact was reread against its canonical seal, and checksums of 3,460 protected files were compared before and after verification, including the earlier prediction and reference outputs.

The [aggregate verification record](corrected_reaction_baseline_verification.json) contains the canonical seal, byte checksums, actual outcomes, and historical artifact lineage. Its selection authorization fields describe the historical Prompt 12B configuration. The corrected baseline, structural audit and eligible equivalence audit are in the local ignored `_prompt14b3_private/` directory. The previous prediction and reference files remain at their original locations. Run `../../../aaaim/Scripts/python.exe -B benchmark/cook_antotate/staged/prompt14b3_baseline.py --verify` from the Cook–Antotate worktree to validate the seals and repeat the software-only checks with the existing pinned local resources.
