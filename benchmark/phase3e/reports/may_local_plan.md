# May–Sershen final local case-study plan

One pass per model over all 22 REG-001-eligible assessment reactions. Use the
reviewed species CSV and its `reaction_input_annotation` values where
`reaction_input=yes`. This is a reaction investigation using reviewed inputs.
The original SBML is retained for provenance, and the assessment SBML supplies
the reviewed structural modifier correction. Score against 15 reference-positive
and seven reviewed no-match reactions after sealing the raw prediction ledger.
The input files, reference projection and hashes are in
[may_input_manifest.json](may_input_manifest.json).
The seven evaluation-only no-match IDs are `v14`, `v15`, `v17`, `v18`,
`v20`, `v21`, and `v22`.

| Model | Format | Requests | Total input tokens | Input range | Output cap | Runtime estimate |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Qwen3-4B-Instruct-2507 | Positional LLGuidance constrained JSON | 22 | 86,051 | 3,284–4,929 | 2,048 | About 8.7 min including historical load time |
| MetaboLLM-Qwen3-4B | A–J options, K abstention | 22 | 86,249 | 3,293–4,938 | 16 | About 1 min at historical throughput, plus startup |

The estimates scale the Cook 94-reaction measured mean of 23.29 seconds per
request and 7.71 seconds of load time, and the 969-reaction MetaboLLM MCQA
validation ledger's 2,593.61 seconds. These are planning estimates on an RTX
3070. Output length, startup, contention and persistence affect measured time.
There are no provider requests or inference fees in this plan.

### Exact historical configuration binding

- **Qwen** uses plain `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`,
  the Cook Prompt 12B runtime from completion commit
  `14ee766635754740fe8fc7a555922848a138f8a3`, and its isolated LLGuidance 1.9.1
  wheel with verified binary hashes. Batch one, greedy NF4 double quantization,
  BF16 compute and KV, SDPA, prefill 512, 8,192 context, EOS 151645/151643,
  pad 151643, no truncation or offload. The candidate-specific grammar binds
  rank/ID and selected support, and permits the required empty-support
  abstention. The original schema and strict production response validator
  still apply. The two-message chat template receives the finalized S4
  system instructions and production TARGET/EVIDENCE without additional
  schema prompting. All 22 positional grammars compiled. Across each
  reaction, fixtures accepted rank-one, rank-ten and abstention outputs,
  and rejected wrong-rank, missing-selected-support and nonempty abstention
  support outputs.
- **MetaboLLM** uses the same base and the historical unmerged
  `MetaboLLM/MetaboLLM-Qwen3-4B@13deefb4762ac259b35bd61a5701c7abd50b02b0`
  LoRA adapter. The successful validation run's configuration and saved
  request agree on digest
  `3606e4e517e6c18e4ba19c97b7e5127efa6c8595ccb71e12d64aaae3524a2197`
  at execution base `cbc3675843600d33ad7d28568078cb4d06bae848`.
  The consolidated publication at `ba1576697bc3ddcb349f5272b1d73352c17bc7f3`
  lists a different configuration digest. This plan pins the verified
  validation request and configuration, and uses no held-out inputs.
  Batch one, greedy seed 0, NF4 double quantization with BF16 compute and
  retained FP32 adapter, SDPA, dynamic KV, prefill 512, 16,384 context, native
  EOS 151645/151643, pad 151645. Its historical MCQA instructions present
  the same TARGET and ten complete records as OPTIONS with pinned A–J
  mappings. The strict historical parser trims whitespace, accepts one
  uppercase A–K with an optional terminal period, and resolves the rank and ID
  from the bound option. K is a valid abstention. No JSON prompt, grammar or
  validator is applied to MCQA.

The checks verified local model and tokenizer bytes and recorded system/user
messages, exact token counts and digests, and the applicable schema or mapping.
The shared evidence digest binds both plans. No generation model was loaded.
[Shared evidence](may_shared_evidence.json) · [Request manifest](may_local_manifest.json) ·
[Model and runtime manifest](may_local_runtime_resources.json) ·
[Qwen requests](qwen_constrained_json.requests.jsonl.gz) ·
[MetaboLLM requests](metabolm_mcqa.requests.jsonl.gz)

### Execution gap and review gate

The public grounded pipeline has a structured JSON provider contract. Its
existing transport injection can consume a local Qwen response envelope,
but the Cook frozen-evidence runner is not a public Qwen backend. The
smallest case-study bridge is an offline runner over the frozen plan that
calls the pinned Cook Qwen session, verifies both schemas, and passes the
response envelope into the existing production validator. MCQA cannot pass
through the JSON-only response classifier. Run the retained validation
generation configuration against this plan in a local runner and score with
the historical letter parser. Bind the reviewed option mapping at parse time.
Both runners can share the immutable T1 candidate/TARGET records and a
common scored output export. No public switch or backend change is needed.
Implement and exercise the execution bridge only after review of the plan.

The proposed output directory is a new
`_rrf_grounded_work/may_sershen_phase3e_local/`. Persist one raw response and
terminal status per request, with token counts, runtime and resource identities.
Seal each 22-row ledger before joining references. Export strict selections,
abstentions and classified failures by reaction and method, an SSX audit,
reference-positive accuracy, appropriate no-match abstention, false selection,
coverage, precision, overall correct outcomes and comparison on the same
frozen evidence. Include an annotated SBML per reviewed export, evidence records,
the original model, reviewed species table, and a biological review of ambiguous
cofactor and lumped reactions. Preserve reason and confidence where the original
format emits them. The reviewer should authorize each of the 44 requests before
execution. The plan contains no inference results.
