# Proposed Prompt 11 persistence recovery — approval required

No second retrieval has been executed. The [patch](prompt11_recovery_proposal.patch)
has not been applied. The original failed adapter, approval, contract and
journal remain unchanged. The existing species handoff remains valid.

The exact root cause is reproducible without retrieving anything: passing
the actual preflight resource manifest to `runner.seal` fails because
`reference_runtime` has a forbidden prefix. The field contains historical CPU
version metadata. Keep that comparison in the separate parity report and
public approval manifest; retain only explicitly allowed current resource
fields inside the prediction artifact. Do not weaken the existing isolation
guard or rename actual evaluation content to bypass it.

The proposed case-study patch:

1. Uses the tested `prediction_resources` allowlist, preserving current
   checkpoint/catalog/enrichment/runtime/source fingerprints while excluding
   the historical comparison record from the prediction payload.
2. Checks the persisted payload envelope before the first retrieval.
3. Immediately writes each completed reaction record into an exclusive local
   checkpoint, verifies its canonical digest, and journals its serialized hash.
   Final sealing failure then cannot discard all candidate outputs.
4. Uses new `prompt11-...-recovery-v1` run/query directories, a new approval
   record and a separate recovery configuration; nothing is overwritten.
5. Binds the recovery helpers and tests in the new approval contract.

Five regression tests pass, including actual-manifest failure reproduction,
successful allowed-manifest seal/validate roundtrip, continued ground-truth
rejection, checkpoint survival across an induced final failure, exclusive
write protection and compilation of the unapplied patch.

Approval requested: apply this persistence-only case-study patch, run fresh
preflight and applicable regressions, bind a new recovery contract, and rerun
the **same** approved P1/Q2 CPU float32 condition once on all 94 reactions.
Reuse the verified current-runtime document matrix only if all hashes,
runtime identity and existing parity criteria still match. Preserve the
failed attempt as an execution failure. Do not replace or regenerate the
accepted-species handoff, change scientific retrieval settings, add an
ablation or claim the first attempt produced a valid candidate freeze.

The second computation is necessary because candidate arrays were not written
before process exit. It must be explicitly identified as a recovery run and
not silently represented as the original successful execution. The checkpoint
and reference guard remain unchanged; no package, security, production code,
Qwen inference, selection or annotation-export changes are proposed.

After successful freezing, complete overlap/fusion/tie/sink diagnostics and
selection-readiness checks, publish the recovery findings, and stop again
before reaction selection. Selection requires separate explicit approval.
