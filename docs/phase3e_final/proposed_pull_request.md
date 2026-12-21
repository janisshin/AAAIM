# Integrate identifier-free reaction retrieval and enriched selector evidence

Proposed base `janisshin/AAAIM:main` and head
`feature/phase3e-final-integration`.

- Integrate upstream REG-001 and retain the existing SSX option and default.
- Make the verified T1 serializers the grounded default with the pinned
  Phase 3B checkpoint and catalog. Preserve internal ChEBI evidence.
- Use the S3 TARGET and clarify the existing abstention contract as tested in S4.
  Keep the existing candidate records, response schema and semantic validator.
- Add offline exact-ranking, prompt, resource and API verification. Keep the
  historical research artifacts on `benchmark/phase3e/query_simplification`.
- Stage the matched 22-reaction Qwen constrained JSON and MetaboLLM MCQA
  case-study plans for separate review. Document the offline runner gap.

The 969-validation and 22-May replay exactly matches the selected T1 rankings.
The 22 May TARGET/EVIDENCE inputs match S3 and the final instructions match
S4. The local study still observed zero appropriate no-match abstentions.
The [integration report](README.md) records the evidence and limitations.
