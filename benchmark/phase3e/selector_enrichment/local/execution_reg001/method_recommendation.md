# Method recommendation for review

No arm is ready for adoption. Every arm had zero valid abstentions on the seven no-match reactions.
For a separately reviewed broader development comparison, prioritize Qwen S0 versus S3. S3 is the
earliest Qwen arm with 14/15 correct positive selections and full compliance. S4 tied its outcomes
and consumed more tokens. Retain MetaboLLM S4 as a secondary research comparator if the follow-up
has a reason to measure its stronger instruction sensitivity. Defer paid GPT. A paid comparison
could later test whether another model handles the no-match cases under the same frozen evidence.

For Qwen, accession removal recovered v12, canonical names recovered v13, and EC enrichment recovered v9.
The earlier v13 and v9 outputs already named their respective references with wrong candidate ranks, so
those two gains reflect compliance rather than newly correct intended IDs. The baseline v12 reply
set abstain=false with null selection fields and a nonempty abstention reason.
MetaboLLM's S4 gain was dominated by schema compliance. It also produced four wrong compliant selections on
the no-match cases. The clarified instruction improved its format and did not yield a valid abstention.

## Identifier removal, canonical names, EC and abstention instructions

- qwen S0 → S1 changed correct selections by +1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +1.
- qwen S1 → S2 changed correct selections by +1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +1.
- qwen S2 → S3 changed correct selections by +1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +1.
- qwen S3 → S4 changed correct selections by +0, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +0.
- metabollm S0 → S1 changed correct selections by +1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +1.
- metabollm S1 → S2 changed correct selections by -1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by -1.
- metabollm S2 → S3 changed correct selections by +1, appropriate no-match abstentions by +0, incorrect selections by +0, and fully compliant responses by +1.
- metabollm S3 → S4 changed correct selections by +12, appropriate no-match abstentions by +0, incorrect selections by +4, and fully compliant responses by +16.

## v3 and v4

- qwen v3: S1 correct_selection, S2 correct_selection, S3 correct_selection.
- qwen v4: S1 correct_selection, S2 correct_selection, S3 correct_selection.
- metabollm v3: S1 schema_invalid, S2 schema_invalid, S3 schema_invalid.
- metabollm v4: S1 schema_invalid, S2 schema_invalid, S3 schema_invalid.

Canonical-name and local EC benefits must be interpreted from those paired transitions. The overall
counts also reflect whether a plausible selection was emitted in a compliant record. See the priority
cases and response-compliance table for the unchanged primary statuses and separate diagnostic intent.
Qwen selected R00267 on v3 and v4 in every arm. MetaboLLM already intended R00267 before EC enrichment.
S3 did not resolve a v3/v4 error for either model. MetaboLLM's v4 became compliant only in S4. Neither
model demonstrated a valid SBML-only abstention on v6. A reference agreement there cannot establish
cofactor discrimination.

## Matched models

- S0. Qwen 11/22, MetaboLLM 0/22 correct overall. Full compliance 86% and 0%, respectively.
- S1. Qwen 12/22, MetaboLLM 1/22 correct overall. Full compliance 91% and 5%, respectively.
- S2. Qwen 13/22, MetaboLLM 0/22 correct overall. Full compliance 95% and 0%, respectively.
- S3. Qwen 14/22, MetaboLLM 1/22 correct overall. Full compliance 100% and 5%, respectively.
- S4. Qwen 14/22, MetaboLLM 13/22 correct overall. Full compliance 100% and 77%, respectively.

The models share a base checkpoint and differ in adapter and output limits. The Qwen experimental
transport uses prompted JSON instead of its historical constrained decoding. MetaboLLM used the locally
pinned established adapter digest. Therefore matched differences cannot be attributed to adapter training
alone. Each result is one greedy pass on a 22-reaction reviewed development case and does not establish
repeat stability, statistical significance, or generalization.
