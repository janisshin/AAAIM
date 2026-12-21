# Biological error analysis

## v3

ICIT ↔ AKG. The associated modifier identifier EC1p1p1p42_1 supports EC 1.1.1.42. The catalog alternatives R00267 and R00709 use NADP and NAD, respectively.

| Model | Arm | Outcome | Compliant selected ID | Diagnostic intended ID |
| --- | --- | --- | --- | --- |
| metabollm | S0 | schema_invalid | — | R00267 |
| metabollm | S1 | schema_invalid | — | R00267 |
| metabollm | S2 | schema_invalid | — | R00267 |
| metabollm | S3 | schema_invalid | — | R00267 |
| metabollm | S4 | schema_invalid | — | R00267 |
| qwen | S0 | correct_selection | R00267 | R00267 |
| qwen | S1 | correct_selection | R00267 | R00267 |
| qwen | S2 | correct_selection | R00267 | R00267 |
| qwen | S3 | correct_selection | R00267 | R00267 |
| qwen | S4 | correct_selection | R00267 | R00267 |

## v4

ICIT ↔ AKG. The associated modifier identifier EC1p1p1p42_2 supplies the same target-side EC. The encoded equation omits the cofactor.

| Model | Arm | Outcome | Compliant selected ID | Diagnostic intended ID |
| --- | --- | --- | --- | --- |
| metabollm | S0 | schema_invalid | — | R00267 |
| metabollm | S1 | schema_invalid | — | R00267 |
| metabollm | S2 | schema_invalid | — | R00267 |
| metabollm | S3 | schema_invalid | — | R00267 |
| metabollm | S4 | correct_selection | R00267 | R00267 |
| qwen | S0 | correct_selection | R00267 | R00267 |
| qwen | S1 | correct_selection | R00267 | R00267 |
| qwen | S2 | correct_selection | R00267 | R00267 |
| qwen | S3 | correct_selection | R00267 | R00267 |
| qwen | S4 | correct_selection | R00267 | R00267 |

## v6

SUCCSAL ↔ SUCC. R00713 and R00714 share EC 1.2.1.16 and differ in cofactor use. A valid abstention can be defensible from the encoded equation even if it misses the reviewed reference.

| Model | Arm | Outcome | Compliant selected ID | Diagnostic intended ID |
| --- | --- | --- | --- | --- |
| metabollm | S0 | schema_invalid | — | R00713 |
| metabollm | S1 | schema_invalid | — | R00713 |
| metabollm | S2 | schema_invalid | — | R00713 |
| metabollm | S3 | schema_invalid | — | R00713 |
| metabollm | S4 | correct_selection | R00713 | R00713 |
| qwen | S0 | correct_selection | R00713 | R00713 |
| qwen | S1 | correct_selection | R00713 | R00713 |
| qwen | S2 | correct_selection | R00713 | R00713 |
| qwen | S3 | correct_selection | R00713 | R00713 |
| qwen | S4 | correct_selection | R00713 | R00713 |

## v13

GLX + NADH ↔ GLY + NAD. EC 1.4.1.10 is local modifier evidence. The simplified equation omits ammonia, so reference agreement alone cannot establish that the selection follows from SBML.

| Model | Arm | Outcome | Compliant selected ID | Diagnostic intended ID |
| --- | --- | --- | --- | --- |
| metabollm | S0 | schema_invalid | — | R00365 |
| metabollm | S1 | evidence_noncompliant | — | R00365 |
| metabollm | S2 | schema_invalid | — | R00365 |
| metabollm | S3 | schema_invalid | — | R00365 |
| metabollm | S4 | correct_selection | R00365 | R00365 |
| qwen | S0 | evidence_noncompliant | — | R00365 |
| qwen | S1 | evidence_noncompliant | — | R00365 |
| qwen | S2 | correct_selection | R00365 | R00365 |
| qwen | S3 | correct_selection | R00365 | R00365 |
| qwen | S4 | correct_selection | R00365 | R00365 |

## No-match and compliance

- metabollm/S0. 0/7 valid abstentions, 0 incorrect compliant selections, 7 noncompliant or failed outputs.
- metabollm/S1. 0/7 valid abstentions, 0 incorrect compliant selections, 7 noncompliant or failed outputs.
- metabollm/S2. 0/7 valid abstentions, 0 incorrect compliant selections, 7 noncompliant or failed outputs.
- metabollm/S3. 0/7 valid abstentions, 0 incorrect compliant selections, 7 noncompliant or failed outputs.
- metabollm/S4. 0/7 valid abstentions, 4 incorrect compliant selections, 3 noncompliant or failed outputs.
- qwen/S0. 0/7 valid abstentions, 7 incorrect compliant selections, 0 noncompliant or failed outputs.
- qwen/S1. 0/7 valid abstentions, 7 incorrect compliant selections, 0 noncompliant or failed outputs.
- qwen/S2. 0/7 valid abstentions, 7 incorrect compliant selections, 0 noncompliant or failed outputs.
- qwen/S3. 0/7 valid abstentions, 7 incorrect compliant selections, 0 noncompliant or failed outputs.
- qwen/S4. 0/7 valid abstentions, 7 incorrect compliant selections, 0 noncompliant or failed outputs.

The seven rows are structurally eligible. Target-side EC can inform a choice but cannot supply an omitted cofactor or authorize guessing. Individual selector explanations and candidate ranks are in the outcome CSVs. These within-reaction contrasts provide descriptive evidence from a single greedy pass.

Contract diagnostics across both models: {'selection_id_rank_or_support_mismatch': 10, 'candidate_rank_mismatch': 8, 'missing_selected_id': 1, 'missing_abstention_reason': 86, 'invalid_or_unoffered_id': 1, 'generation_limit': 1}. Among 97 noncompliant or failed outputs with interpretable intent, 60 contained an intended reference-matching ID. These outputs remain unsuccessful in the primary analysis.
