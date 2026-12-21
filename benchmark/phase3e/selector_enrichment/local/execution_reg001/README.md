# Phase 3E.3 corrected local execution

| Model | Selector | Correct positive selections | Valid no-match abstentions | Correct outcomes | Wrong selections | Schema compliance | Full compliance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen | S0 | 11/15 | 0/7 | 11/22 | 8 | 100% | 86% |
| qwen | S1 | 12/15 | 0/7 | 12/22 | 8 | 100% | 91% |
| qwen | S2 | 13/15 | 0/7 | 13/22 | 8 | 100% | 95% |
| qwen | S3 | 14/15 | 0/7 | 14/22 | 8 | 100% | 100% |
| qwen | S4 | 14/15 | 0/7 | 14/22 | 8 | 100% | 100% |
| metabollm | S0 | 0/15 | 0/7 | 0/22 | 0 | 5% | 0% |
| metabollm | S1 | 1/15 | 0/7 | 1/22 | 0 | 9% | 5% |
| metabollm | S2 | 0/15 | 0/7 | 0/22 | 0 | 5% | 0% |
| metabollm | S3 | 1/15 | 0/7 | 1/22 | 0 | 5% | 5% |
| metabollm | S4 | 13/15 | 0/7 | 13/22 | 4 | 82% | 77% |

Results use 220 terminal primary records with one greedy pass for each of 22 reactions, five arms, and two models. The 15 reviewed reference-positive and seven no-match rows remain eligible under REG-001. Pipeline and selector denominators are both 22 per arm and model. No deterministic SSX skips occurred.

Schema compliance means strict model JSON and fields. Full compliance adds evidence membership and abstention checks. The primary accuracy denominators include schema, evidence, generation-limit and operational failures. Paid requests and smoke outputs are excluded.

The raw inference gzip is joined to reviewed May references only after inference_freeze.json pins the complete raw ledger. Exact corrected request and candidate identities appear in each raw record and in the execution plan manifest. Paired detail in reaction_regressions.csv includes every aligned reaction. The six PDF/PNG figures use model_configuration_metrics.csv, paired_comparisons.csv and reaction_outcomes.csv.

## Paired comparisons

- qwen/S0 → qwen/S1. 1 recovered and 0 lost correct outcomes. 1 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +1, input tokens by -780, and generated tokens by -218.
- qwen/S1 → qwen/S2. 1 recovered and 0 lost correct outcomes. 1 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +1, input tokens by +877, and generated tokens by +337.
- qwen/S2 → qwen/S3. 1 recovered and 0 lost correct outcomes. 1 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +1, input tokens by +1037, and generated tokens by +144.
- qwen/S3 → qwen/S4. 0 recovered and 0 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +0, input tokens by +1210, and generated tokens by +1346.
- qwen/S0 → qwen/S4. 3 recovered and 0 lost correct outcomes. 3 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +3, input tokens by +2344, and generated tokens by +1609.
- metabollm/S0 → metabollm/S1. 1 recovered and 0 lost correct outcomes. 1 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +1, input tokens by -780, and generated tokens by +318.
- metabollm/S1 → metabollm/S2. 0 recovered and 1 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -1, input tokens by +877, and generated tokens by -427.
- metabollm/S2 → metabollm/S3. 1 recovered and 0 lost correct outcomes. 1 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +1, input tokens by +1037, and generated tokens by +511.
- metabollm/S3 → metabollm/S4. 12 recovered and 0 lost correct outcomes. 12 new correct selections, 4 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +16, input tokens by +1210, and generated tokens by +342.
- metabollm/S0 → metabollm/S4. 13 recovered and 0 lost correct outcomes. 13 new correct selections, 4 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by +17, input tokens by +2344, and generated tokens by +744.
- qwen/S0 → metabollm/S0. 0 recovered and 11 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -19, input tokens by +0, and generated tokens by -1275.
- qwen/S1 → metabollm/S1. 0 recovered and 11 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -19, input tokens by +0, and generated tokens by -739.
- qwen/S2 → metabollm/S2. 0 recovered and 13 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -21, input tokens by +0, and generated tokens by -1503.
- qwen/S3 → metabollm/S3. 0 recovered and 13 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -21, input tokens by +0, and generated tokens by -1136.
- qwen/S4 → metabollm/S4. 0 recovered and 1 lost correct outcomes. 0 new correct selections, 0 new incorrect selections, and 0 new valid abstentions. Valid no-match abstentions changed by +0, fully compliant responses by -5, input tokens by +0, and generated tokens by -2140.
