# Phase 3E.3 reporting correction

The frozen primary ledger contains 220 terminal responses, one greedy execution
per reaction, model and arm. The separate smoke records and unexecuted GPT plans
are outside those counts. REG-001 excludes zero May reactions. Each arm therefore
includes 15 reviewed positives and seven reviewed no-match reactions.

Report strict outcomes from `local/execution_reg001/reaction_outcomes.csv`.
Among 97 failed or noncompliant outputs with interpretable intent, 60 named an
accepted reference. That diagnostic belongs outside primary accuracy and
leaves the frozen outcome scores and raw ledger intact. For Qwen, v13 and v9
became valid selections once the response rank agreed with an ID already named
in the earlier arm. Qwen selected R00267 on v3/v4 in every arm. MetaboLLM already
named R00267 before EC enrichment and its v4 response became compliant in S4.

Qwen S3 and S4 both scored 14/15 positive and 14/22 overall with 22/22 full
compliance. MetaboLLM improved from 1/22 to 17/22 full compliance and from
1/15 to 13/15 correct positives. Its S4 response selected a candidate on
four no-match cases. Every arm had 0/7 appropriate no-match abstentions.
These results support an explicit response contract and document a remaining
biological abstention limitation.

The previously published comparison evaluated Qwen with JSON and MetaboLLM with
JSON and MCQA. It did not evaluate Qwen MCQA. Cook–Antotate used constrained
Qwen JSON on a separate model. The original archived May reaction trace is
GPT-6.1-terra. The 969/1,350 benchmark results and the later collaborator
summary remain separate from this experiment.
