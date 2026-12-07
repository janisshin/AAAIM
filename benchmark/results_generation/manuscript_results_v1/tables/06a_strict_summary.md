| population | method | C | N | accuracy | conditional_accuracy | precision | coverage | incorrect | abstentions | failures | response_compliance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | R8 | 879 | 969 | 0.907120743034 | 0.925263157895 | 0.907120743034 | 1 | 90 | NA | NA | not_applicable |
| validation | qwen_json | 889 | 969 | 0.917440660475 | 0.935789473684 | 0.942735949099 | 0.973168214654 | 54 | 0 | 26 | JSON contract |
| validation | metabolm_json | 38 | 969 | 0.0392156862745 | 0.04 | 0.904761904762 | 0.0433436532508 | 4 | 0 | 927 | JSON contract |
| validation | metabolm_mcqa | 904 | 969 | 0.932920536636 | 0.951578947368 | 0.933884297521 | 0.998968008256 | 64 | 1 | 0 | letter contract |
| heldout | R8 | 1151 | 1350 | 0.852592592593 | 0.892248062016 | 0.852592592593 | 1 | 199 | NA | NA | not_applicable |
| heldout | qwen_json | 1199 | 1350 | 0.888148148148 | 0.929457364341 | 0.909021986353 | 0.977037037037 | 120 | 2 | 29 | JSON contract |
| heldout | metabolm_json | 68 | 1350 | 0.0503703703704 | 0.0527131782946 | 0.860759493671 | 0.0585185185185 | 11 | 0 | 1271 | JSON contract |
| heldout | metabolm_mcqa | 1212 | 1350 | 0.897777777778 | 0.939534883721 | 0.90447761194 | 0.992592592593 | 128 | 9 | 1 | letter contract |
