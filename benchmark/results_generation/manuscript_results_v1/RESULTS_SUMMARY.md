# Reaction annotation results: verified local experiments

Validation/development and held-out populations are reported separately. The held-out partition was frozen for the final pipeline evaluation but had historical full-corpus exposure. GPT remains deferred; these are completed local comparisons, not the complete originally planned model comparison.

## Retrieval

| population | method | N | reference_present_top10 | reference_absent_top10 | recall_at_1 | recall_at_1_numerator | recall_at_3 | recall_at_3_numerator | recall_at_5 | recall_at_5_numerator | recall_at_10 | recall_at_10_numerator | mrr_at_10 | mrr_at_10_numerator |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | R1 | 969 | 891 | 78 | 0.780185758514 | 756 | 0.884416924665 | 857 | 0.901960784314 | 874 | 0.919504643963 | 891 | 0.83293159369 | 225991/280 |
| validation | R2 | 969 | 761 | 208 | 0.43137254902 | 418 | 0.626418988648 | 607 | 0.722394220846 | 700 | 0.785345717234 | 761 | 0.550519272036 | 672151/1260 |
| validation | R3 | 969 | 229 | 740 | 0.047471620227 | 46 | 0.120743034056 | 117 | 0.15995872033 | 155 | 0.236326109391 | 229 | 0.0981456910249 | 11983/126 |
| validation | R4 | 969 | 893 | 76 | 0.84004127967 | 814 | 0.897832817337 | 870 | 0.91124871001 | 883 | 0.921568627451 | 893 | 0.871584189231 | 266038/315 |
| validation | R5 | 969 | 923 | 46 | 0.876160990712 | 849 | 0.928792569659 | 900 | 0.937048503612 | 908 | 0.952528379773 | 923 | 0.902242534441 | 275396/315 |
| validation | R6 | 969 | 944 | 25 | 0.887512899897 | 860 | 0.953560371517 | 924 | 0.962848297214 | 933 | 0.974200206398 | 944 | 0.922531000704 | 225271/252 |
| validation | R7 | 969 | 911 | 58 | 0.85036119711 | 824 | 0.917440660475 | 889 | 0.927760577915 | 899 | 0.940144478844 | 911 | 0.885842465641 | 2163121/2520 |
| validation | R8 | 969 | 950 | 19 | 0.907120743034 | 879 | 0.954592363261 | 925 | 0.964912280702 | 935 | 0.980392156863 | 950 | 0.933282143267 | 2278963/2520 |
| heldout | R1 | 1350 | 1279 | 71 | 0.862222222222 | 1164 | 0.914814814815 | 1235 | 0.94 | 1269 | 0.947407407407 | 1279 | 0.892325396825 | 337299/280 |
| heldout | R2 | 1350 | 802 | 548 | 0.30962962963 | 418 | 0.433333333333 | 585 | 0.506666666667 | 684 | 0.594074074074 | 802 | 0.393180188125 | 1337599/2520 |
| heldout | R3 | 1350 | 218 | 1132 | 0.0303703703704 | 41 | 0.0666666666667 | 90 | 0.097037037037 | 131 | 0.161481481481 | 218 | 0.060121399177 | 29219/360 |
| heldout | R4 | 1350 | 1212 | 138 | 0.757037037037 | 1022 | 0.86 | 1161 | 0.883703703704 | 1193 | 0.897777777778 | 1212 | 0.811962669018 | 2762297/2520 |
| heldout | R5 | 1350 | 1277 | 73 | 0.861481481481 | 1163 | 0.917777777778 | 1239 | 0.93037037037 | 1256 | 0.945925925926 | 1277 | 0.890761610817 | 3030371/2520 |
| heldout | R6 | 1350 | 1296 | 54 | 0.88962962963 | 1201 | 0.934074074074 | 1261 | 0.953333333333 | 1287 | 0.96 | 1296 | 0.914897707231 | 518747/420 |
| heldout | R7 | 1350 | 1207 | 143 | 0.722222222222 | 975 | 0.845925925926 | 1142 | 0.877777777778 | 1185 | 0.894074074074 | 1207 | 0.788907995297 | 536773/504 |
| heldout | R8 | 1350 | 1290 | 60 | 0.852592592593 | 1151 | 0.920740740741 | 1243 | 0.941481481481 | 1271 | 0.955555555556 | 1290 | 0.889741034685 | 3026899/2520 |

Rates above are proportions. MRR numerators use exact rational sums; all eligible reactions remain in denominators. Cluster intervals and signed/absolute between-population differences are in Tables 3 and 3b.

## Strict selection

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

Retrieval response-compliance fields are not applicable. Full numerator/denominator and interval records are in Table 6; supplementary relaxed results are in Table 7.

## Supported findings

### 1. Fine-tuning substantially improves the matched small encoder

R4 minus R3 Recall@10: validation +68.52 percentage points (95% paired cluster CI +45.39 to +77.91); held-out +73.63 percentage points (95% paired cluster CI +27.21 to +78.69). This comparison holds initializer and original query fixed. Epoch selection used validation, with one training run; it does not quantify training-seed uncertainty.

Evidence: Figures 1–2; Tables 2–4; protocol_v1/retrieval_matrix.json; validation_v1/retrieval_metrics.json; heldout_retrieval_v2/retrieval_metrics.json.

### 2. Canonical enrichment has component-specific evidence

P1 BM25 R6 minus R1 Recall@10: validation +5.47 percentage points (95% paired cluster CI +1.12 to +34.62); held-out +1.26 percentage points (95% paired cluster CI +0.63 to +9.44). Q2 dense R7 minus R4: validation +1.86 percentage points (95% paired cluster CI +0.23 to +14.74); held-out -0.37 percentage points (95% paired cluster CI -0.92 to +5.34). The dense held-out point estimate is negative and its interval crosses zero, so a general claim that dense enrichment improves held-out recall is unsupported. Query and execution differences prevent a single-factor causal interpretation.

Evidence: Figure 2; Tables 4 and 4c; pipeline_freeze_v3/freeze_manifest.json.

### 3. Fusion benefits vary across populations and components

R8 minus R6 Recall@10: validation +0.62 percentage points (95% paired cluster CI -0.77 to +3.86); held-out -0.44 percentage points (95% paired cluster CI -8.05 to +0.18). R6 exceeds R8 on all five held-out point estimates: recall_at_1 88.9630% vs 85.2593%, recall_at_3 93.4074% vs 92.0741%, recall_at_5 95.3333% vs 94.1481%, recall_at_10 96.0000% vs 95.5556%, mrr_at_10 91.4898% vs 88.9741%. Some paired intervals cross zero. R8 remains the pre-frozen selection input; no retrospective substitution of R6 is justified. Historical R5 minus R1 held-out Recall@10 is -0.15 percentage points (95% paired cluster CI -5.88 to +0.38).

Evidence: Figures 1–2 and S5; Tables 3–4.

### 4. Selection adds correct annotations to frozen R8, with regressions accounted for

Held-out Qwen JSON 1,199/1,350 (88.81%) versus R8 1,151/1,350 (85.26%); paired difference +3.56 percentage points (95% paired cluster CI +0.00 to +8.91). Qwen corrects 82 previously wrong predictions and loses 34 previously correct predictions (29 wrong selections, five failures): net +48. MCQA 1,212/1,350 (89.78%); difference from R8 +4.52 percentage points (95% paired cluster CI +3.43 to +19.60). MCQA corrects 65 and loses four (all wrong selections): net +61. Gross correction and net improvement are distinct. MCQA minus Qwen is +0.96 percentage points (95% paired cluster CI +0.03 to +13.22).

Evidence: Figures 3 and 6–7; Tables 4b, 8 and S3; heldout_selection_v1/analysis/all_results.json.

### 5. Strict output reliability limits MetaboLLM JSON

MetaboLLM JSON held-out strict 68/1,350 (5.04%) versus supplementary relaxed 1,229/1,350 (91.04%). Qwen held-out relaxed 1,209/1,350 (89.56%). The same responses yield very different outcomes under contract enforcement and historical recovery. This is evidence of recoverable reference-selection capability, not strict production reliability. No replacement responses or new recovery operations were generated. Qwen versus MetaboLLM does not isolate individual training stages.

Evidence: Figures 4–5 and S3; Tables 6–7c, 9b–9c.

### 6. MCQA is a reliable operational interface for the evaluated MetaboLLM configuration

Approved MCQA format: validation 969/969, heldout 1349/1350. Held-out MCQA has one generation failure, no parsing/schema/semantic primary failures, and nine valid abstentions. The format permits a terminal period. Prompt, output format and allowance all differ from JSON; this does not establish improved intrinsic biochemical reasoning or a benefit unique to MetaboLLM. Qwen MCQA was not evaluated.

Evidence: Figures 5 and S4; Tables 5 and 9d.

### 7. Abstention remains weak and gains are concentrated

On the 60 reference-absent held-out reactions, MCQA abstains on five (8.33%), returns 55 valid wrong exact-reference answers, and has no failures; Qwen abstains on zero, returns 51 wrong answers and has nine failures. MCQA also abstains on four of 1,290 reference-present reactions. Missing references do not establish biological invalidity. MCQA improves seven of 21 held-out clusters and worsens none; its largest three improving clusters contribute 83.61% of positive net counts. Qwen improves six clusters, worsens four, and its largest three contribute 94.23% of positive net counts. Reaction-weighted and model/cluster macro estimates differ sharply (Table S2).

Evidence: Figures 7 and S1–S2; Tables 9, S1 (local-only identifiers), S2–S3.

### 8. Short-form selection is much faster under the measured configurations

Held-out MCQA generation 0.8867 h; Qwen 10.6452 h; MetaboLLM JSON 10.6905 h. Elapsed-run runtime ratios versus MCQA are 11.889 for Qwen and 11.930 for MetaboLLM JSON. Latencies include all completed attempts, including invalid responses; there are no silent runtime retries. Output allowances are 16 versus 2,048 tokens. Reservation is allocator-reported and can exceed physical GPU capacity; it is not resident physical VRAM.

Evidence: Figure 8; Tables 10–10c; completed_runs/*/manifest.json.
