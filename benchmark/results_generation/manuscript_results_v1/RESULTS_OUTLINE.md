# Manuscript Results outline

All claims below refer to the verified local comparisons; GPT is pending.

## 1. Fine-tuning substantially improves the matched small encoder

R4 minus R3 Recall@10: validation +68.52 percentage points (95% paired cluster CI +45.39 to +77.91); held-out +73.63 percentage points (95% paired cluster CI +27.21 to +78.69). This comparison holds initializer and original query fixed. Epoch selection used validation, with one training run; it does not quantify training-seed uncertainty.

Suggested evidence: Figures 1–2; Tables 2–4; protocol_v1/retrieval_matrix.json; validation_v1/retrieval_metrics.json; heldout_retrieval_v2/retrieval_metrics.json.

## 2. Canonical enrichment has component-specific evidence

P1 BM25 R6 minus R1 Recall@10: validation +5.47 percentage points (95% paired cluster CI +1.12 to +34.62); held-out +1.26 percentage points (95% paired cluster CI +0.63 to +9.44). Q2 dense R7 minus R4: validation +1.86 percentage points (95% paired cluster CI +0.23 to +14.74); held-out -0.37 percentage points (95% paired cluster CI -0.92 to +5.34). The dense held-out point estimate is negative and its interval crosses zero, so a general claim that dense enrichment improves held-out recall is unsupported. Query and execution differences prevent a single-factor causal interpretation.

Suggested evidence: Figure 2; Tables 4 and 4c; pipeline_freeze_v3/freeze_manifest.json.

## 3. Fusion benefits vary across populations and components

R8 minus R6 Recall@10: validation +0.62 percentage points (95% paired cluster CI -0.77 to +3.86); held-out -0.44 percentage points (95% paired cluster CI -8.05 to +0.18). R6 exceeds R8 on all five held-out point estimates: recall_at_1 88.9630% vs 85.2593%, recall_at_3 93.4074% vs 92.0741%, recall_at_5 95.3333% vs 94.1481%, recall_at_10 96.0000% vs 95.5556%, mrr_at_10 91.4898% vs 88.9741%. Some paired intervals cross zero. R8 remains the pre-frozen selection input; no retrospective substitution of R6 is justified. Historical R5 minus R1 held-out Recall@10 is -0.15 percentage points (95% paired cluster CI -5.88 to +0.38).

Suggested evidence: Figures 1–2 and S5; Tables 3–4.

## 4. Selection adds correct annotations to frozen R8, with regressions accounted for

Held-out Qwen JSON 1,199/1,350 (88.81%) versus R8 1,151/1,350 (85.26%); paired difference +3.56 percentage points (95% paired cluster CI +0.00 to +8.91). Qwen corrects 82 previously wrong predictions and loses 34 previously correct predictions (29 wrong selections, five failures): net +48. MCQA 1,212/1,350 (89.78%); difference from R8 +4.52 percentage points (95% paired cluster CI +3.43 to +19.60). MCQA corrects 65 and loses four (all wrong selections): net +61. Gross correction and net improvement are distinct. MCQA minus Qwen is +0.96 percentage points (95% paired cluster CI +0.03 to +13.22).

Suggested evidence: Figures 3 and 6–7; Tables 4b, 8 and S3; heldout_selection_v1/analysis/all_results.json.

## 5. Strict output reliability limits MetaboLLM JSON

MetaboLLM JSON held-out strict 68/1,350 (5.04%) versus supplementary relaxed 1,229/1,350 (91.04%). Qwen held-out relaxed 1,209/1,350 (89.56%). The same responses yield very different outcomes under contract enforcement and historical recovery. This is evidence of recoverable reference-selection capability, not strict production reliability. No replacement responses or new recovery operations were generated. Qwen versus MetaboLLM does not isolate individual training stages.

Suggested evidence: Figures 4–5 and S3; Tables 6–7c, 9b–9c.

## 6. MCQA is a reliable operational interface for the evaluated MetaboLLM configuration

Approved MCQA format: validation 969/969, heldout 1349/1350. Held-out MCQA has one generation failure, no parsing/schema/semantic primary failures, and nine valid abstentions. The format permits a terminal period. Prompt, output format and allowance all differ from JSON; this does not establish improved intrinsic biochemical reasoning or a benefit unique to MetaboLLM. Qwen MCQA was not evaluated.

Suggested evidence: Figures 5 and S4; Tables 5 and 9d.

## 7. Abstention remains weak and gains are concentrated

On the 60 reference-absent held-out reactions, MCQA abstains on five (8.33%), returns 55 valid wrong exact-reference answers, and has no failures; Qwen abstains on zero, returns 51 wrong answers and has nine failures. MCQA also abstains on four of 1,290 reference-present reactions. Missing references do not establish biological invalidity. MCQA improves seven of 21 held-out clusters and worsens none; its largest three improving clusters contribute 83.61% of positive net counts. Qwen improves six clusters, worsens four, and its largest three contribute 94.23% of positive net counts. Reaction-weighted and model/cluster macro estimates differ sharply (Table S2).

Suggested evidence: Figures 7 and S1–S2; Tables 9, S1 (local-only identifiers), S2–S3.

## 8. Short-form selection is much faster under the measured configurations

Held-out MCQA generation 0.8867 h; Qwen 10.6452 h; MetaboLLM JSON 10.6905 h. Elapsed-run runtime ratios versus MCQA are 11.889 for Qwen and 11.930 for MetaboLLM JSON. Latencies include all completed attempts, including invalid responses; there are no silent runtime retries. Output allowances are 16 versus 2,048 tokens. Reservation is allocator-reported and can exceed physical GPU capacity; it is not resident physical VRAM.

Suggested evidence: Figure 8; Tables 10–10c; completed_runs/*/manifest.json.
