# AAAIM research project: goals and roadmap

**Status updated:** 2026-12-21  
**Current phase:** Phase 6 — reaction-annotation manuscript writing and research-artifact packaging.  
**Manuscript scope:** One combined AAAIM manuscript. Cameron owns the reaction-annotation contribution; LunaStarr owns the species/gene/protein annotation contribution. Current writing work is restricted to Cameron's reaction portion, including the automated species-to-reaction handoff where it is necessary to describe the reaction case studies. The completeness of LunaStarr's separate results is not certified by this roadmap.

This update reconciles the December 21 read-only repository audit with the author's confirmed manuscript scope. It supersedes the active schedules, draft freeze status, and pending experiment descriptions in the December 19 roadmap. The [complete historical roadmap](https://github.com/janisshin/AAAIM/blob/10e8e8ff11581ae5cb2055ac2e3ccd5c2717d8cc/goals.md) remains available at its immutable prior commit, including original objectives, experimental designs, budgets, approvals, revision history and deferred proposals. Scientific artifacts and historical experiments are not changed.

## Current status

| Workstream | Status | Evidence / disposition |
| --- | --- | --- |
| Phase 1 frozen benchmark | Complete | 5,816 evaluable reactions, 74 models, 54 clusters; frozen benchmark history |
| Phase 2 historical rule-based retrieval | Complete and frozen | Historical motivation and provenance; rule-based matching excluded from the planned reaction-method manuscript scope |
| Phase 3A direct/open-set LLM pilot | Complete under implemented scope | Development pilot, not the final population-wide evaluation |
| Phase 3B learned retrieval | Complete | Matched pretrained and fine-tuned small bi-encoder, BM25 and RRF configuration comparisons |
| Phase 3C grounded selection and human audit | Complete under implemented scope | 163-reaction pilot; 60-case single-reviewer two-pass audit; independent second review deferred |
| Phase 3D biological context enrichment | Complete | P1 lexical and Q2 dense query integration, selected original Phase 3B epoch-1 checkpoint |
| Phase 3E.1 query simplification | Complete | Identifier-free T1 representation |
| Phase 3E.2 matched fine-tuning | Complete | Retain existing Phase 3B checkpoint; T3 research comparator |
| Phase 3E.3 selector evidence enrichment | Complete under bounded scope | 220 local responses on reviewed May–Sershen development case; reporting correction retained |
| Phase 3E.4 final implementation | Complete on fork; upstream review pending | Five focused upstream PRs #29–33 were open at the audit; corresponding fork PRs #4–8 merged |
| Phase 4 routing/uncertainty/abstention | Complete under bounded scope | Existing grounded method retained; no demonstrated calibrated probabilities |
| Phase 5 retrieval robustness | Complete under implemented scope | 163 development reactions, 19 conditions, 3,097 aligned query-condition combinations |
| Phase 5 matched end-to-end robustness | Deferred / unexecuted | 326-request paired plan; no execution authorization; not a prerequisite to begin writing |
| Final local evaluation freeze v3 | Complete for the reported R8 evaluation | Accepted numerical deviation before held-out execution; not a freeze of the later Phase 3E implementation |
| Final validation and held-out retrieval | Complete | 969 and 1,350 reactions, eight retrieval configurations |
| Final validation and held-out local selection | Complete | Qwen JSON, MetaboLLM JSON and MetaboLLM MCQA |
| Final GPT comparison | Deferred / unexecuted | No measurements in final benchmark |
| May–Sershen case study | Complete | Final REG-002 local publication, 21 eligible reactions |
| Cook–Antotate case study | Complete | Corrected REG-001 evaluation, manuscript draft and archived verification |
| Luna MODEL2507280001 request | Separate pending collaborator deliverable | 541-reaction retrieval and request preparation complete; final grounded predictions/review not established in inspected records |
| Phase 6 core results, statistics and figures | Complete | Versioned aggregate manuscript publication |
| Phase 6 reaction manuscript | In progress | Scope confirmed; begin outline, Methods and Results |
| Phase 6 reproducibility/release and collaborator review | Remaining | Verify availability and release claims, permissions, authorship and final review |

**Current order:** construct reaction manuscript outline and evidence index → write Methods → write Results and case studies → write Discussion/limitations and reaction contribution to Introduction → reconcile with collaborator's sections → finalize reproducibility, references, supplementary materials and review. Work on manuscript text need not wait for upstream PR review. Do not reopen exploratory experimentation without identifying a specific scientific need and obtaining a separate decision.

## Scientific objective and manuscript boundaries

The combined AAAIM paper will describe automatic biological model annotation; the current contribution concerns retrieval-grounded annotation of metabolic reactions. The reaction portion should explain the benchmark, biochemical reaction representations, lexical/dense retrieval, fine-tuning, biological enrichment, fusion, constrained selection, abstention and failure handling, and end-to-end case studies. Do not claim that reaction experiments validate general species, gene, protein or protein-complex annotation; those sections belong to the collaborator's work.

As previously agreed, rule-based matching and EM optimization are not part of the planned reaction-method exposition. Historical results remain archived for provenance. Do not silently introduce new headline comparisons or remove historical evidence.

## Authoritative evidence and verified headline results

All numerical claims must be tied to the frozen artifact and population that produced them. Use the [manuscript results package](https://github.com/janisshin/AAAIM/tree/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1) as the source for the final local benchmark, rather than regenerating results or relying on conversational summaries.

### Frozen benchmark and final R8 evaluation

* 5,816 evaluable reactions across 74 models and 54 clusters; 3,497 training-partition members (3,466 usable original training examples), 969 validation reactions, 1,350 held-out reactions; catalog contains 12,312 KEGG reactions.
* The 163-reaction exploratory development pilot is separate from the full validation and held-out evaluations. Phase 3C grounded selection achieved 102/163 exact matches versus 93/163 fusion Top-1. Direct-mode 49/163 and grounded out-of-evidence compliance are distinct endpoints; the 130-to-0 support count is not a biological hallucination rate.
* Final retrieval comparisons (R1–R8) are in Tables 2–4. R8 is the pre-frozen selection input; validation Recall@10 = 950/969 (98.04%), held-out = 1,290/1,350 (95.56%). Enriched BM25 R6 actually has higher held-out Recall@10 (1,296/1,350, 96.00%); do not retrospectively substitute R6 or claim universal hybrid superiority.
* Strict held-out selection accuracy: R8 rank one 1,151/1,350 (85.26%); Qwen JSON 1,199/1,350 (88.81%); MetaboLLM JSON 68/1,350 (5.04%); MetaboLLM MCQA 1,212/1,350 (89.78%). MCQA recovers 65 baseline errors and loses four baseline-correct cases (net +61, +4.52 percentage points); Qwen net +48. Strict scoring is primary and supplementary relaxed recovery must be separately labeled.
* Paired whole-cluster bootstrap estimates, outcome transitions, abstentions, technical failures, efficiency and macro/micro summaries are already generated. MCQA's measured elapsed-run ratio is approximately 12x versus the evaluated JSON configurations on one workstation, not a general hardware or model speed guarantee.

Evidence links within the pinned manuscript package:

- [RESULTS_SUMMARY.md](https://github.com/janisshin/AAAIM/blob/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/RESULTS_SUMMARY.md)
- [METHODS_PROVENANCE.md](https://github.com/janisshin/AAAIM/blob/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/METHODS_PROVENANCE.md)
- [Tables](https://github.com/janisshin/AAAIM/tree/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/tables) and [figures](https://github.com/janisshin/AAAIM/tree/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/figures)
- [LIMITATIONS.md](https://github.com/janisshin/AAAIM/blob/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/LIMITATIONS.md)
- [VERIFICATION.json](https://github.com/janisshin/AAAIM/blob/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/VERIFICATION.json)
- [source_artifacts.json](https://github.com/janisshin/AAAIM/blob/ba1576697bc3ddcb349f5272b1d73352c17bc7f3/benchmark/results_generation/manuscript_results_v1/source_artifacts.json)

### Phase 3E: subsequent development and implementation

The published R8 benchmark used P1/Q2, the original checkpoint and original selector TARGET. The later T1/S3/S4 development must not inherit its held-out accuracy.

* T1 simplifies literal ChEBI accession serialization while preserving internal chemical resolution. Validation BM25 Recall@10 remained 944/969; dense changed 911 to 916/969; fused changed 950 to 949/969; dense truncation decreased from 421 to 41/969.
* Matched T3 retraining achieved 950/969 fused validation Recall@10 but uncertain/concentrated gains and weaker no-EC results; retain the original Phase 3B checkpoint.
* The 220-response selector development study tested S0–S4 on 22 reviewed May–Sershen reactions. Qwen S3/S4 each achieved 14/22 overall correct with 22/22 compliant; MetaboLLM S4 achieved 13/22 correct with 17/22 compliant. All arms had zero appropriate no-match abstentions on seven reviewed cases. Several gains are compliance improvements, not new chemical reasoning.
* Later revised local May evaluation is reported separately. Keep selector transport and output contract differences explicit.

References: [Phase 3E research branch](https://github.com/janisshin/AAAIM/tree/7e44b74500e2908ce8531038b6fd73c92ba7463a/benchmark/phase3e), [final integration and REG-002 reports](https://github.com/janisshin/AAAIM/tree/b56ce477dc0af8855962a00bd80ddc0a7f8f4d41/docs/phase3e_final), and [Phase 3D final integration](https://github.com/janisshin/AAAIM/tree/47086c7e76b96bbcea51f4c7e2eae6b9a267362d/benchmark/phase3d/final_integration).

### May–Sershen case study (development-informed)

Final REG-002 publication: [results/may-sershen-case-study](https://github.com/janisshin/AAAIM/tree/afbddd125567ae853b1993e44fd4ab42c5817940/benchmark/case_studies/may_sershen_final_local). Reviewed species recommendations supplied to the reaction workflow. Of 22 reactions, one biomass row is structurally excluded, leaving 15 reference-positive and six reviewed no-match reactions. RRF Recall@1/5/10 = 15/15 each. Qwen constrained JSON had 14/15 correct positive selections, 0/6 appropriate abstentions and 14/21 overall correct; MetaboLLM MCQA had 14/15, 2/6 and 16/21 respectively. Both had 21/21 compliance. Matched earlier-versus-revised comparison showed no improvement in overall correctness (Qwen 14/21 to 14/21; MetaboLLM 17/21 to 16/21). Do not interpret exclusion as a successful abstention. REG-002 is a metadata substring heuristic, not a biological classifier.

Use README.md, METHODS.md, BIOLOGICAL_INTERPRETATION.md, REPRODUCIBILITY.md, aggregate_metrics.csv and PUBLICATION.md from the pinned package. No additional case-study execution is required for the reported claims.

### Cook–Antotate case study (automated species handoff)

Final case-study branch: [benchmark/cook-antotate-case-study](https://github.com/janisshin/AAAIM/tree/08ce265162c70920047863dfc9b5858be8904510/benchmark/cook_antotate). The original unannotated model provides prediction inputs; annotated supplements inform evaluation. There are 101 species, 94 reaction rows. Automated final species coverage = 54/101. Published cross-reference agreement among evaluable outputs = 18/27 unique and 30/41 any mapped identifier; full mapped-population recovery = 18/35 and 30/50. These are case-specific mapping-agreement metrics, not general species accuracy.

REG-001 excludes 37 verified modeling sinks, leaving 57 eligible reactions. Of these, 49 have strict references and eight are unresolved. RRF Top-10 = 49/49; Top-1 = 46/49; constrained Qwen exact selection = 48/49 (97.96%); paired three gains, one loss; exact two-sided McNemar p=0.625, descriptive given related reactions. Annotation coverage = 57/57; zero abstentions/failures. Do not score unresolved references or exclusions as correct. Corrected baseline reuses 57 verified equivalent historical selections without new inference. Do not infer causal benefit of upstream species identity or independent held-out model status.

Use [FINAL_CASE_STUDY_REPORT.md](https://github.com/janisshin/AAAIM/blob/08ce265162c70920047863dfc9b5858be8904510/benchmark/cook_antotate/manuscript/FINAL_CASE_STUDY_REPORT.md), [MANUSCRIPT_CASE_STUDY_DRAFT.md](https://github.com/janisshin/AAAIM/blob/08ce265162c70920047863dfc9b5858be8904510/benchmark/cook_antotate/manuscript/MANUSCRIPT_CASE_STUDY_DRAFT.md), supplementary methods, claims ledger, figure/table index and archival verification report. Private archive restoration was recorded for 1,311 payload files and 11 scientific seals; one archive copy is a known risk. Local worktree disposition is not a missing scientific result and cannot be certified from GitHub alone.

## Freeze, reproducibility and reporting limitations

- Freeze v3 was explicitly accepted before held-out execution, despite an environment deviation. All 40 aggregate validation retrieval metrics and 969 R8 top-ten orders matched; 968/969 evidence payloads matched exactly. This is accepted empirical validation parity, not byte-for-byte reproduction or a guarantee on new data. See Table 11 and the original freeze artifacts registered in source_artifacts.json.
- Historical full-corpus exposure and outcome-informed cluster-aware splits prevent describing the held-out partition as historically untouched. It was prospective relative to freeze v3. EC provenance and potential pretraining exposure constrain interpretation; one training run does not quantify seed variability.
- Distinguish strict exact-reference correctness, coverage, precision, technical failures and reference-based abstention; missing reference does not establish biological invalidity. Do not claim calibrated confidence. MCQA differs in prompt, response contract and token allowance, and Qwen MCQA was not evaluated on the final benchmark.
- Report pointwise paired cluster bootstrap intervals and model/cluster macro analyses alongside reaction-weighted metrics; do not claim formal multiplicity-adjusted significance.
- Published benchmark verification receipt records 254 source hashes, 250 bootstrap intervals, 178 table records, 40 published metrics, 16 offline tests and 14 visually inspected PDFs. These are historical verified receipts, not a new execution.
- The sanitized publication omits raw private benchmark inputs, per-reaction records, model assets and individual group records. Verify archival accessibility and clearly document the reproduction boundary before submission; never publish private records or redistribute database/model payloads without permission.

## Deferred work and scope closure

The original project roadmap included broader work that is not a blocker to start writing. The current plan is to preserve these records without starting new runs. Final exclusion or inclusion in the manuscript remains an author decision.

| Item | Disposition |
| --- | --- |
| Final GPT comparator | Deferred; no final benchmark measurements |
| Phase 5 matched clean/degraded LLM | Paused, unexecuted; 326 attempts planned, USD 0 authorized in historical plan. Retrieval-only robustness evidence is complete and may be reported as development evidence. Do not claim end-to-end robustness. |
| Independent second reviewer | Explicitly deferred; disclose single-reviewer two-pass limitations |
| Additional fine-tuning seeds, cross-encoder comparisons, calibration | Optional future work; no claims beyond completed study |
| New independent Phase 3E held-out evaluation | Not established; required only for a corresponding generalization claim, not for writing the existing results |
| Luna's 541-reaction model request | Separate collaborator deliverable; historical model/budget plan remains paused and does not authorize execution |
| EM/rule-based method comparison | Outside the intended reaction-method manuscript scope |
| Species/gene/protein benchmarks | Collaborator-owned; do not certify readiness or expand this workstream here |

The [Phase 4 routing report](https://github.com/janisshin/AAAIM/blob/benchmark/phase-4/benchmark/phase4/validation/REPORT.md) retains grounded selection because the best examined simulated call reduction (21/163) did not meet the prespecified 20% adoption criterion. The [Phase 5 report](https://github.com/janisshin/AAAIM/blob/benchmark/phase-5/benchmark/phase5/validation/REPORT.md) contains completed retrieval perturbation results and the incomplete paired selection plan. Neither warrants an automatic optimization cycle.

## Repository and release status

As inspected on December 21, fork main was 10e8e8ff11581ae5cb2055ac2e3ccd5c2717d8cc before this documentation update; upstream main was ba906649e201096bbad6a9b5ab0d7b581af847ec. The public API, enriched retrieval and REG-001 are merged upstream (PRs #25–28; #26 was stacked). Fork PRs #4–8 merged; combined draft fork PR #3 closed without merging in favor of focused changes. Upstream [#29](https://github.com/sys-bio/AAAIM/pull/29) query simplification, [#30](https://github.com/sys-bio/AAAIM/pull/30) metadata hygiene, [#31](https://github.com/sys-bio/AAAIM/pull/31) selector evidence, [#32](https://github.com/sys-bio/AAAIM/pull/32) abstention policy and [#33](https://github.com/sys-bio/AAAIM/pull/33) REG-002 were open, with the SSX regression check successful on each inspected head. A passing check is not certification of all combined release behavior.

Canonical historical research branches remain separate: benchmark/phase-1, benchmark/phase-2, benchmark/phase-3, benchmark/phase-3c, benchmark/error-audit, benchmark/phase-4, benchmark/phase-5, feature/phase3d-retrieval-enrichment, benchmark/phase3e/query_simplification, feature/phase3e-final-integration, feature/luna-model2507280001. The results branches are results/phase-d1-publication, results/reaction-annotation-manuscript and results/may-sershen-case-study, plus benchmark/cook-antotate-case-study. See the previous roadmap and benchmark/BRANCHES.md for historical consolidation and recovery details. Manuscript writing does not require merging every historical branch.

## Phase 6: reaction manuscript writing plan

### Writing sequence and evidence map

1. **Outline and claims index:** determine which reaction results belong in main text versus supplement; use exact population, configuration and artifact paths for each claim. Coordinate combined-paper organization with LunaStarr, without drafting her results.
2. **Materials and Methods:** benchmark curation and partitioning; catalog and reaction representation; BM25/dense retrieval; bi-encoder training; P1/Q2 enrichment and fusion; grounded selection contracts; scoring/statistical analysis; later Phase 3E development; May and Cook case-study methods. Use METHODS_PROVENANCE.md, configuration Tables 2/5, case-study supplementary methods and pinned phase reports. Clearly distinguish versions and experimental adapters.
3. **Results:** pretrained/fine-tuned retrieval, enrichment and held-out behavior; selection accuracy and paired transitions; compliance/abstention and runtime; development-only Phase 3E and phase 4/5 results as appropriate; final May and Cook case studies. Use RESULTS_SUMMARY.md, Tables 3–11 and supplement tables/figures, and final case-study packages.
4. **Discussion and Introduction contribution:** explain the observed gains, strong lexical baseline, mixed fusion results, biological ambiguity, operational reliability, incomplete evidence, prior exposure and limits on generalization. Do not extrapolate from case studies or claim successful abstention beyond observed outcomes.
5. **Packaging and collaborator review:** complete availability/reproduction instructions, release identity, source attribution, redistribution permissions, author contributions, references and final figure/table numbering. Separate scientific paper readiness from software release or local worktree cleanup.

### Readiness checklist

- [x] Freeze reaction benchmark and report final local evaluation.
- [x] Complete scoped retrieval, enrichment, selector, routing and human-audit studies.
- [x] Generate and verify core statistical results, tables and figures.
- [x] Complete May–Sershen and Cook–Antotate scientific results and manuscript packages.
- [x] Confirm combined manuscript; Cameron's current work covers reaction annotation only.
- [x] Reconcile active roadmap with December 21 repository audit.
- [ ] Agree primary/supplementary/excluded experiments and document deferrals.
- [ ] Prepare reaction manuscript outline and unified claim-to-evidence index.
- [ ] Draft Methods and Results, including both case studies.
- [ ] Draft reaction-specific Discussion, limitations and Introduction contribution.
- [ ] Confirm accessible frozen artifacts, intended release identity and relevant API/documentation consistency.
- [ ] Review biological examples, figure/table numbering, source citations and redistribution permissions.
- [ ] Integrate collaborator sections and obtain author review before submission.

**Completion criterion:** the scoped reaction research is already sufficient to begin writing. Reaction contribution completion requires a scientifically accurate, versioned manuscript section and supporting reproducibility/materials; combined-paper submission also requires agreement and review with the collaborator. No new experiment, paid run, repository release or historical artifact mutation is authorized by this roadmap update.
