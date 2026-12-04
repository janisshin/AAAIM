# Cook–Antotate Phase 0 report

**Phase 1 correction:** S001 is the unannotated prediction source; S004 is
the primary annotated reference and S005 is its secondary SBML reference.
The original Phase 0 identification of S005 as the annotation input was wrong.
Historical model settings below are not approval: the user's Prompt 2
amendment requires explicit species/reaction selector approval, including
free/local models. Case-study artifact commit/push is now authorized.
Historical status statements describe Phase 0; see the current manifest,
roadmap and metadata audit for the corrected execution plan.

Date: December 4, 2026, America/Los_Angeles. Scope: repository setup and protocol
recovery only. All findings are from local files and Git objects; no remote
freshness, API service availability or model inference was tested.

## 1. Repository setup

Starting checkout: `benchmark/phase3-metabolm-work` at
`05118d35e4ea26eaa5acba064a3f0172a4aac617`. It has a modified `.gitignore` and
untracked roadmap, instructions, Cook inputs, Phase 3D material, MetaboLM
experiments, scripts, tests and scratch files. `repository_setup.json` records
the complete visible status, local/remote-tracking branches, worktrees and tags.
Git reports an inaccessible `.pytest_cache/`; its contents were not inspected.
The initial broad file search also encountered inaccessible scratch PDF-library
directories; these are unrelated to the case study and were left alone.

Selected base: local `origin/main` at
`eccd71efb1987700d98da22069df7c86125db63f`, the merge of final Phase 3D retrieval.
The archive `archive/phase3d-final-implementation` resolves to
`e0afcf2eddf570f367c95d1f77a5a6a0cbf30d71`. It is an ancestor of the base,
and `git diff archive/phase3d-final-implementation origin/main -- core utils`
is empty. This supplies the required implementation without integrating or
changing the pipeline. The starting checkout is older; local `main` at
`866be20` is also unsuitable. The archive and its merged successor are
consistent provenance, rather than competing implementation options.

Created local branch `benchmark/cook-antotate-case-study` at that base and
worktree `C:/Users/janis/Documents/software_projects/janisshin/AAAIM/benchmark/integration_worktrees/cook_antotate`.
Both branch and destination were confirmed absent first. The path follows the
existing `benchmark/integration_worktrees/` convention and is ignored in the
primary checkout. Git required filesystem permission escalation to write its
branch metadata; creation then succeeded. No existing worktree was switched,
stashed, reset, removed or edited. No fetch, commit, tag creation or push occurred.
The new worktree contains only the new untracked `benchmark/cook_antotate/`
documentation/evidence directory beyond its base. Other working-copy status
is preserved; the new branch/worktree registrations are the intended Git change.

## 2. S005 reference file and local inputs (role corrected in Phase 1)

- Path: `C:/Users/janis/Documents/software_projects/janisshin/AAAIM/benchmark/case_studies/cook_antotate/pcbi.1014227.s005.sbml`.
- Filename: `pcbi.1014227.s005.sbml`; size: 674,086 bytes.
- SHA-256: `cd0452afe48678c67bf8a51777399bf9011406d061225ff36ceefcad947a76eb`.
- Untracked. No source commit is available; observation commit is `05118d35e4ea26eaa5acba064a3f0172a4aac617`.
- Companion inputs: `pcbi.1014227.s001.txt`, `pcbi.1014227.s004.txt`, and
  `cook_antotate_roadmap.md`; all checksums are in `manifest.json`.

No previous tracked Cook–Antotate analysis was found in all-ref history for
the proposed and supplied case-study paths. The local supplied directory
contains those four files, with no result artifacts. Filename searches outside
the unrelated environment/scratch directories found the supplied roadmap.
The input's publication filename is not proof of provenance or usage rights.
Inputs remain in place and were neither committed nor altered. Entity inventory,
reference extraction and biological interpretation are deferred to Phase 1.

## 3. Recovered May–Sershen workflow

Primary recovery anchor: `archive/phase3d-may-sershen` at
`10df2f388c3d7ce674171d00c63eeae0c177cda5`, with
`benchmark/case_studies/may_sershen_retrieval_ablation/` underneath it.
The starting checkout at `05118d3` already contains the initial ablation and
follow-up. `archive/phase3d-query-representation` resolves to
`b46a0a44c5ac15e231ee4a42a93b44fe0af46de2` and preserves later research,
not a new checkpoint required by this study.

Read archive files using `git show archive/phase3d-may-sershen:<path>`.
Key sources under that case-study directory:

- `inputs/MaySershenTBME2016_final.md`: actual original species and reaction
  calls, model preparation, reviewed chemistry and output tables.
- `inputs/MaySershenTBME2016.xml` and `inputs/MaySershenTBME2016_reaction_assessment.xml`:
  received model and derived reaction-assessment copy.
- `inputs/final_species.csv`, `inputs/final_grounded_reactions.csv` and
  `inputs/final_grounded_reaction_evidence.jsonl`: reviewed predictions and
  source/candidate evidence. Their content provenance is recorded in `provenance.json`.
- `historical_sources/species_evidence.py` and `historical_sources/retrieval.py`:
  snapshots of compatible arbitrary-model adapters from
  `509ec09c120570c231de93374d59085b36ee1468`.
- `README.md`, `config.json`, `artifact_manifest.json`, `provenance.json`,
  `baseline_reproduction.json`, `reference_chemistry_review.csv`,
  `run_experiment.py`, `report_results.py` and `followup/`: reproducibility
  evidence and the later development experiments.

Original inventory: 102 species, 22 reactions, no species/reaction annotations.
Species annotation used the received model and an explicit set of 23 chemical
participants, excluding 63 gene-expression variables and 16 EC-labelled enzyme
variables. The call was `core.annotate_model(annotate='species', entity_type='chemical',
database='chebi', method='direct', llm_model='gpt-5-mini-2025-08-07', top_k=3,
n_return=1, validation=True, source_fidelity=True, context=True, species_ids=...)`.
Direct lookup was part of a workflow with LLM normalization/ranking; it was not
an entirely LLM-free run. `context=True` supplied equations to normalization.
The archived table reports 21 chemical predictions and two abstentions.

Review preserved raw predictions and created separate reaction-input columns.
NAD was replaced with reviewed NAD+, phosphate was withheld, biomass/degradation
kept empty, and accepted species identities supplied to reaction annotation.
Consequently historical reaction performance is conditioned on reviewed species,
not the uncorrected end-to-end predictions. The assessment copy moved 20 EC
reactant references to modifiers while preserving the original file. This was
a model-specific preparation; it must not be applied automatically here.

The original reaction call used `RetrievalResources(catalog_path=..., encoder_dir=...,
device='cpu')`, `annotate_model(annotate='reactions', reaction_method='rrf_grounded',
llm_model='gpt-6.1-terra', reaction_reasoning_effort='low',
max_completion_tokens=2048, species_recommendations_df=...)`.
BM25 and the selected dense encoder searched the complete catalog, RRF
supplied ten candidates, and the selector returned one selection or abstention.
The archived baseline had six selections and sixteen abstentions. Review
separated nine positive-reference retrieval misses from seven appropriate
no-match abstentions. Reverse direction and water/proton differences were
chemically reviewed, with explicit limitations for simplified equations.

The later ablation `run_experiment.py` reproduced archived queries/rankings,
froze label-free outputs before reading references, then computed recall/MRR,
paired gains/losses, truncation and error tables. `report_results.py`,
`plot_results.py`, `render_figures.ps1` and follow-up report scripts generated
tables/figures. Those frozen-input, evidence, denominator and reporting
procedures are reusable. A/B/C/E experiments, Hybrid comparisons, Q1/Q2
development and fine-tuning are historical development only and must not be
rerun as Cook–Antotate optimization. No Phase 3C comparison is planned.

Archival conventions: small inputs with appropriate authorization under
`inputs/`, manifests/config/provenance and scrubbed outputs alongside README,
local ignored `_cache/` for weights/embeddings, and explicit archive tags.
The supplied original May run did not record its code commit: adapter parity
supports behavioral reproduction, not exact historical source attribution.
The supplied reviewed report is an annotation assessment; it does not prove
that a completed species-and-reaction annotated SBML was produced.

For later deliverables, the selected base provides `core/update_model.py:update_annotation`
for species/qualifiers and `core/reaction/writer.py:write_reaction_annotations`
for additive, reviewed reaction identities. The reaction writer requires
`update_annotation='add'`, `status='selected'` and a separate, nonexistent
output path. It preserves existing CVTerms. Phase 6 must validate structural
integrity and exact annotation changes; these writers were inspected, not run.

## 4. Verified final Phase 3D configuration

All paths below refer to the selected base in the new worktree.

| Component | Verified implementation/settings |
| --- | --- |
| Public entry | `core/annotation_workflow.py:annotate_model` and `annotate_single_model`; `reaction_method='rrf_grounded'` |
| Species handoff | `core/reaction/species_evidence.py`; contract `reaction-species-evidence-v1`; table `id,annotation`, identity/qualifier gates, component relationships excluded from whole-species chemistry |
| BM25 representation | `query_enrichment.py:ReactionContext.retrieval_queries`; baseline equation/participants plus B exact mapped compounds and C eligible reaction-local ECs; `phase3d-p1-v1` |
| P1 EC policy | Complete syntactic ECs from supported local reaction CV terms, explicit EC names/IDs, modifier CV terms and recognized EC-labelled enzyme variables; uncertain provenance admitted, confirmed target-derived claims excluded; no reference-ID lookup or enzyme-name enrichment |
| Chemical enrichment | One accepted ChEBI identity for labels; exact one-to-one maps added only without direct KEGG support; ambiguous/conflicting identities abstain from additions; symbolic stoichiometry omits suffix additions |
| Dense representation | `compact_query.py:compact_query`; `phase3d-q2-v1`; original equation, integrated canonical names, retained original ChEBI/direct KEGG evidence, redundant species ID removal; no B/C suffix; malformed participant association falls back to baseline |
| BM25 ranker | `retrieval.py:BM25`, biochemical regex lowercase tokenizer; k1=1.2, b=0.75; top 100 |
| Dense encoder | Frozen Phase 3B fine-tuned epoch-1 `BAAI/bge-small-en-v1.5`; initialization revision `5e62ea33e012fda8c02802b906664c915ebd1bb1`; 256 tokens, CLS pooling, L2 normalization, inner product |
| Fusion | `retrieval.py:fusion/evidence_for`; equal weights, one-based rank, sum 1/(60+rank), two top-100 inputs, ascending KEGG ID ties; ten final candidates; unscored full-catalog tail ordered by ID |
| Documents | `phase3-retrieval-document-v1`; Definition, Names, Equation, Enzyme, Class, Brite; reaction IDs redacted; frozen 12,312 KEGG records |
| Resources | `RetrievalResources(catalog_path,encoder_dir,device='cpu',batch_size=64)`; all model loads local-only; catalog and encoder digests checked |
| Precision | CPU float32 selected for reproducibility; CUDA path uses float16 autocast and can change rankings; GPU is optional |
| Selector | `core/reaction/grounded.py:annotate_grounded/provider_payload/classify_response`; original target plus ordered final evidence; retrieval enrichment does not replace the provider target |
| Provider settings | `gpt-6.1-terra`, low reasoning, 2048 output tokens, service tier default, store false, tools empty, no temperature supplied; Responses API, strict Pydantic schema, SDK retries=0 |
| Selection evidence | One supplied KEGG identity or abstention; selected rank and supporting IDs must be consistent. Provider/schema/evidence failures remain separate from biological abstention. Schema exposes confidence and reasoning summary; confidence is not established calibration |

Authoritative settings and provenance: `benchmark/phase3d/final_integration/selected_method.json`,
`resource_manifest.json`, `implementation_summary.md`, `public_api_change_summary.md`,
`cache_compatibility_report.md`, `checkpoint_equivalence.json`, and
`benchmark/phase3d/ec_eligibility/eligibility_policy.md`. The current source
was read directly to confirm dispatch, scoring, defaults and API behavior.

Resource identities (all full hashes are in `manifest.json` and `readiness.json`):

- Inference ZIP `benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip`:
  `3412a3fa546347d8209ab62ca7ef55fb490e148b5f90c25cf33616328a0d0f53`.
- Inference manifest: `cad31482d31112d9ad403c00cb832209f9bf5d2556675dfd1bc6007b11d904b5`.
- Exported `model.safetensors`: `292b479edd62b5a4c4ee82a38c2c7b8630c0c37ebb64de53a3315107d715ea74`.
- Original training checkpoint hash `8773b04f09916889b74c956e708044fe2c653fa764fe73c422ecc376ecae81c1`
  identifies the historical training artifact, not the exported safetensors file.
- Catalog `data/kegg/kegg_reaction_features.lzma`:
  `00acb4de1bbfb1ddae0298a09d218f93eb22241844179439ff34a2912fba046c`.
- Labels `data/chebi/chebi2label.lzma`:
  `e02021b71a0a4b58aedc22c1432a412e1d0f2e44deb82a791b7115d4eed9c4d0`.
- Mapping `data/kegg/chebi_to_kegg_map.lzma`:
  `5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f`.

No persistent reaction BM25/vector index is required: the public retriever
builds BM25 and document embeddings in memory, with a bounded process cache.
Its production path does not consume historical on-disk embedding caches.
The older BGE-M3 cache is incompatible. Historical responses cannot be reused
without exact request identity after P1/Q2 candidate changes.

## 5. Files created

Within the dedicated worktree, `benchmark/cook_antotate/` contains `README.md`,
`roadmap.md`, `manifest.json`, this `setup_report.md`, `repository_setup.json`,
`readiness.json` and `phase0_audit.py`. The latter collects setup evidence
without importing AAAIM or opening benchmark labels. Roadmap SHA-256 is
`1234d81be19f640ab740d660ad3ae77c7fe8fedafa68d03bd5bde109eb2d63f7`.
No original model, credentials, weights or generated annotation outputs were
added to these files. All are left uncommitted for review.

## 6. Execution readiness

Required interpreter exists: primary repository `aaaim/Scripts/python.exe`,
Python 3.12.10. The worktree has no separate environment. The audit used that
interpreter exclusively, including dependency and configuration checks.

Missing from that environment: Torch, Transformers, safetensors,
sentence-transformers, rdflib and compress-pickle. Present versions include
NumPy 2.5.2, pandas 3.0.5, python-libsbml 5.21.1, OpenAI 3.7.0, Pydantic 2.13.5,
ChromaDB 1.5.9, antimony 3.1.3 and RapidFuzz 3.14.6. They differ materially
from several repository pins (NumPy 2.2.2, pandas 2.2.3, libSBML 5.20.5,
OpenAI 1.78.1). Presence does not establish runtime compatibility.
`requirements.txt`, `benchmark/requirements-phase3b.txt`,
`benchmark/requirements-phase3c.txt`, and the encoder's `requirements-inference.txt`
provide dependency sources. Do not blindly install the training/CUDA environment
or downgrade a shared environment used by other work; agree a targeted repair.
Historical use of base-installation Torch/Transformers is not permitted under
the current repository instruction requiring the existing `aaaim` environment.

Primary checkout ZIP, catalog, labels and mapping all match frozen SHA-256s.
The new worktree has the three tracked database snapshots, also hash-verified,
but lacks the ignored ZIP. The existing installed encoder at
`benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder` in the
primary checkout is available: its manifest and every listed file pass hash
verification. Use explicit absolute resource paths in a later run; no download
or extraction is necessary. No transformer model was loaded in this phase.

Chemical direct-search dictionaries and protein/gene reference files are
tracked and present in the worktree. UniProt snapshots cover human, mouse and
rat; NCBI Gene includes additional organisms. Phase 1 must establish organism
and taxon suitability before selecting protein/complex databases. Complex
search exists in `core/annotation_workflow.py:_search_complex_species` and
routes typed components to their allowed databases. The chemical-only May
batch does not establish a protein/complex evaluation protocol. Direct search
does not require a Chroma embedding index; an elective species RAG route
would require separately verified embedding/index assets and is not selected.

GPU detected: NVIDIA GeForce RTX 3070, 8192 MiB, driver 610.88. CPU execution
is supported; installed Torch/CUDA compatibility is unverified because Torch
is absent. Archived CPU resource construction took about 292 seconds and
roughly 1.26 GB peak working set; these are historical planning measurements,
not Cook runtime estimates or permission to run encoding.

The primary `.env` contains a nonempty OPENAI_API_KEY; this was checked as a
boolean without retaining or displaying its value. Current process environment
has no OPENAI_API_KEY or OPENAI_BASE_URL, and the worktree has no `.env`.
No credentials were copied. Future runs must deliberately supply approved
configuration; dotenv search behavior is not a reproducibility guarantee.
Credential validity, account limits and availability of the exact historical
model were not tested. No paid request or provider model lookup was made.

## 7. Deviations and practical constraints

The artifact directory follows the requested `benchmark/cook_antotate/`,
whereas May uses `benchmark/case_studies/`. Worktree placement follows existing
local convention. External local input is referenced by path and checksum,
rather than copied or committed, because provenance/redistribution approval
is not established. The roadmap was preserved verbatim. No pipeline integration
or modification was necessary. Environment repair remains outstanding.

Public grounded dry-run still performs retrieval/model inference. It was
therefore not run in Phase 0. The public annotation entry also recomputes
retrieval for selection; it does not expose a supported standalone
frozen-candidate replay argument. Before Phase 4, establish an evaluation
runner around existing provider/validator functions or approve another
concrete mechanism to guarantee selection receives the Phase 3 freeze.
Any required pipeline changes must be proposed and approved first.

## 8. Outstanding decisions

Phase 1 can inventory the unchanged model with available libSBML without
annotation or inference once this Phase 0 report is reviewed. No base-commit
decision or pipeline integration approval is needed. Later execution requires:

1. A targeted dependency repair in the required shared `aaaim` environment,
   with compatibility verification and attention to concurrent experiments.
2. Phase 1 decisions on taxon/entity eligibility, reference availability and
   masking, independent training/development overlap, and whether reaction
   results condition on raw predicted or explicitly reviewed species inputs.
3. An explicit model/API execution configuration and authorization for paid
   species normalization/ranking and reaction selection at their own gates.
4. Resolution of frozen-candidate selection orchestration before Phase 4;
   approval before any necessary pipeline change. No such change was made.
5. Approval before committing restricted inputs/large artifacts or publication.

## 9. Recommended Phase 1

Inventory species, reactions, compartments, names, notes, SBML packages,
existing CVTerms and entity types using the preserved input. Audit organism
metadata and relevant protein/complex resources. Build eligibility and
reference tables with explicit positive, legitimate no-match, ambiguous and
unknown strata; missing annotation is not a negative reference. Define
label-free inputs and isolated reference storage before query construction.
Record original-vs-predicted species provenance and any reviewed-input arm.
Specify Recall@1/3/5/10 with any accepted reference matching, coverage,
precision/recall, abstention and failure denominators, and conditional selection
versus retrieval errors. Do not run annotation or optimize the pipeline during
inventory. Stop for review at the Phase 1 gate.
