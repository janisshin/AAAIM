# Cook–Antotate Phase 1 report

Completed December 4, 2026. Includes the user's full Amendment to Prompt 2.
The inventory already in progress was retained and extended; no retrieval,
annotation, selection, downloads, package installation, inference or paid calls
were performed. No annotation algorithm, prompt, checkpoint or frozen benchmark
was modified. No species or reaction selection model is approved.

## Repository and corrected file roles

Branch `benchmark/cook-antotate-case-study`; worktree
`benchmark/integration_worktrees/cook_antotate`; base
`eccd71efb1987700d98da22069df7c86125db63f`. Publication target is only
`origin`, https://github.com/janisshin/AAAIM/tree/benchmark/cook-antotate-case-study.
The remote branch was absent at the read-only pre-publication check. The
published commit SHA is reported in the final delivery and local ignored
`publication_receipt.json`; Git branch HEAD is the authoritative identity.
Other branches and working-copy changes are preserved. Original models and
the derived model remain untracked/ignored, with no redistribution assumed.

All three originals are in the primary checkout's
`benchmark/case_studies/cook_antotate/`:

| File | Bytes | Role | SHA-256 |
| --- | ---: | --- | --- |
| pcbi.1014227.s001.txt | 70979 | Sole prediction source | b32e7e8cfe755aea356dad5df5b8c812c0c04856ddcfb8ef906c6d5c7f5d01e5 |
| pcbi.1014227.s004.txt | 77883 | Primary reference only | f18bcbdab6ca5bed00361e7f82c7335732696ebc37da9674f266d7813cb7df8f |
| pcbi.1014227.s005.sbml | 674086 | Secondary reference only | cd0452afe48678c67bf8a51777399bf9011406d061225ff36ceefcad947a76eb |

The prior S005 checksum matches exactly. Phase 0's S005 prediction-input role
was incorrect; README, manifest and roadmap now correct it. The original
roadmap equals the Phase 0 copy byte for byte. No v2 file was found; the full
amendment supplies the revised roadmap authority. `roadmap_phase0.md` retains
the original, and the active roadmap explicitly implements 2A/2B/2C and
3A/3B/3C with independent selection approval stops.

## Model relationships and preparation

Each version has 101 species, 94 reactions, one default compartment, 893
parameters, 287 rules, 100 initial assignments and no events. All audited
structural sections match: compartments, species state, reaction participants,
stoichiometry, modifiers, reversibility, kinetics, rules, assignments,
parameters, functions and units. Species and reaction mappings are one-to-one
with matching context, not just matching strings. S004/S005 also agree on
all reference resources and names. Compared with S001, 54 species have added
nonempty names and 63 species have identity links. Structural equivalence
does not prove biological validity of those links.

AAAIM's entry points read SBML, so Antimony 3.1.3 from `aaaim` compiled S001
into separate ignored `prediction_inputs/S001_unannotated.sbml`. It is
646,808 bytes, SHA-256
`9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.
It was saved before either reference was loaded. Zero reference CV terms,
annotation XML or reference names entered it. Source declaration/participation
IDs and round-trip structure are verified. All 94 SBML reversible flags are
true, consistent across files; this audit does not reinterpret the source's
`->` arrows or simulate the system. Details: `model_version_comparison.md`.

S001 model ID is `__main`, with no name, description, taxon, species names,
reaction names or CV annotations. Species IDs range from informative chemical
names to abbreviations and undelimited eEC/hEC pool IDs. Organism is unknown;
the e/h prefixes are not sufficient taxonomic evidence. One compartment means
no demonstrated cross-compartment instances to merge; 101 distinct SIds do
not establish 101 unique molecular identities.

## Eligibility and references

Species classification from S001 only:

- 60 ordinary/class-level chemical-like species proposed eligible, including
  the generic Ubiquinone/QH2 classes that need class-level interpretation.
- 3 protein-bound chemical states deferred for granularity/type review:
  Dihydrolipoylprotein, LipoylP and GcvHSaminomethylN6dihydrolipoylLlysine.
- 38 catalytic enzyme pools are ambiguous single proteins versus complexes,
  without taxon/accession/subunit evidence. No confirmed single-protein or
  complex population can yet be assigned; these are not double-counted.
- Thus 60 eligible and 41 ambiguous/deferred species; no confidently
  non-annotatable species established. The existing protein/complex pipeline
  exists, but default human/mouse search is inappropriate without taxon evidence.

Reactions: 57 transformations have chemical substrates/products and explicit
catalytic pools; proposed eligible regardless of missing reference. Another
37 are one-pool degradation sinks with kdeg rates and no specified chemical
products; exclude these from exact KEGG reaction-identity scoring, but retain
them in model-wide coverage and biological no-match review. They are not
automatically known negative labels. There are no cross-compartment transports
or explicit environmental exchange boundaries; no separate bookkeeping/lumped
classification is established from metadata. Some transformations may lump
steps or omit cofactors, so all need reference/chemistry review before scoring.
The unchanged model retains catalytic pools on both sides. Their undelimited
eEC/hEC IDs are not recognized by production P1's structured EC extraction;
no inference or syntax repair was applied.

S004 provides exactly 63 identity links: 51 KEGG compounds, 11 KEGG drugs,
one KEGG glycan. S005 agrees on all. There are no reaction, ChEBI, UniProt
or gene identity references. URI originals, namespaces, qualifiers, source
line numbers, display names and mapping candidates are preserved in
`reference_annotations.csv`. These are published assertions, not validated
answers. Drug/glycan codes, generic classes, modified-protein states and
stereochemistry/protonation require review; no namespace equivalence was assumed.

The verified local ChEBI-to-KEGG map yields evaluation-only ChEBI candidates
for 50 reference states: 35 single and 15 multiple; 13 have none. Of 60 eligible
chemicals, 48 have compound references and 47 have local mapping candidates.
No candidate mapping has been accepted as biological equivalence. Strict
species ChEBI and reaction KEGG-reference denominators are both currently zero.
A reviewed common-namespace species subset could cover up to 47 eligible
chemicals. Reaction accuracy, retrieval recall and conditional selection
failure cannot be reported without independently prepared reaction references.
Coverage and operational rates will still be reportable after execution.
Full metric definitions: `evaluation_protocol.md`; entity-specific rows:
`evaluation_eligibility.csv`. No performance was calculated.

## Leakage and handoff

S001 alone supplies prediction information. References are stored as evaluation
artifacts and may not supply species corrections, synonyms or prompts. All
original checksums are unchanged. Registry name/filename/hash searches found
no Cook/Antotate/1014227 hit among 75 models; assignment/cluster metadata has
no matching alias. Differently named/serialized relatives and training-cluster
membership remain unresolved. No independent held-out claim is supported.
No held-out entity inputs, answer tables or rankings were opened for this audit.

Independent lower-level species direct retrieval is available, and candidate
objects/tables can be frozen for later ranking. The high-level species entry
point has no retrieval-only mode: LLM normalization precedes retrieval, and
ranking/qualifier calls can follow. Its ranker bypasses models for small/exact
candidate sets and falls back to retrieval order on missing/invalid responses.
Those behaviors conflict with silently treating all returned rows as approved
model selections. An explicitly approved staged runner/guard is needed before
execution; none was implemented. Raw-S001-name direct search is an available
alternative condition requiring a protocol decision because it omits historical
LLM normalization. No normalization or selection model is approved.

Actual automated selected identities can be passed through
`species_recommendations_df` into existing final P1/Q2 reaction retrieval.
No manual review is technically needed. Missing/abstained identities remain
empty; S001 supplies no native target IDs to fall back to. Candidate lists
must never be passed as selected identities. Unlike May–Sershen, the primary
condition has no reviewed/ground-truth species substitution. Reaction frozen
candidate replay also needs explicit orchestration rather than the combined
API that recomputes retrieval and selects immediately. See
`species_reaction_handoff.md` for exact functions and the proposed integration
boundary requiring approval.

## Selection model and runtime assessment

Species chemical/protein/component ranker defaults to API `gpt-4o-mini`;
May used `gpt-5-mini-2025-08-07`. Reaction grounded code defaults to API
`gpt-6.1-terra`. All are historical defaults, not approved settings. Compatible
GPT API IDs are configurable without algorithm changes; availability and
schema/model-response compatibility are untested.

Local reaction experiments use base `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554` and adapter
`MetaboLLM/MetaboLLM-Qwen3-4B` at
`13deefb4762ac259b35bd61a5701c7abd50b02b0`. Both cached snapshots and a
continued epoch-1 adapter exist outside the case base. No standalone Qwen
or MetaboLLM species selector is established. Direct Qwen/MetaboLLM model
strings are unsupported by species dispatch; local integration would need
approval, not a silent string substitution.

Historical 163-reaction results: GPT-5.6-terra 102 exact; MetaboLLM 115 under
optional-confidence/rank-repair policy but only 18 under the strict GPT schema;
continued task-SFT adapter 113, with zero abstentions. These are exploratory
historical reaction results, not Cook predictions or evidence of species
suitability. Full settings/results/caveats: `selection_model_inventory.md`.

The 8 GB RTX 3070 supports the historical 4-bit local configuration, but the
required `aaaim` environment lacks Torch, Transformers, safetensors, PEFT,
accelerate, bitsandbytes and sentencepiece, among other Phase 0 missing packages.
Several installed core versions differ from repository pins. Historical local
selector and encoder Transformers pins also differ (5.17.0 vs 5.16.1).
No alternative environment was used or package installed. Credentials were
not exposed; Phase 0 credential presence is not a live availability check.

## Files, verification and decisions

Required artifacts are present: model inventory/comparison, species/reaction
inventories, ID mappings, references, eligibility, leakage audit, handoff and
this report. Added structural/overlap/selector asset JSON evidence, selection
inventory, evaluation protocol, conversion/audit script, manifest updater and
verification script. README, manifest, active roadmap and Phase 0 correction
were updated; original roadmap retained. Derived SBML is local and ignored.

Verification checks source checksums, mapping/count invariants, reference
line provenance, S004/S005 concordance, annotation-free derived S001, roadmap
preservation and absence of pipeline changes. The audit script was rerun
successfully with the required interpreter; verification outcomes are in
`verification.json`. Only case-study files are staged for commit/push.

Before Phase 2A: approve a concrete retrieval-only orchestration/normalization
approach; decide how to handle the 41 ambiguous species; resolve shared-runtime
dependencies without disrupting ongoing work; and review reference mappings
before reporting accuracy. Reaction-reference acquisition/adjudication is
needed before reaction recall/selection accuracy claims. No default selector
may be activated. Stop at Phase 2B and Phase 3B for separate explicit approvals
of exact selector models/configurations, including local/free choices.

Recommended next step is review of this inventory and the narrow orchestration
proposal in the handoff document, followed by separately authorized Phase 2A.
Do not begin retrieval or selection as part of accepting this Phase 1 report.
