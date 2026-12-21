# REG-002 local case-study methods

The run used production `292bda7bc082fb38508e4588c9fe6fdf15cc518e` and
source assets from prior publication `ddcdf510e2a15601f1cf681d1bd0a601bc556e15`.
The original SBML, reaction assessment and original reviewed species
recommendations are included. The reaction run selected
`reaction_input_annotation` wherever `reaction_input=yes`; there was no
new species prediction stage.

With `include_exchange_reactions=False`, REG-002 excluded v20, 47 ATP →
Biomass, before query construction. The inventory has 22 reactions, one
deterministic exclusion, 15 eligible reference-positive reactions and six
eligible reviewed no-match reactions. The 21 retained production TARGETs and
ordered Top-10 evidence lists exactly matched the previous publication. T1
retained the Phase 3B epoch-1 encoder, catalog, component Top-100 and RRF
`k=60`. The execution used saved rankings. The committed preflight had
verified all 15 reference-positive fused rank-one matches.

Each model received one greedy request per eligible reaction. The exact
artificial-sink sentence pair was appended to each existing model-specific
system message. The user messages and evidence are byte-identical to their
respective previous prompts. Complete message hashes bind the revised
requests to fresh SQLite journals.

- Qwen used `Qwen/Qwen3-4B-Instruct-2507` at
  `cdbee75f17c01a7cc42f958dc650907174af0554`, the historical NF4
  configuration, positional LLGuidance grammar, original strict JSON
  schema and semantic validator, and 2,048 output-token cap.
- MetaboLLM used the same pinned Qwen base and unmerged adapter
  `13deefb4762ac259b35bd61a5701c7abd50b02b0`, the historical NF4
  configuration, MCQA, and 16 output-token cap. A–J select a candidate
  and K abstains, with the historical optional trailing period.

The case-study bridge reused the pinned local backends and durable journals,
blocked networking, and verified configured prompt/token identities. Each
model ran in a separate sequential GPU process. Raw journals were sealed
before the evaluation process joined references. Opening the label file
played no part in generation. The historical matched-set analysis removed
v20 from the old records before recomputing denominators.

Recall is measured over 15 positives. A valid reference-matching selection
on a positive or a valid abstention on a reviewed no-match is correct.
Precision divides correct selections by all valid selections; coverage
divides valid selections by 21. Compliance divides selections and valid
abstentions by 21. Contract violations and operational failures earn no
abstention credit. The SBMLs add model predictions from valid selections
only. They preserve the source and assessment SBMLs and add nothing to v20.
