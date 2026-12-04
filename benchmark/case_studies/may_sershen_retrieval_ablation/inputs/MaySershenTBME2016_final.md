# MaySershenTBME2016 — final annotation

One species table and one reaction table. Species annotation is a direct ChEBI lookup. Reaction annotation is the grounded full-catalog method: BM25 plus a trained bi-encoder, fused by reciprocal rank, then one selection or abstention from the Top-10. The reference follows the chemistry of each model equation. A KEGG record written in the opposite direction is the same reaction. An obsolete EC is replaced by the current enzyme for that chemistry.

The model is May and Sershen, IEEE TBME 2016, DOI [10.1109/TBME.2016.2605701](https://doi.org/10.1109/TBME.2016.2605701). Table I is the reaction reference.

## The two SBML files

[MaySershenTBME2016.xml](../../../../useCase/MaySershenTBME2016.xml) is the received model. It has 102 species and 22 reactions, and no species or reaction annotations. Sixteen species ids are EC numbers. Those species are reactants in 20 reactions, and the same ids appear in the kinetic laws. None of them is an SBML modifier. The copy [MaySershenTBME2016_source.xml](../results/MaySershenTBME2016/MaySershenTBME2016_source.xml) is byte-identical to that file. Species annotation used the received file.

[MaySershenTBME2016_reaction_assessment.xml](../results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml) is the file passed to reaction annotation. The only structural change is that those 20 EC reactant references were moved to SBML modifiers. The EC label stays attached to the reaction, and it is no longer a chemical substrate. Compound stoichiometry, the species list, and the kinetic laws are unchanged. The received file was not edited.

## Findings

Of 21 chemical predictions, 19 are accepted, NAD is rejected, and phosphate is unresolved. Biomass and Degrade are accepted abstentions. The grounded reaction pass selects 6 KEGG IDs, and all 6 match the reference. It abstains on the other 16. Seven of those abstentions are appropriate. Nine are misses: the reference reaction was not in the Top-10 evidence.

## Step 1 — species

**Input.** Received file `useCase/MaySershenTBME2016.xml`. No names, notes, or ChEBI terms. The batch is the 23 compound participants. The 63 `Gn*` gene-expression variables and the 16 EC-labelled enzyme modifiers are not in the batch.

**Call.**

```python
from core import annotate_model

annotate_model(
    model_file="/Users/luna/Desktop/CRBM/AMAS_proj/useCase/MaySershenTBME2016.xml",
    annotate="species",
    llm_model="gpt-5-mini-2025-08-07",
    entity_type="chemical",
    database="chebi",
    method="direct",
    top_k=3,
    n_return=1,
    validation=True,
    source_fidelity=True,
    context=True,
    species_ids=[
        "ACCOA", "FAD", "GLY", "COA", "FADH2", "MAL", "ICIT", "OA", "CIT",
        "SUCC", "FUM", "GLX", "NADH", "NAD", "SUCCSAL", "AKG", "PI_", "H",
        "ADP", "ATP", "Biomass", "O2", "Degrade",
    ],
    save_to="tests/useCase/results/MaySershenTBME2016/run01",
)
```

`method="direct"` is exact ChEBI name lookup. `top_k=3` keeps three identities. `n_return=1` asks the ranker for one. `context=True` puts the SBML equations in the name-normalization prompt only.

**Output.** 21 ChEBI predictions and 2 abstentions, in [final_species.csv](../results/MaySershenTBME2016/final_species.csv). Review columns and the reaction-input columns are on that table.

| ID | Prediction | Review | Status | Passed to reactions |
| --- | --- | --- | --- | --- |
| ACCOA | CHEBI:15351 acetyl-CoA | CHEBI:15351 | correct | yes, unchanged |
| ADP | CHEBI:16761 ADP | CHEBI:16761 | correct | yes, unchanged |
| AKG | CHEBI:16810 2-oxoglutarate(2−) | CHEBI:16810 | correct | yes, unchanged |
| ATP | CHEBI:15422 ATP | CHEBI:15422 | correct | yes, unchanged |
| CIT | CHEBI:16947 citrate(3−) | CHEBI:16947 | correct | yes, unchanged |
| COA | CHEBI:15346 coenzyme A | CHEBI:15346 | correct | yes, unchanged |
| FAD | CHEBI:16238 FAD | CHEBI:16238 | correct | yes, unchanged |
| FADH2 | CHEBI:17877 FADH2 | CHEBI:17877 | correct | yes, unchanged |
| FUM | CHEBI:29806 fumarate(2−) | CHEBI:29806 | correct | yes, unchanged |
| GLX | CHEBI:36655 glyoxylate | CHEBI:36655 | correct | yes, unchanged |
| GLY | CHEBI:15428 glycine | CHEBI:15428 | correct | yes, unchanged |
| H | CHEBI:24636 proton | CHEBI:24636 | correct | yes, unchanged |
| ICIT | CHEBI:30887 isocitric acid | CHEBI:30887 | correct | yes, included after review |
| MAL | CHEBI:30797 (S)-malic acid | CHEBI:30797 | correct | yes, included after review |
| NAD | CHEBI:13389 NAD | CHEBI:15846 NAD+ | incorrect | yes, ID replaced |
| NADH | CHEBI:16908 NADH | CHEBI:16908 | correct | yes, unchanged |
| O2 | CHEBI:15379 dioxygen | CHEBI:15379 | correct | yes, unchanged |
| OA | CHEBI:16452 oxaloacetate(2−) | CHEBI:16452 | correct | yes, unchanged |
| SUCC | CHEBI:30031 succinate(2−) | CHEBI:30031 | correct | yes, unchanged |
| SUCCSAL | CHEBI:16265 succinic semialdehyde | CHEBI:16265 | correct | yes, unchanged |
| PI_ | CHEBI:24838 inorganic phosphate | CHEBI:18367 | unsure | no |
| Biomass | none | none | correct | no |
| Degrade | none | none | correct | no |

## What the reaction step received

The reaction input is [final_species.csv](../results/MaySershenTBME2016/final_species.csv), with two changes from the predicted `annotation` column. Rows with `reaction_input=yes` are passed using `reaction_input_annotation`.

1. **NAD is passed as CHEBI:15846, not the predicted CHEBI:13389.** The prediction cell is still CHEBI:13389. CHEBI:13389 is NAD of unspecified oxidation state. The model pairs NAD with NADH, and CHEBI:15846 is NAD+ linked to KEGG C00003.
2. **Phosphate, biomass, and Degrade are passed with an empty annotation.** Their rows stay in the table so the species ids remain in the equation. Phosphate's predicted CHEBI:24838 is not sent. Biomass and Degrade have no chemical identity.

Isocitrate (CHEBI:30887) and malate (CHEBI:30797) are included unchanged. Every other `yes` row is passed unchanged. The SBML species have no names, so the query equation uses the species ids (`ICIT`, `GLX`, `SUCCSAL`) and attaches the ChEBI accession in the participant block.

## Step 2 — reactions

**Input.** Assessment file `tests/useCase/results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml` and the species table described above. EC-labelled participants are modifiers, not compound reactants. The query keeps species ids in the equation because those species have no SBML names.

**Call.**

```python
import pandas as pd
from core import annotate_model, RetrievalResources

species = pd.read_csv("tests/useCase/results/MaySershenTBME2016/final_species.csv")
species.loc[species["reaction_input"] == "yes", "annotation"] = species.loc[
    species["reaction_input"] == "yes", "reaction_input_annotation"
]
species.loc[species["reaction_input"] != "yes", "annotation"] = ""

resources = RetrievalResources(
    catalog_path="data/kegg/kegg_reaction_features.lzma",
    encoder_dir="_rrf_grounded_work/encoder",
    device="cpu",
)
annotate_model(
    model_file="tests/useCase/results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml",
    annotate="reactions",
    reaction_method="rrf_grounded",
    reaction_resources=resources,
    llm_model="gpt-6.1-terra",
    reaction_reasoning_effort="low",
    max_completion_tokens=2048,
    species_recommendations_df=species,
    save_to="tests/useCase/results/MaySershenTBME2016/final_grounded",
)
```

**Output.** 6 selections and 16 abstentions, in [final_grounded_reactions.csv](../results/MaySershenTBME2016/final_grounded_reactions.csv). Every selection matches the reference. Nine abstentions are misses because the reference was outside the Top-10. Seven abstentions are appropriate.

| ID | Original EC | Correct EC | Prediction | Reference | Status |
| --- | --- | --- | --- | --- | --- |
| v1 | 2.3.3.1 | 2.3.3.1 | R00351 | R00351 | correct |
| v2 | 4.2.1.3 | 4.2.1.3 | R01324 | R01324 | correct |
| v3 | 1.1.1.42 | 1.1.1.42 |  | R00267 | incorrect |
| v4 | 1.1.1.42 | 1.1.1.42 |  | R00267 | incorrect |
| v5 | 4.1.1.71 | 4.1.1.71 |  | R00272 | incorrect |
| v6 | 1.2.1.16 | 1.2.1.16 |  | R00713 | incorrect |
| v7 | 1.3.99.1 | none |  | R00408 | incorrect |
| v8 | 4.2.1.2 | 4.2.1.2 | R01082 | R01082 | correct |
| v9 | 1.1.1.37 | 1.1.1.37 | R00342 | R00342 | correct |
| v10 | 4.1.3.1 | 4.1.3.1 |  | R00479 | incorrect |
| v11 | 4.1.3.1 | 4.1.3.1 |  | R00479 | incorrect |
| v12 | 2.3.3.9 | 2.3.3.9 |  | R00472 | incorrect |
| v13 | 1.4.1.10 | 1.4.1.10 |  | R00365 | incorrect |
| v14 | 1.6.5.3 | 7.1.1.2 |  | none | correct |
| v15 | 1.6.5.3 | none |  | none | correct |
| v16 | 1.6.5.3 | 1.6.3.4 | R10517 | R10517 | correct |
| v17 | 1.6.5.3 | none |  | none | correct |
| v18 | 1.3.99.1 | 1.3.5.1 |  | none | correct |
| v19 | 3.6.3.14 | 7.1.2.2 | R00086 | R00086 | correct |
| v20 | 3.6.3.14 | none |  | none | correct |
| v21 | none | none |  | none | correct |
| v22 | none | none |  | none | correct |

The six selections accept reverse orientation and extra water or protons: citrate synthase R00351, aconitase R01324, fumarase R01082, malate dehydrogenase R00342, NADH oxidase R10517, and ATP synthase R00086. EC 1.6.5.3 has moved to 7.1.1.2, a ubiquinone reductase. The oxygen-consuming equation without a proton product is NADH oxidase, EC 1.6.3.4. EC 3.6.3.14 has moved to 7.1.2.2. R00086 omits the four protons and is written as hydrolysis. EC 1.3.99.1 is deleted. The FAD equation is still R00408, and the current quinone enzyme is EC 1.3.5.1, R02164.

The nine misses never reached the selector. R00267, R00272, R00713, R00408, R00479, R00472, and R00365 are absent from the Top-10. The query equation uses model ids such as `ICIT`, `AKG`, `SUCCSAL`, and `GLY`, while the catalog is written with chemical names. The ChEBI accessions are attached beside those ids, and those accessions do not appear in the KEGG catalog text.

## Issues for the reaction workflow

1. Retrieval does not surface the reference for abbreviated species ids. Isocitrate dehydrogenase, 2-oxoglutarate decarboxylase, succinate-semialdehyde dehydrogenase, the FAD succinate reaction, isocitrate lyase, malate synthase, and glycine dehydrogenase are all outside the Top-10. The selector then abstains, which is the right response to the evidence it was given.
2. When the reference is inside the Top-10, selection handles the reverse equation and extra water, protons, or a doubled stoichiometry. That part is working on this model.
3. Abstention is also right for the lumped oxygen steps, the NAD-only half-reactions, and the biomass, proton, and ATP sinks.
4. A cofactor omitted from the model equation is still a problem for the reactions that do get retrieved. v3 and v4 never offered the NADP reaction R00267, so this run did not have to choose between NAD and NADP. If both appear, the selector needs the reaction's own cofactor rather than NAD simply because NAD is elsewhere in the model.

## Reaction evidence file

[final_grounded_reaction_evidence.jsonl](../results/MaySershenTBME2016/final_grounded_reaction_evidence.jsonl) is the audit log for the grounded reaction run. It has one JSON object per reaction. Each line stores the query that was retrieved, the Top-10 KEGG candidates with definitions, equations, and ranks, the model's selection or abstention, and the hashes of the assessment SBML and the species table. [final_grounded_reactions.csv](../results/MaySershenTBME2016/final_grounded_reactions.csv) is the one-row summary of that log. The JSONL is the evidence behind each summary row.

## Files

- [Reviewed species table](../results/MaySershenTBME2016/final_species.csv)
- [Reviewed reaction table](../results/MaySershenTBME2016/final_grounded_reactions.csv)
- [Reaction evidence](../results/MaySershenTBME2016/final_grounded_reaction_evidence.jsonl)
- [Assessment SBML](../results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml)
- [Paper](../context/publications/MaySershenTBME2016/MaySershenTBME2016.pdf)
