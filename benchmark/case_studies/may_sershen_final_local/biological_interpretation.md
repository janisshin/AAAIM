# Biological interpretation

These judgments use the unchanged review rubric. Exact agreement counts the reaction-level reference.
Selections on reviewed no-match rows are errors under that rubric even when they share participants.
A conforming response does not by itself substantiate chemistry.

| Reaction | Reviewed reference | Qwen | MetaboLLM | Interpretation |
| --- | --- | --- | --- | --- |
| v1 | R00351 | `R00351` (correct selection) | `R00351` (correct selection) | Reverse KEGG orientation accepted; simplified reaction omits water. |
| v2 | R01324 | `R01324` (correct selection) | `R01324` (correct selection) | Citrate/isocitrate identity is compatible; model lacks explicit charge/formula. |
| v3 | R00267 | `R00267` (correct selection) | `R00267` (correct selection) | NADP-dependent reference is supported by original EC 1.1.1.42; substrate/product equation alone cannot establish cofactor specificity. Paper explicitly omits NADP/NADPH. |
| v4 | R00267 | `R00267` (correct selection) | `R00267` (correct selection) | Duplicate chemistry of v3 with distinct enzyme variable; not an independent reaction identity. |
| v5 | R00272 | `R00272` (correct selection) | `R00272` (correct selection) | Decarboxylation is compressed to AKG-to-SUCCSAL in SBML. |
| v6 | R00713 | `R00713` (correct selection) | `R00713` (correct selection) | The model omits NAD(H) and NADP(H). The attached EC 1.2.1.16 is shared by R00713 and R00714. Exact manuscript agreement cannot establish cofactor discrimination from the supplied SBML. |
| v7 | R00408 | `R00408` (correct selection) | `R00408` (correct selection) | FAD equation matches reference chemistry; original EC 1.3.99.1 is obsolete. No updated EC is supplied to queries. |
| v8 | R01082 | `R01082` (correct selection) | `R01082` (correct selection) | Reverse KEGG orientation accepted; malate stereochemistry comes from reviewed species identity. |
| v9 | R00342 | `R00342` (correct selection) | `R00342` (correct selection) | NAD+ is the manually reviewed input identity; model omits proton. |
| v10 | R00479 | `R00479` (correct selection) | `R00479` (correct selection) | Exact metabolite transformation; GLX and SUCC have no exact mapping in the supplied ChEBI-to-KEGG resource. |
| v11 | R00479 | `R00479` (correct selection) | `R00479` (correct selection) | Duplicate chemistry of v10 with distinct enzyme variable; not an independent reaction identity. |
| v12 | R00472 | `R00472` (correct selection) | `R00472` (correct selection) | Reverse KEGG orientation accepted; GLX lacks an exact compound mapping. |
| v13 | R00365 | `R00365` (correct selection) | `R00365` (correct selection) | Reference is reverse-oriented glycine dehydrogenase chemistry. Model omits nitrogen substrate; nearby glycolate chemistry is a confounder. GLY is reviewed glycine, not glycolate. |
| v14 | Reviewed no-match | `R10517` (incorrect no-match selection) | `R10517` (incorrect no-match selection) | Lumped NADH respiration with a proton product. The proton-producing model equation and the water-producing NADH oxidase record describe different balances. |
| v15 | Reviewed no-match | `R00700` (incorrect no-match selection) | `R07171` (incorrect no-match selection) | The NAD+ reduction half-reaction omits a chemically matching donor. H is a proton, unlike molecular hydrogen. |
| v16 | R10517 | `R07171` (incorrect positive selection) | `R10517` (correct selection) | The accepted NADH oxidase record R10517 forms water and fits the simplified equation after scaling. R07171 forms peroxide, which the model does not encode. The original EC label still leaves the enzyme mechanism unresolved. |
| v17 | Reviewed no-match | `R00112` (incorrect no-match selection) | `R00112` (incorrect no-match selection) | An isolated NAD-to-NADH half-reaction has no explicit electron donor or balancing species. |
| v18 | Reviewed no-match | `R11106` (incorrect no-match selection) | appropriate abstention | A lumped proton-producing FADH2/O2 step. Oxygen and the flavin pair alone do not justify a specific oxidase or a candidate that adds an unrelated substrate. |
| v19 | R00086 | `R00086` (correct selection) | `R00086` (correct selection) | KEGG equation is ATP hydrolysis in reverse and omits model's four protons; it does not encode compartment-specific proton coupling. |
| v20 | Reviewed no-match | `R00086` (incorrect no-match selection) | `R00086` (incorrect no-match selection) | Biomass is a model process. Consumption of 47 ATP does not identify hydrolysis products. |
| v21 | Reviewed no-match | `R07182` (incorrect no-match selection) | appropriate abstention | Degrade is a placeholder. A proton-to-sink reaction does not establish a conjugate redox partner. |
| v22 | Reviewed no-match | `R00086` (incorrect no-match selection) | `R00086` (incorrect no-match selection) | ATP-to-Degrade is a drain. There is no explicit water, ADP or phosphate in this equation. |

## Candidate-level review of incorrect selections

- **v14 · Qwen · R10517.** 2 NADH + 2 H+ + Oxygen <=> 2 NAD+ + 2 H2O Offered at rank 2. Lumped NADH respiration with a proton product. The proton-producing model equation and the water-producing NADH oxidase record describe different balances.
- **v14 · MetaboLLM · R10517.** 2 NADH + 2 H+ + Oxygen <=> 2 NAD+ + 2 H2O Offered at rank 2. Lumped NADH respiration with a proton product. The proton-producing model equation and the water-producing NADH oxidase record describe different balances.
- **v15 · Qwen · R00700.** Hydrogen + NAD+ <=> NADH + H+ Offered at rank 2. The NAD+ reduction half-reaction omits a chemically matching donor. H is a proton, unlike molecular hydrogen.
- **v15 · MetaboLLM · R07171.** NADH + H+ + Oxygen <=> NAD+ + Hydrogen peroxide Offered at rank 1. The NAD+ reduction half-reaction omits a chemically matching donor. H is a proton, unlike molecular hydrogen.
- **v16 · Qwen · R07171.** NADH + H+ + Oxygen <=> NAD+ + Hydrogen peroxide Offered at rank 2. The accepted NADH oxidase record R10517 forms water and fits the simplified equation after scaling. R07171 forms peroxide, which the model does not encode. The original EC label still leaves the enzyme mechanism unresolved.
- **v17 · Qwen · R00112.** NADPH + NAD+ <=> NADP+ + NADH Offered at rank 1. An isolated NAD-to-NADH half-reaction has no explicit electron donor or balancing species.
- **v17 · MetaboLLM · R00112.** NADPH + NAD+ <=> NADP+ + NADH Offered at rank 1. An isolated NAD-to-NADH half-reaction has no explicit electron donor or balancing species.
- **v18 · Qwen · R11106.** Monodechloroaminopyrrolnitrin + FADH2 + Cl- + Oxygen + H+ <=> Aminopyrrolnitrin + FAD + 2 H2O Offered at rank 7. A lumped proton-producing FADH2/O2 step. Oxygen and the flavin pair alone do not justify a specific oxidase or a candidate that adds an unrelated substrate.
- **v20 · Qwen · R00086.** ATP + H2O <=> ADP + Orthophosphate Offered at rank 1. Biomass is a model process. Consumption of 47 ATP does not identify hydrolysis products.
- **v20 · MetaboLLM · R00086.** ATP + H2O <=> ADP + Orthophosphate Offered at rank 1. Biomass is a model process. Consumption of 47 ATP does not identify hydrolysis products.
- **v21 · Qwen · R07182.** Hydrogen + Acceptor <=> Reduced acceptor Offered at rank 2. Degrade is a placeholder. A proton-to-sink reaction does not establish a conjugate redox partner.
- **v22 · Qwen · R00086.** ATP + H2O <=> ADP + Orthophosphate Offered at rank 1. ATP-to-Degrade is a drain. There is no explicit water, ADP or phosphate in this equation.
- **v22 · MetaboLLM · R00086.** ATP + H2O <=> ADP + Orthophosphate Offered at rank 1. ATP-to-Degrade is a drain. There is no explicit water, ADP or phosphate in this equation.

MetaboLLM used K on v18 and v21, the reduced-flavin oxygen step and the proton drain. It still selected candidates on five reviewed no-match reactions. Both ATP drains were assigned R00086 by both models despite missing hydrolysis products. Since all 22 outputs per model passed their format contracts, these are biological selection and abstention errors under the review rubric.

## Reading the focal cases

- **v3 and v4.** The same abbreviated isocitrate-to-2-oxoglutarate chemistry appears twice. The original modifier identifiers carry EC 1.1.1.42, which supports the NADP-dependent alternative. The cofactor is absent from the encoded equation. The two cases are repeated chemistry.
- **v6.** Check the intended reference and the SBML-only interpretation separately. Choosing R00713 agrees with the reviewed NAD-dependent reference. Both offered dehydrogenase alternatives share the local EC, so an insufficiency judgment is biologically defensible.
- **v13.** The reviewed glycine identity and NAD/NADH pair support comparison to reverse-oriented glycine dehydrogenase. Omitted ammonia, water and protons limit what the simplified equation establishes.
- **v16.** MetaboLLM selected the rank-one reference R10517. Qwen selected the rank-two peroxide-forming R07171. The reviewed water-forming reference matches after scaling and accounting for omitted protons and water. The historical local EC points to respiratory complex I. The reduced equation cannot prove the mechanism or identify a specific quinone-mediated complex.

Canonical labels disambiguate compressed symbols such as ICIT, GLX, GLY and SUCCSAL. Local EC can help distinguish v3/v4 and can be ambiguous or misleading on v6/v16. Both final models saw the same labels and EC claims. This single-pass comparison cannot isolate their effects, establish calibrated confidence or estimate robustness across models, runs or alternative prompts.
