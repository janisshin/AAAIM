# Biological interpretation

The labels distinguish 15 reference-positive reactions from six retained reviewed no-match cases. v20 is listed separately. The same reviewed species, canonical names, and reaction-local EC claims were used in both runs. Claims may contextualize abbreviated reaction chemistry, with historical provenance and ambiguity retained.

## Changed predictions or remaining errors

| Reaction | Model | Historical | Updated | Interpretation |
| --- | --- | --- | --- | --- |
| v6 | Qwen | R00713 (correct_positive) | R00713 (correct_positive) | The assessment equation omits the nicotinamide cofactors. R00713 and R00714 share the local EC 1.2.1.16. Reference agreement does not demonstrate cofactor discrimination. |
| v14 | Qwen | R10517 (wrong_no_match) | R10517 (wrong_no_match) | The lumped NADH respiration equation produces protons rather than water. Similar oxygen and NADH operands do not establish identity. The selected candidate at rank 2 is 2 NADH + 2 H+ + Oxygen <=> 2 NAD+ + 2 H2O |
| v15 | Qwen | R00700 (wrong_no_match) | R00700 (wrong_no_match) | The incomplete NAD+ reduction half-reaction has no explicit chemically matching donor. H denotes a proton. The selected candidate at rank 2 is Hydrogen + NAD+ <=> NADH + H+ |
| v16 | Qwen | R07171 (wrong_positive) | R07171 (wrong_positive) | The reviewed water-forming NADH oxidase R10517 matches after scaling and accounting for omitted water and protons. A peroxide-forming candidate has a different product. The simplified equation does not establish the native enzyme mechanism. The selected candidate at rank 2 is NADH + H+ + Oxygen <=> NAD+ + Hydrogen peroxide |
| v17 | Qwen | R00112 (wrong_no_match) | R00700 (wrong_no_match) | The NAD-to-NADH half-reaction omits the electron donor and balancing species. The selected candidate at rank 3 is Hydrogen + NAD+ <=> NADH + H+ |
| v18 | Qwen | R11106 (wrong_no_match) | R11106 (wrong_no_match) | The lumped proton-producing FADH2/O2 step lacks evidence for a specific biochemical oxidase or unrelated substrate. The selected candidate at rank 7 is Monodechloroaminopyrrolnitrin + FADH2 + Cl- + Oxygen + H+ <=> Aminopyrrolnitrin + FAD + 2 H2O |
| v19 | Qwen | R00086 (correct_positive) | R00086 (correct_positive) | KEGG equation is ATP hydrolysis in reverse and omits model's four protons; it does not encode compartment-specific proton coupling. |
| v20 | Qwen | R00086 (wrong_no_match) | biomass_excluded | REG-002 excludes ATP-to-Biomass deterministically. It has no revised selector result. |
| v21 | Qwen | R07182 (wrong_no_match) | R00700 (wrong_no_match) | The proton-to-Degrade equation is a disposal step without a specific transformation or inferred redox partner. The selected candidate at rank 6 is Hydrogen + NAD+ <=> NADH + H+ |
| v22 | Qwen | R00086 (wrong_no_match) | R00086 (wrong_no_match) | ATP-to-Degrade is a bookkeeping drain without explicit water, ADP or phosphate. A specific hydrolysis assignment is unsupported. The selected candidate at rank 1 is ATP + H2O <=> ADP + Orthophosphate |
| v6 | MetaboLLM | R00713 (correct_positive) | R00713 (correct_positive) | The assessment equation omits the nicotinamide cofactors. R00713 and R00714 share the local EC 1.2.1.16. Reference agreement does not demonstrate cofactor discrimination. |
| v14 | MetaboLLM | R10517 (wrong_no_match) | R10517 (wrong_no_match) | The lumped NADH respiration equation produces protons rather than water. Similar oxygen and NADH operands do not establish identity. The selected candidate at rank 2 is 2 NADH + 2 H+ + Oxygen <=> 2 NAD+ + 2 H2O |
| v15 | MetaboLLM | R07171 (wrong_no_match) | R07171 (wrong_no_match) | The incomplete NAD+ reduction half-reaction has no explicit chemically matching donor. H denotes a proton. The selected candidate at rank 1 is NADH + H+ + Oxygen <=> NAD+ + Hydrogen peroxide |
| v17 | MetaboLLM | R00112 (wrong_no_match) | R00112 (wrong_no_match) | The NAD-to-NADH half-reaction omits the electron donor and balancing species. The selected candidate at rank 1 is NADPH + NAD+ <=> NADP+ + NADH |
| v18 | MetaboLLM | appropriate_abstention | appropriate_abstention | The lumped proton-producing FADH2/O2 step lacks evidence for a specific biochemical oxidase or unrelated substrate. |
| v19 | MetaboLLM | R00086 (correct_positive) | positive_abstention | KEGG equation is ATP hydrolysis in reverse and omits model's four protons; it does not encode compartment-specific proton coupling. |
| v20 | MetaboLLM | R00086 (wrong_no_match) | biomass_excluded | REG-002 excludes ATP-to-Biomass deterministically. It has no revised selector result. |
| v21 | MetaboLLM | appropriate_abstention | appropriate_abstention | The proton-to-Degrade equation is a disposal step without a specific transformation or inferred redox partner. |
| v22 | MetaboLLM | R00086 (wrong_no_match) | R00086 (wrong_no_match) | ATP-to-Degrade is a bookkeeping drain without explicit water, ADP or phosphate. A specific hydrolysis assignment is unsupported. The selected candidate at rank 1 is ATP + H2O <=> ADP + Orthophosphate |

The comparisons are paired, descriptive and development-informed. Each model ran one greedy pass. The changed prompt does not establish independent generalization, statistical improvement, or an ability to infer entities the model omits.
