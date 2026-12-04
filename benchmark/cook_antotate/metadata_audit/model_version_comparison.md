# Model version comparison

S001 is the sole model-specific prediction source. S004 is the primary
reference, and S005 is its secondary SBML reference. The Phase 0 designation
of S005 as annotation input was incorrect and is superseded here.

Antimony 3.1.3 in the required `aaaim` environment compiles S001 and S004
successfully. libSBML 5.21.1 parses all three with zero parser diagnostics.
All have model ID `__main`, 101 species, 94 reactions, one implicit
`default_compartment`, 893 parameters, 287 rules, 100 initial assignments,
and no events. S001 has 100 explicit species declarations and one additional
species inferred from reaction participation. All identifiers survive conversion.

`structural_comparison.json` compares compartment attributes, species state,
ordered reactant/product stoichiometry, modifiers, reaction reversibility and
compartment, kinetic laws, parameters, initial assignments, rules, events,
functions and units. All compared structural sections are identical in each
of the three pairwise comparisons. The one-to-one species/reaction CSV mappings
therefore rely on participation and mathematical context, not IDs alone.
This establishes structural comparability, not independent biological truth.

S004 and S005 agree on all 63 CV resources and all species names. Relative
to S001, 54 species gain nonempty names and 63 gain identity annotations.
Nine published display-name declarations equal their IDs, and Antimony
does not serialize those as distinct SBML names. No reaction names or CV
references are added. All 94 SBML reaction reversible flags are true,
including sinks, despite the Antimony `->` notation. This is the converter's
interpretation, also present in S005; the audit did not rewrite directionality.
These comparisons do not simulate trajectories or prove numerical equivalence
under every solver.

Prediction preparation uses `loadAntimonyFile(S001)` followed by
`getSBMLString(getMainModuleName())`, after clearing Antimony state. The
separate local output is `../prediction_inputs/S001_unannotated.sbml`.
It is created before either reference is loaded, has zero annotation XML/CV
resources, and no inherited reference species names or database identifiers.
Its SHA-256 is recorded in `model_inventory.json`. A file round trip retains
the complete audited structure. Originals remain unchanged.

AAAIM's `core/model_info.py:detect_model_format` and species extractors read
SBML through libSBML; `core/reaction/species_evidence.py:load_model` likewise
requires SBML. They provide no direct Antimony-file annotation entry point.
The existing Antimony dependency supplies compatible conversion without
changing AAAIM. The derived model is ignored by Git pending redistribution
clearance; the conversion script and provenance are published instead.
