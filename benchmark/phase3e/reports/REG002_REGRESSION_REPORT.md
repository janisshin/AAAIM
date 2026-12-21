# REG-002 offline regression report

Verified implementation `8a93abc721f1a7c189af397a84f51a16f9268cc2` builds on
`2ca3097f2871e03b8c29a9c33b3c0fab522061b1`. The full suite ran with the
existing AAAIM interpreter and installed Phase 3B encoder fixture.

| Suite | Result |
| --- | --- |
| Public grounded, Phase 3 retrieval, public annotation, and validation | 160 passed, one skipped, no failures or deselections |
| Exact CI filter for REG-001 and REG-002 | Six passed, 110 deselected, no failures or skips |
| May frozen request, resource and evidence checks | Passed, zero generation |

The full suite skipped the opt-in fresh full-catalog CPU encoding smoke test.
The committed document matrix and its matched encoder were verified by digest.
The suite produced the existing AnyIO pytest alias deprecation warning. The
focused result is the Windows run of the same test selection configured in the
Ubuntu workflow. GitHub-hosted execution and branch-protection settings are
not asserted here.

REG-002 checks all six biomass metadata locations with mixed-case and
embedded substring matches, ordinary chemistry in a model that has unrelated
biomass, a modifier-only biomass attachment, ATP and proton Degrade
reactions, empty reactants and products, and the inclusion override. Mocked
public reaction-only and combined calls confirm skipped rows carry reasons
and no query, retrieval or selector dispatch occurs. Existing tests cover
mocked strict selections and abstentions, invalid responses, cache digest
components, and explicit capture of annotations in a separate SBML.

An AST comparison against the starting production commit matched
`GroundedAnnotation`, `classify_response`, `validate_evidence` and
`render_input`. The encoder release archive, encoder manifest, checkpoint,
tokenizer, tokenizer configuration and saved document matrix all matched the
frozen hashes. Catalog identity and ranking parameters were checked by the
May preflight. Neither suite evaluated new biological outcomes.
