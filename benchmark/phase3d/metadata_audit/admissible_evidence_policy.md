# Proposed evidence policy

Revision dated 2026-12-03. The species fields are existing curated identities from the frozen model-derived evidence tables. The conservative regime tests retrieval from that baseline plus A and B. The metadata-assisted regime also treats qualifying supplied ECs as available evidence and reports its dependence on their provenance. [Initial evidence policy](revisions/initial/admissible_evidence_policy.md)

Preserve the archived baseline byte for byte. A and B require exactly one ChEBI identity from the historical species evidence, supported by an explicit native biological `is` qualifier. Record unqualified or other assertions as unsupported for enrichment. Require a nonempty canonical label for A, and compare with the exact baseline display name after case and whitespace normalization to avoid repeating it. Flag multiple ChEBI or direct KEGG identities, ambiguous mappings, and contradictions as audit findings. Skip new text from affected participants. B adds a unique exact mapped compound only when direct KEGG compound evidence is absent. Existing direct KEGG IDs stay in the baseline. This policy deliberately abstains from protonation hierarchy expansion, synonym guessing and conflict repair.

EC is a production capability intended to supplement chemical evidence when the input supplies an enzyme class. An explicit local EC is different from a class derived through a curated reaction assignment. Apply the following source rules before retrieval.

| Source | Conservative | Metadata-assisted |
|---|---|---|
| Explicit reaction-local EC in a native annotation or marked EC token | C omitted in this experiment | Eligible with source recorded and no evidence of derivation from the target |
| EC attached to an enzyme species or modifier | C omitted | Eligible when the model supplies an enzyme role or explicit enzyme evidence. Modifier membership alone is insufficient |
| EC on an independently supplied protein annotation | C omitted | Eligible where the evidence and the association to this reaction are explicit. Inferring EC from a protein identifier would additionally require an approved pinned, label-independent protein-to-EC mapping. The current protocol includes no new protein lookup |
| Model-local EC of uncertain history | Excluded | Eligible only from an allowed local source with uncertainty preserved in the ledger |
| EC derived from a benchmark reaction reference or an equivalent reaction cross-reference | Prohibited | Prohibited |

Use complete four-part EC numbers already present in admissible model fields. Reject cross-reference strings that merely resemble an EC and reject claims known to come from reaction reference records. Co-location of an EC and a reaction link is a reason to record uncertainty, not proof of derivation. Before execution, freeze a source ledger by model and reaction key that records raw EC, location or qualifier, species/GPR linkage if applicable, provenance class, known exclusions and their reasons. The coverage projection identified no **confirmed** target-derived EC claims from the existing audit records. It excludes known target-derived evidence by rule and cannot establish independence of the 934 validation candidates.

E requires an eligible C input in the metadata-assisted regime and a separately approved EC-keyed nomenclature snapshot with explicit transfer status, a fixed retrieval date and digest. Use the primary accepted label from a verified active entry. Follow a unique documented transfer to an active entry with a trace of all hops. Missing, deleted, ambiguous, and cyclic transfers yield no label. Retain the original supplied EC in C. Store EC, status, accepted name, resolution path, source release and checksum. An EC identifies an enzyme class and does not establish protein identity. KEGG ENZYME reaction associations stay out of enrichment and candidate generation.

Raw reaction names, identifiers, notes, pathways, protein labels, GPR strings and EC-tagged KO labels remain audit-only. The metadata-assisted regime can extract an explicitly supported EC token from a local field without serializing the remainder of that field. Answer-linked KEGG, Rhea, MetaNetX and equivalent reaction conversions are prohibited in both regimes.

### EC and chemical disagreement

Keep C as soft query text. Candidate retrieval remains full catalog. It neither filters by EC nor fabricates missing chemical participants. A retrieved EC match provides no basis for automatic acceptance when there is conflicting participant evidence.

A future review warning could surface a large discrepancy when both sides of the modeled equation have well-supported compound identities and an EC annotation's independently documented substrate or product classes conflict with those identities. Show the model-local EC source, observed participants and the reason to review. A missing cofactor, reaction direction, stoichiometric normalization, transport context or a broad EC class warrants caution before interpreting a mismatch as a contradiction. For this evaluation, qualitatively inspect examples where C substantially moves candidates with weak or contradictory chemical support, preserving the original equation. No scorer, filter, consistency algorithm or selector change is proposed for implementation in this phase.
