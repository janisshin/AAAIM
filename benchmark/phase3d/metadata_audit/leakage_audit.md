# Leakage audit

| Field | Provenance | Review decision |
|---|---|---|
| Baseline species IDs, names and equation | Original frozen serialization | Category 1, historical input, with KEGG reaction tokens redacted by the historical template |
| Baseline compound annotations | Curated species evidence extracted from SBML | Category 1 under the conditional species regime. The historical representation stays fixed |
| A and B | Exact ChEBI identity and deterministic local mapping lookup | Category 2 after qualifier and ambiguity checks |
| C with structurally associated EC-coded identifier | Reaction-local modifier or FBC gene-product identifier, independently supported | Category 1 when criteria in the policy are met. No rows qualified |
| Reaction-level EC claims, encoded reaction names, modifier annotations without independent provenance | Same model can carry curated reaction references and enzyme metadata | Category 4. Associations and source categories are recorded, and the uncertain EC field stays out of queries |
| E | Accepted EC label from approved independent nomenclature | Category 2 conditional on C and source pinning. No current additions |
| KEGG reaction/Rhea/other reaction-record links | Curated cross-references or lookup from reaction ID | Category 3. Excluded even if a different namespace can map back to the answer |
| Reaction descriptions, names, pathways, notes, GPR and protein labels | SBML model metadata, with heterogeneous provenance | Audited only. Candidate future use would need its own provenance decision |

The evaluation labels were derived from curated reaction annotations. Correlation with an answer is compatible with independently supplied biochemical evidence. The risk arises when the information was copied from or reconstructed through the reference reaction. In particular, majority voting across reaction `NAME` values does not turn reaction names into EC nomenclature. A global, label-blind KO reverse index avoids per-target lookups, but its entries may label subunits, isozymes or multifunctional proteins, with neither an accepted class name nor transfer status.

The audit derives its model allowlist from the checksum-verified assignment manifest before opening any SBML. No held-out model file is opened. For mixed frozen exports, `mixed_csv` uses the first model key and byte-level record framing to discard excluded rows before UTF-8 decoding and CSV field parsing. An unknown record boundary, unterminated quote or wrong allowed-key count stops the audit. The synthetic tests include a skipped multiline record containing invalid UTF-8. Historical combined labels, rankings or diagnostics are not needed by the runnable audit. During the preliminary inventory, the historical split summary was printed and exposed some cross-split aggregate and overlap data. No held-out reaction records or models were opened, and the summary is excluded from the implementation and decision criteria.

The model registry is used only as a checksum manifest for allowlisted SBML. SHA verification of mixed biological CSVs would have required traversing all payload bytes for hashing, so this audit relies on the selective projection and independently verified validation-query archive. Exact query reconstruction provides an independent end-to-end check of the baseline projection.
