# Cook–Antotate case study

## Case study rationale

We applied AAAIM to the kinetic metabolic model of an *E. coli* cell-free lysate published by Cook and colleagues. Its paired unannotated and annotated supplements enable evaluation of a practical workflow from source-model normalization to reaction annotation. Unlike the May–Sershen assessment, which supplied manually reviewed species identities to reaction annotation, this case study used AAAIM's automated species handoff. [Cook et al., model and supplements](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014227) · [May–Sershen workflow](../setup_report.md#3-recovered-maysershen-workflow)

## Methods

The unannotated source model supplied all prediction context. A pinned locally executed Qwen model normalized species and selected candidates returned by direct database lookup. Supported chemical identities with validated whole-species qualifiers were passed to the reaction pipeline. The lexical and fine-tuned dense rankers searched a frozen KEGG catalog. Reciprocal rank fusion provided 10 candidates for schema-constrained grounded selection. A deterministic structural filter excluded one-sided sinks. The corrected baseline reused previously generated predictions after verifying equivalence of the eligible reactions' retrieval inputs, offered evidence, and selection bindings.

Species output was assessed through direct database cross-references to published annotations. We scored reactions with independently supported KEGG accessions using exact identifier matches. Neither the unresolved references nor structural exclusions entered reaction correctness denominators. [Technical methods](SUPPLEMENTARY_METHODS.md)

## Results

Final species annotation coverage was 54/101 (53.47%). Cross-reference agreement among evaluable annotations was 18/27 (66.67%) for species with one supported mapping and 30/41 (73.17%) when any supported mapping was accepted. Recovery across the full corresponding mapped populations was 18/35 (51.43%) and 30/50 (60.00%). The two populations overlap. These agreement figures describe the fixed identifier mapping.

The structural filter excluded 37 confirmed modeling sinks and left 57 eligible biochemical transformations. Of these, 49 had strict reference identifiers and 8 remained unresolved. Hybrid retrieval contained the reference in the top ten for 49/49 (100.00%). Grounded selection matched 48/49 (97.96%), compared with 46/49 (93.88%) for accepting the first fused hit. The paired change was +4.08 percentage points, with 3 gains and 1 loss (two-sided exact McNemar p = 0.625). Annotation coverage was 57/57 (100.00%), with 0 biological abstentions. The sole incorrect strict selection was a stereochemical specificity discrepancy despite the accepted candidate being offered. [Figures and data tables](FIGURE_AND_TABLE_INDEX.md)

## Discussion and limitations

Complete retrieval of supported reaction identifiers in this model did not require complete upstream species annotation. For affected strict reactions, equation context and the remaining evidence accompanied 27/27 top-ten reference hits and 26/27 final exact matches. The observational analysis cannot determine how much each information source contributed. Taxonomy-dependent lookups, identifier granularity, stereochemistry, and unverified cross-reference equivalence limited species coverage and interpretation. Strict reaction reference coverage was 49/57 (85.96%). Shared chemistry and repeated equations limit independence, and the paired comparison gives limited evidence for a repeatable selection advantage. Possible relatedness to training data remains unresolved. These results characterize one application of the workflow rather than independent benchmarking across models.
