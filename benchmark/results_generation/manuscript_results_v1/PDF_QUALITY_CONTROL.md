# PDF figure quality control

All eight main and six supplementary PDFs were rasterized at150dpi with the pre-existing LibreOffice PDFium renderer using the existing aaAIM interpreter. Side-by-side rendered PDF/300dpi PNG comparisons were visually inspected, with full-size checks of paired matrices and the revised S1. No clipping, missing fonts, panel misalignment, or missing graphics was found. Numeric raster differences reflect antialiasing and layout rounding. No dependencies were installed.

The privacy-hardened S1 displays existing aggregate counts of improving, unchanged and worsening groups. The other13 PNGs are byte-identical to the original reviewed exports. An encoding issue caught during regeneration was corrected with explicit UTF8 before this final review. No scientific values, intervals, scoring rules or interpretations changed. PDF author fields are empty; metadata contains figure titles, Matplotlib creator/producer and export date only.

| Figure | Page width (pt) | Page height (pt) | PDF SHA256 |
| --- | ---: | ---: | --- |
| figure_01_retrieval | 872.400 | 367.400 | 12e193cff4af542d6929168536ce7147b507eea9cf6070f7e1e8227790b3675b |
| figure_02_retrieval_ablations | 872.422 | 404.400 | c4333c04df7ff450b39509f55a1f0352a0c091aa8a3224b9e2a9eb55e173bf2a |
| figure_03_strict_accuracy | 872.400 | 368.400 | 9175ac333fec74ab0243f29e69c470d2379d19eb2953abee3e5bde58b63f638a |
| figure_04_precision_coverage | 800.400 | 366.900 | 36db735382a250ba46ef259455990a985acde479b37af8d3682971ead593cd1b |
| figure_05_output_reliability | 872.400 | 584.400 | a34d96ce9eb16ee28335cd51bab3ea76ffd5769db5819afacc2356363e89b53d |
| figure_06_paired_outcomes | 1002.000 | 476.400 | 4b74dc2ed08a4cb36c8994d726db9a5d37915dbdfa74d7cb7b98ce5f9ccb647e |
| figure_07_opportunity_outcomes | 1016.400 | 582.900 | 177a748f5cfd9750edb0351da5724629b175d30bcf1134b6b37ae222b6a32c6d |
| figure_08_efficiency | 872.400 | 584.400 | 1508dc229a39b0e2875eabb9c6fea1a634926e2896588377de50a4152c066311 |
| supplement_S1_heterogeneity | 800.400 | 510.900 | 7ca40ef115bc0c66f673262206a4ed5a9a5dadfbc080ae80629616d324ece556 |
| supplement_S2_abstention | 800.400 | 354.000 | d867b2195f1194f5070184f019a24951d1e0be6461ef2fa6c6845b7d4ee0a5d2 |
| supplement_S3_failure_diagnostics | 1016.400 | 368.400 | 3f05e37f8aaf26a7ea7aaf6f1b7d9bbdd1790f8ab84deaf29a196de59f9a2a85 |
| supplement_S4_mcqa_compliance | 800.400 | 332.400 | ac6bc52ffa0007220e0b6b7d25b41f07e3deee0ffa94efc073445bad6af6c11c |
| supplement_S5_fusion_all_metrics | 872.400 | 332.400 | 273d96f6ec2d637e76bc91f048fd5dced98b85dc2967bcd39b12916d1abcfbde |
| supplement_S6_relaxed_paired | 670.799 | 476.400 | 44a7bbabbc6acfd2db14da35c477d7f478fc4a6165b9c553406d24af6dece981 |
