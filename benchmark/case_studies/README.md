# Case studies

## May–Sershen reaction retrieval

- [Controlled retrieval ablation](may_sershen_retrieval_ablation/README.md): baseline reproduction, metabolite-name, compound-ID, and EC enrichment; frozen rankings, metrics, figures, tests, and provenance.
- [Follow-up](may_sershen_retrieval_ablation/followup/README.md): enzyme-name enrichment, component-specific query representations, fusion analysis, and reactions without an accepted match.
- [Original reviewed report](../../MaySershen/MaySershenTBME2016_final.md), [paper](../../MaySershen/MaySershenTBME2016.pdf), and [source archive](../../MaySershen/AAAIM_MaySershenTBME2016.zip).

The original source bundle remains in `MaySershen/` because the frozen reproduction script expects that archive path. Extracted audit inputs live in the ablation's `inputs/` directory. Keeping the existing layout preserves the recorded script and artifact hashes.

Use the repository's `aaaim` virtual environment. From the repository root:

```powershell
& .\aaaim\Scripts\python.exe -m pytest benchmark/case_studies/may_sershen_retrieval_ablation/test_experiment.py benchmark/case_studies/may_sershen_retrieval_ablation/followup/test_followup.py -q -p no:cacheprovider
```

Full retrieval reproduction additionally needs the local inference archive and resource snapshots listed in each experiment's provenance. Model, embedding, plotting-library, and intermediate ranking caches are excluded from Git by the case study's `.gitignore`. Consult the experiment READMEs for reproduction details; validation of the saved artifacts does not rerun inference.
