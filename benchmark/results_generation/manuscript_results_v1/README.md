# AAAIM local reaction annotation results: publication candidate

Sanitized aggregate publication. Prompt11 authorizes this sanitized publication after quality control.

Start with `RESULTS_SUMMARY.md`; methods, limitations and manuscript outline accompany it. Tables01–11 and supplements contain aggregate validation and held-out results, exact counts and cluster-aware intervals. Figures include eight main and six supplements in PDF/SVG/300dpi PNG, with standalone captions and a machine-readable inventory.

`aggregate_metrics.json` is the common figure/table data source (rates are proportions). Run `figure_scripts/generate_figures.py` with the existing repository `aaaim/Scripts/python.exe` to regenerate figures entirely from aggregates. Source registry contains repository-relative file identities and hashes only; private source contents are not included. Full statistical recomputation requires the preserved original local artifacts and analysis scripts, kept outside this publication candidate.

Excluded: individual reference labels, requests, responses, evidence records, checkpoints, weights, environments, per-reaction outputs and model/cluster identifier tables. Only cross-group descriptive summaries remain; individual anonymous group records and points are omitted. Tests/logs with local machine/path metadata are excluded. A sanitized verification summary is in `VERIFICATION.json`.

Historical full-corpus exposure and outcome-informed splits limit held-out interpretation. R8 remains the frozen selection input; no pipeline was retrospectively changed. GPT is deferred, with null fields, and the original planned model comparison remains incomplete. Strict and relaxed scoring are separate. All 14 final PDFs were rasterized using the existing LibreOffice PDFium library and visually compared with their PNG exports; see PDF_QUALITY_CONTROL.md.
