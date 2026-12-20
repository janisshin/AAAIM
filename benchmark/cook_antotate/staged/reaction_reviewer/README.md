# Cook–Antotate offline reaction review

Open the generated `_prompt14a_private/reviewer/index.html` directly in a desktop browser. The page contains the frozen review data and runs locally. Keep the page and exported JSON files private.

1. Use Previous, Next, or the ID/ordinal jump. Search, status and stratum filters affect the overview and Previous/Next. Jump always addresses the full source order.
2. Compare S001 with the frozen selected KEGG evidence. Expand the participant handoff or candidate list for details. Qwen rationale and confidence are optional and collapsed initially.
3. Choose accept, reject, correct or uncertain and enter a justification. Use a frozen alternative or enter a different KEGG accession. Outside-top-ten accessions receive a syntax check only. Use the separate no-match field to record the conclusion, evidence and scope when appropriate.
4. Apply your edits. You can revise applied decisions during the review. Export progress before closing and import the downloaded JSON at your next session. Browser autosave is disabled. Pending rows can carry notes and flags. The completed export becomes available after every row has a valid non-pending decision.

This is a prediction-visible practical review. Confidence is model-reported and uncalibrated. An uncertain decision records insufficient confidence in the review conclusion. Ordinary rejection leaves the existence of another KEGG match open.

To verify a local export, run the independent validator using the existing primary AAAIM Python environment, from the dedicated worktree:

```powershell
& 'C:\Users\janis\Documents\software_projects\janisshin\AAAIM\aaaim\Scripts\python.exe' -B benchmark/cook_antotate/staged/prompt14a_validate.py benchmark/cook_antotate/staged/_prompt14a_private/review-dataset.json 'C:\path\to\your-review.json'
```

Add `--completed` to require the completed export form or `--summary` for descriptive review counts by stratum, correction source and flag. The validator reads both files, verifies the dataset seal and the export's bindings, and prints the completion counts and SHA-256 of the export's canonical JSON. The timestamps are browser-clock timestamps.

The v1 export has a dataset binding, an export kind, all rows in source order and counts for all five statuses. Each row includes its original prediction, review status, replacement, justification, flags, optional scoped no-match note and timestamp. Only corrections can carry a replacement. The dataset ships separately from review decisions. `prompt14a.py` assembles the private HTML from these assets, escaping embedded JSON and rendering all model strings as text.

For a manual browser smoke test, open the local file, verify 94 pending and a disabled completed export, jump to ordinal 94, step backward, filter for sinks, inspect the ten candidates and confirm that rationale starts collapsed. Export and reimport the all-pending state. Use a synthetic fixture for any decision-entry tests during preparation.
