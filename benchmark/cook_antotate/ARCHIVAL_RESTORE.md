# Cook–Antotate portable restoration

The verifier reads the private archive and the checked-out case-study code. It verifies Git ancestry, payload and supplement bytes, and the frozen scientific results. It accepts a detached checkout. It uses the pinned compound mapping and reaction catalog, and checks the archived REG-001 equivalence records and their parent freezes. The historical request and tokenizer preparation procedures, original approval gates, and fresh inference are outside this verification. [Archival verification](FINAL_ARCHIVAL_VERIFICATION.md) · [Reproducibility manifest](reproducibility_manifest.json)

## Verify from the archive

From the primary repository checkout, set the case-study repository, existing AAAIM interpreter and private archive paths for the current machine:

```powershell
$primary = (git rev-parse --show-toplevel).Trim()
$python = Join-Path $primary 'aaaim/Scripts/python.exe'
$caseRepo = Join-Path $primary 'benchmark/integration_worktrees/cook_antotate'
$archive = '<approved private archive directory>'
$entry = 'benchmark/cook_antotate/verify_archival.py'
& $python -B (Join-Path $caseRepo $entry) --repo $caseRepo --archive $archive
```

Use `--supplement <directory>` if the verified manuscript support supplement is stored separately. Use `--resources <root>` for an alternate directory containing the pinned files under `data/kegg`. Use `--primary-inputs <root>` for an alternate directory containing the four source inputs under `benchmark/case_studies/cook_antotate`. The defaults use the private archive.

## Restore to an isolated checkout

Use a short, previously unused absolute path. Run from the primary checkout. The manifest contains private paths, so keep this operation local.

```powershell
$restoreRoot = Join-Path $env:TEMP 'cook-restore-new'
if (Test-Path -LiteralPath $restoreRoot) { throw 'Choose a new restoration directory' }
$checkout = Join-Path $restoreRoot 'benchmark/wt/r'
$revision = (git rev-parse 'benchmark/cook-antotate-case-study^{commit}').Trim()
git -c core.longpaths=true worktree add --detach $checkout $revision
if ($LASTEXITCODE -ne 0) { throw 'Could not create the detached checkout' }
& $python -B (Join-Path $checkout $entry) --repo $checkout --archive $archive
if ($LASTEXITCODE -ne 0) { throw 'Archive verification failed' }

$manifestPath = Join-Path $archive 'archive-manifest.json'
$manifestHash = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash
if ($manifestHash -ne 'f454b21d7a7cd1ef0ceddc5c10284e4dabc43c8858802042baa0517ec65191cd') {
    throw 'Unexpected archive manifest'
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($record in $manifest.files.PSObject.Properties) {
    $parts = $record.Value.restore_relative_path.Split('/', 2)
    $owner = switch ($parts[0]) {
        'case-study-worktree' { $checkout }
        'primary-checkout' { $restoreRoot }
        default { throw 'Unexpected restoration owner' }
    }
    $destination = Join-Path $owner $parts[1]
    if (-not (Test-Path -LiteralPath $destination)) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
        $source = Join-Path (Join-Path $archive 'payload') $record.Name
        Copy-Item -LiteralPath $source -Destination $destination -ErrorAction Stop
    }
    if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $record.Value.sha256) {
        throw "Restore checksum mismatch for $($record.Value.restore_relative_path)"
    }
}
& $python -B (Join-Path $checkout $entry) --repo $checkout --archive $archive `
    --primary-inputs $restoreRoot --resources $checkout --verify-restored
```

The final command authenticates every restored payload file and evaluates the restored data and resources. It prints aggregate results and verification metadata. The archive can remain outside Git, and the interpreter can remain in the primary checkout. For verified text files outside the private payload, the verifier accepts Windows checkout conversion only when the LF Git blob has the expected SHA-256 and matches the working file after CRLF normalization.
