# Inspect native files as data; never load them or change trust settings.
$ErrorActionPreference = 'Stop'
$rows = foreach ($source in @('pypi_artifact_audit.json', 'conda_artifact_audit.json')) {
    $audit = Get-Content -LiteralPath (Join-Path $PSScriptRoot $source) -Raw | ConvertFrom-Json
    $packages = if ($source.StartsWith('pypi')) { $audit.releases } else { $audit.packages }
    foreach ($package in $packages) {
        foreach ($native in $package.native_files) {
            $signature = Get-AuthenticodeSignature -LiteralPath (Join-Path $PSScriptRoot $native.diagnostic_path)
            [ordered]@{
                source_audit = $source
                version = $package.version
                package = $(if ($package.basename) { $package.basename } else { $package.windows_cp312_x86_64_filename })
                member = $native.member
                native_sha256 = $native.sha256
                status = [string]$signature.Status
                status_message = $signature.StatusMessage
                signature_type = [string]$signature.SignatureType
                signer_subject = $signature.SignerCertificate.Subject
                signer_thumbprint = $signature.SignerCertificate.Thumbprint
            }
        }
    }
}
$rows | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'authenticode_audit.json') -Encoding UTF8
Write-Output ('Inspected {0} native artifacts.' -f @($rows).Count)
