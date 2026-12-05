# Read-only Windows policy inventory. Writes diagnostic evidence beside this script.
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$admin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$result = [ordered]@{
    collected_utc = [DateTime]::UtcNow.ToString('o')
    administrator_token = $admin
    command = 'C:\Windows\System32\CiTool.exe -lp -json'
    read_only = $true
}
try {
    if (-not $admin) { throw 'Administrator token unavailable; no policy query attempted.' }
    $raw = & 'C:\Windows\System32\CiTool.exe' -lp -json
    $result.exit_code = $LASTEXITCODE
    $result.inventory = ($raw -join "`n") | ConvertFrom-Json
} catch {
    $result.error = $_.Exception.Message
}
$result | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'policy_inventory.json') -Encoding UTF8
