# Read-only, bounded Code Integrity queries; exports selected event fields only.
$ErrorActionPreference = 'Stop'
$log = 'Microsoft-Windows-CodeIntegrity/Operational'
$recent = @(Get-WinEvent -FilterHashtable @{LogName=$log; Id=3033,3077,3089} -MaxEvents 600)
$blocks = @($recent | Where-Object { $_.Id -in @(3033,3077) -and $_.Message -match '_libsbml.cp312-win_amd64.pyd' })
$activities = @($blocks | ForEach-Object { ([xml]$_.ToXml()).Event.System.Correlation.ActivityID } | Select-Object -Unique)
$signatures = @($recent | Where-Object { $_.Id -eq 3089 -and ([xml]$_.ToXml()).Event.System.Correlation.ActivityID -in $activities })
$activation = @(Get-WinEvent -FilterHashtable @{LogName=$log; Id=3099} -MaxEvents 7)
$records = @($blocks + $signatures + $activation | Sort-Object RecordId -Unique | ForEach-Object {
    $xml = [xml]$_.ToXml()
    $data = [ordered]@{}
    foreach ($entry in $xml.Event.EventData.Data) {
        $data[[string]$entry.Name] = [string]$entry.'#text'
    }
    [ordered]@{
        event_id = $_.Id
        record_id = $_.RecordId
        time_utc = $xml.Event.System.TimeCreated.SystemTime
        activity_id = $xml.Event.System.Correlation.ActivityID
        event_data = $data
    }
})
[ordered]@{
    collected_utc = [DateTime]::UtcNow.ToString('o')
    provider = 'Microsoft-Windows-CodeIntegrity'
    channel = $log
    bounds = 'Latest 600 events with IDs 3033/3077/3089; exact libSBML filename and correlated signatures; latest 7 activation events (3099). Not a full log export.'
    records = $records
} | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'code_integrity_policy_events.json') -Encoding UTF8
Write-Output ('Exported {0} libSBML block/signature records and {1} activation records.' -f ($blocks.Count + $signatures.Count), $activation.Count)
