param(
    [Parameter(Mandatory)]
    [ValidateSet('Setup','CollectProbe','CollectRun','Cleanup')]
    [string]$Action
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$evidence = Join-Path $root 'outputs/production_acceptance/v13_3_24'
$program = (Resolve-Path -LiteralPath (Join-Path $evidence 'host/vsoul_v1324_python.exe')).ProviderPath
$statePath = Join-Path $evidence 'wfp_temporary_state.json'
$rule = 'VSoul-V13-3-24-Isolated-Host-Outbound'
$subcategory = '{0CCE9226-69AE-11D9-BED3-505054503030}'
$me = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this action in an elevated PowerShell window.'
}

function Set-FailureAudit([string]$Value) {
    auditpol.exe /set "/subcategory:$subcategory" "/failure:$Value" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "AuditPol could not set failure auditing ($LASTEXITCODE)." }
}

function Assert-ScopedRule {
    $current = Get-NetFirewallRule -Name $rule -PolicyStore ActiveStore
    $application = $current | Get-NetFirewallApplicationFilter
    if ($application.Program -ne $program -or $current.Direction -ne 'Outbound' -or
        $current.Action -ne 'Block' -or $current.Enabled -ne 'True') {
        throw 'The effective firewall rule does not match the dedicated executable.'
    }
}

if ($Action -eq 'Setup') {
    if (Test-Path -LiteralPath $statePath) { throw 'Prior setup state exists. Clean it up before another setup.' }
    if (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue) { throw 'A rule with the reserved name already exists.' }
    if (@(Get-NetFirewallProfile -PolicyStore ActiveStore | Where-Object Enabled -ne 'True').Count -gt 0) {
        throw 'A firewall profile is disabled. This workflow does not change profile settings.'
    }
    $policy = auditpol.exe /get "/subcategory:$subcategory" /r
    if ($LASTEXITCODE -ne 0) { throw "AuditPol could not snapshot policy ($LASTEXITCODE)." }
    $fields = @($policy | ConvertFrom-Csv)[0].PSObject.Properties.Value
    $setting = 0
    if (-not [int]::TryParse([string]$fields[-1], [ref]$setting) -or $setting -notin 0,1,2,3) {
        throw 'Could not interpret the original Filtering Platform Connection audit policy.'
    }
    [ordered]@{
        program = $program
        rule = $rule
        started_utc = [DateTime]::UtcNow.ToString('o')
        prior_failure_enabled = [bool]($setting -band 2)
    } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding ascii
    try {
        New-NetFirewallRule -Name $rule -DisplayName $rule -Program $program -Direction Outbound -Action Block -Profile Any -Enabled True | Out-Null
        Set-FailureAudit 'enable'
        Assert-ScopedRule
    } catch {
        Write-Warning 'Setup did not finish. Run Cleanup to restore the saved state.'
        throw
    }
    return
}

$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
if ($state.rule -ne $rule -or $state.program -ne $program) { throw 'Temporary policy state does not match this host.' }
if ($Action -eq 'Cleanup') {
    $existing = Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue
    if ($existing) {
        if (($existing | Get-NetFirewallApplicationFilter).Program -ne $program) {
            throw 'Reserved rule points to a different program.'
        }
        $existing | Remove-NetFirewallRule
    }
    if ($state.prior_failure_enabled) { Set-FailureAudit 'enable' } else { Set-FailureAudit 'disable' }
    Move-Item -LiteralPath $statePath -Destination (Join-Path $evidence 'wfp_restored_state.json') -Force
    return
}

Assert-ScopedRule
$probe = Get-Content -LiteralPath (Join-Path $evidence 'os_probe.json') -Raw | ConvertFrom-Json
if ($probe.winsock_code -ne 10013 -or $probe.process_image -ne $program) {
    throw 'No explicit Winsock denial from the dedicated normal-user host.'
}
$since = [DateTime]::Parse($state.started_utc)
$targetProcessId = [uint64]$probe.pid
$records = @(Get-WinEvent -FilterHashtable @{LogName='Security'; Id=5156,5157; StartTime=$since} |
    ForEach-Object {
        $event = $_
        $fields = @{}
        foreach ($entry in ([xml]$event.ToXml()).Event.EventData.Data) { $fields[$entry.Name] = $entry.'#text' }
        $id = [string]$fields['ProcessID']
        if ($id.StartsWith('0x')) { $eventProcessId = [Convert]::ToUInt64($id.Substring(2),16) }
        else { $eventProcessId = [uint64]$id }
        if ($eventProcessId -eq $targetProcessId -and
            ([string]$fields['Application']).EndsWith('\vsoul_v1324_python.exe',[StringComparison]::OrdinalIgnoreCase)) {
            [pscustomobject]@{
                event_id = $event.Id
                record_id = $event.RecordId
                utc = $event.TimeCreated.ToUniversalTime().ToString('o')
                process_id = $eventProcessId
                application = $fields['Application']
                destination = $fields['DestAddress']
                port = $fields['DestPort']
            }
        }
    })
if (-not ($records | Where-Object { $_.event_id -eq 5157 -and $_.destination -eq '1.1.1.1' -and $_.port -eq '443' })) {
    throw 'No matching observed 5157 deny event. Keep GPU generation stopped.'
}
$filename = if ($Action -eq 'CollectProbe') { 'wfp_probe_events.json' } else { 'wfp_generation_events.json' }
ConvertTo-Json -InputObject @($records) -Depth 5 |
    Set-Content -LiteralPath (Join-Path $evidence $filename) -Encoding ascii
