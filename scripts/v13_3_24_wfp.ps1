param(
    [Parameter(Mandatory)]
    [ValidateSet('Setup','CollectProbe','CollectRun','Cleanup')]
    [string]$Action
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$evidence = Join-Path $root 'outputs/production_acceptance/v13_3_24'
$program = [IO.Path]::GetFullPath((Join-Path $evidence 'host/vsoul_v1324_python.exe'))
$statePath = Join-Path $evidence 'wfp_temporary_state.json'
$rule = 'VSoul-V13-3-24-Isolated-Host-Outbound'
$subcategory = '{0CCE9226-69AE-11D9-BED3-505054503030}'
$me = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this action in an elevated PowerShell window.'
}

function ConvertFrom-AuditPolicyReport([string]$Csv, [guid]$Target) {
    Add-Type -AssemblyName Microsoft.VisualBasic
    $reader = [IO.StringReader]::new($Csv.TrimStart([char]0xfeff))
    $parser = [Microsoft.VisualBasic.FileIO.TextFieldParser]::new($reader)
    $parser.SetDelimiters(',')
    $parser.HasFieldsEnclosedInQuotes = $true
    $parser.TrimWhiteSpace = $true
    try {
        if ($parser.EndOfData) { throw 'AuditPol CSV is empty.' }
        $headers = $parser.ReadFields()
        $numericColumn = -1
        $inclusionColumn = -1
        for ($i = 0; $i -lt $headers.Length; $i++) {
            switch -Regex ($headers[$i].Trim().TrimStart([char]0xfeff) -replace '[\s_-]', '') {
                '^SettingValue$' { $numericColumn = $i }
                '^(InclusionSetting|AuditSetting|Setting)$' { $inclusionColumn = $i }
            }
        }
        $matching = $null
        while (-not $parser.EndOfData) {
            $fields = $parser.ReadFields()
            foreach ($field in $fields) {
                $parsedGuid = [guid]::Empty
                if ([guid]::TryParse($field.Trim(), [ref]$parsedGuid) -and $parsedGuid -eq $Target) {
                    if ($null -ne $matching) { throw 'AuditPol CSV contains more than one matching subcategory row.' }
                    if ($fields.Length -ne $headers.Length) { throw 'The matching AuditPol CSV row is incomplete.' }
                    $matching = $fields
                    break
                }
            }
        }
        if ($null -eq $matching) { throw "AuditPol CSV did not contain subcategory $Target." }
        $numeric = $null
        if ($numericColumn -ge 0 -and $matching[$numericColumn].Trim() -ne '') {
            $value = $matching[$numericColumn].Trim()
            if ($value -notmatch '^[0-3]$') { throw "Invalid AuditPol setting value: $value" }
            $numeric = [int]$value
        }
        $textValue = $null
        if ($inclusionColumn -ge 0) {
            $labels = @{ 'No Auditing' = 0; 'Success' = 1; 'Failure' = 2; 'Success and Failure' = 3 }
            $label = $matching[$inclusionColumn].Trim() -replace '\s+', ' '
            if ($labels.ContainsKey($label)) { $textValue = $labels[$label] }
        }
        if ($null -ne $numeric -and $null -ne $textValue -and $numeric -ne $textValue) {
            throw 'AuditPol CSV numeric and text settings disagree.'
        }
        if ($null -ne $numeric) { return $numeric }
        return $textValue
    } finally {
        $parser.Dispose()
        $reader.Dispose()
    }
}

function Get-NativeAuditPolicyBits([guid]$Target) {
    # /get /r can omit the numeric column. Read locale-independent flags when
    # its display text cannot be interpreted. Any native failure stops Setup.
    if (-not ('VSoulWfpAuditPolicy' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class VSoulWfpAuditPolicy {
    [StructLayout(LayoutKind.Sequential)]
    struct Policy { public Guid Subcategory; public UInt32 Flags; public Guid Category; }
    [StructLayout(LayoutKind.Sequential)]
    struct TokenPrivilege { public UInt32 Count; public UInt32 LuidLow; public Int32 LuidHigh; public UInt32 Attributes; }
    [DllImport("advapi32.dll", SetLastError=true)]
    [return: MarshalAs(UnmanagedType.U1)]
    static extern bool AuditQuerySystemPolicy(ref Guid subcategory, uint count, out IntPtr policy);
    [DllImport("advapi32.dll")] static extern void AuditFree(IntPtr policy);
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);
    [DllImport("advapi32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool LookupPrivilegeValue(string system, string name, out long luid);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool AdjustTokenPrivileges(IntPtr token, bool disableAll, ref TokenPrivilege update,
        int length, out TokenPrivilege saved, out int returnedLength);

    public static int Read(Guid target) {
        IntPtr token;
        if (!OpenProcessToken(GetCurrentProcess(), 0x28, out token))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            long luid;
            if (!LookupPrivilegeValue(null, "SeSecurityPrivilege", out luid))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            var enable = new TokenPrivilege { Count=1, LuidLow=unchecked((uint)luid),
                LuidHigh=(int)(luid >> 32), Attributes=2 };
            TokenPrivilege saved;
            int length;
            bool changed = AdjustTokenPrivileges(token, false, ref enable, Marshal.SizeOf(typeof(TokenPrivilege)),
                out saved, out length);
            int error = Marshal.GetLastWin32Error();
            if (!changed || error != 0) throw new Win32Exception(error);
            try {
                IntPtr result;
                if (!AuditQuerySystemPolicy(ref target, 1, out result))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                try {
                    var policy = (Policy)Marshal.PtrToStructure(result, typeof(Policy));
                    if (policy.Subcategory != target || (policy.Flags > 4))
                        throw new InvalidOperationException("Unexpected native audit policy result.");
                    return policy.Flags == 4 ? 0 : (int)policy.Flags;
                } finally { AuditFree(result); }
            } finally {
                if (saved.Count != 0) {
                    TokenPrivilege ignored;
                    AdjustTokenPrivileges(token, false, ref saved, Marshal.SizeOf(typeof(TokenPrivilege)),
                        out ignored, out length);
                }
            }
        } finally { CloseHandle(token); }
    }
}
'@
    }
    return [VSoulWfpAuditPolicy]::Read($Target)
}

function Get-AuditPolicyBits {
    $arguments = @('/get', "/subcategory:$subcategory", '/r')
    $PSNativeCommandUseErrorActionPreference = $false
    $ErrorActionPreference = 'Continue'
    $output = @(& auditpol.exe @arguments 2>&1)
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $lines = @($output | ForEach-Object { [string]$_ })
    $capturePath = Join-Path $evidence 'wfp_auditpol_setup_capture.json'
    [ordered]@{ arguments = $arguments; exit_code = $code; output = $lines } |
        ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $capturePath -Encoding utf8
    if ($code -ne 0) { throw "AuditPol /get /r failed with exit $code. Output saved to $capturePath." }
    $bits = ConvertFrom-AuditPolicyReport ($lines -join "`n") ([guid]$subcategory)
    if ($null -eq $bits) { $bits = Get-NativeAuditPolicyBits ([guid]$subcategory) }
    return $bits
}

function Set-ScopedAudit([bool]$Failure, [Nullable[bool]]$Success) {
    $failureValue = if ($Failure) { 'enable' } else { 'disable' }
    $arguments = @('/set', "/subcategory:$subcategory", "/failure:$failureValue")
    if ($null -ne $Success) {
        $successValue = if ($Success) { 'enable' } else { 'disable' }
        $arguments += "/success:$successValue"
    }
    & auditpol.exe @arguments | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "AuditPol could not set the captured audit settings ($LASTEXITCODE)." }
}

function Assert-ScopedRule($Current) {
    if ($null -eq $Current) {
        $Current = Get-NetFirewallRule -Name $rule -PolicyStore ActiveStore
    }
    $application = $current | Get-NetFirewallApplicationFilter
    if ($application.Program -ne $program -or $current.Direction -ne 'Outbound' -or
        $current.Action -ne 'Block' -or $current.Enabled -ne 'True') {
        throw 'The effective firewall rule does not match the dedicated executable.'
    }
}

function Read-SavedState {
    $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($saved.rule -ne $rule -or $saved.program -ne $program -or
        $saved.prior_success_enabled -isnot [bool] -or $saved.prior_failure_enabled -isnot [bool]) {
        throw 'Temporary policy state does not contain a verified original policy for this host.'
    }
    return $saved
}

if ($Action -eq 'Setup') {
    if (-not (Test-Path -LiteralPath $program -PathType Leaf)) { throw 'The dedicated host executable is missing.' }
    if (@(Get-NetFirewallProfile -PolicyStore ActiveStore | Where-Object Enabled -ne 'True').Count -gt 0) {
        throw 'A firewall profile is disabled. This workflow does not change profile settings.'
    }
    $existing = Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $statePath) {
        $null = Read-SavedState
        if ($existing) { Assert-ScopedRule $existing }
    } else {
        if ($existing) { throw 'The reserved rule exists without a saved original audit policy.' }
        $setting = Get-AuditPolicyBits
        if ($null -eq $setting -or $setting -notin 0,1,2,3) {
            throw 'No verified original audit policy. Setup made no changes.'
        }
        $pending = "$statePath.pending"
        [ordered]@{
            program = $program
            rule = $rule
            started_utc = [DateTime]::UtcNow.ToString('o')
            prior_success_enabled = [bool]($setting -band 1)
            prior_failure_enabled = [bool]($setting -band 2)
        } | ConvertTo-Json | Set-Content -LiteralPath $pending -Encoding ascii
        Move-Item -LiteralPath $pending -Destination $statePath
    }
    try {
        if (-not $existing) {
            New-NetFirewallRule -Name $rule -DisplayName $rule -Program $program -Direction Outbound -Action Block -Profile Any -Enabled True | Out-Null
        }
        Set-ScopedAudit $true $null
        Assert-ScopedRule
    } catch {
        Write-Warning 'Setup did not finish. Retry Setup or run Cleanup to restore the original audit policy.'
        throw
    }
    return
}

if ($Action -eq 'Cleanup') {
    $existing = Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $statePath)) {
        if ($existing) { throw 'The reserved rule exists without a saved original audit policy.' }
        return
    }
    $state = Read-SavedState
    if ($existing) {
        Assert-ScopedRule $existing
        $existing | Remove-NetFirewallRule
    }
    Set-ScopedAudit $state.prior_failure_enabled $state.prior_success_enabled
    Move-Item -LiteralPath $statePath -Destination (Join-Path $evidence 'wfp_restored_state.json') -Force
    return
}

$state = Read-SavedState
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
