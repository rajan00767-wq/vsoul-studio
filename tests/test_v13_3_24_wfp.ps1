$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$script = Join-Path (Split-Path $PSScriptRoot -Parent) 'scripts/v13_3_24_wfp.ps1'
$ast = [System.Management.Automation.Language.Parser]::ParseFile($script, [ref]$tokens, [ref]$errors)
if ($errors) { throw ($errors | Out-String) }
foreach ($node in $ast.EndBlock.Statements) {
    if ($node -is [System.Management.Automation.Language.FunctionDefinitionAst]) {
        . ([scriptblock]::Create($node.Extent.Text))
    }
}
$setup = [scriptblock]::Create(($ast.EndBlock.Statements |
    Where-Object { $_.Extent.Text.StartsWith('if ($Action -eq ''Setup'')') }).Extent.Text)
$cleanup = [scriptblock]::Create(($ast.EndBlock.Statements |
    Where-Object { $_.Extent.Text.StartsWith('if ($Action -eq ''Cleanup'')') }).Extent.Text)

function Assert-Equal($Actual, $Expected) {
    if ($Actual -cne $Expected -or (($null -eq $Actual) -ne ($null -eq $Expected))) {
        throw "Expected [$Expected], got [$Actual]."
    }
}
function Assert-Throws([scriptblock]$Code, [string]$Message) {
    try { & $Code } catch {
        if ($_.Exception.Message -like "*$Message*") { return }
        throw
    }
    throw "Expected an error containing [$Message]."
}

$subcategory = '{0CCE9226-69AE-11D9-BED3-505054503030}'
$target = [guid]$subcategory
$header = 'Machine Name,Policy Target,Subcategory,Subcategory GUID,Inclusion Setting,Exclusion Setting'
$expectedFlags = @('No Auditing','Success','Failure','Success and Failure')
for ($bits = 0; $bits -lt $expectedFlags.Length; $bits++) {
    $row = 'host,System,"Filtering Platform, Connection"," {0} "," {1} ",' -f $subcategory, $expectedFlags[$bits]
    Assert-Equal (ConvertFrom-AuditPolicyReport (@(([string][char]0xfeff + $header),$row) -join "`n") $target) $bits
    $wideHeader = '  Setting_Value , Machine , Subcategory-ID , LocalizedSetting '
    $wideRow = ' {0},test,{1},unrecognized display label' -f $bits,$subcategory.ToLowerInvariant()
    Assert-Equal (ConvertFrom-AuditPolicyReport (@($wideHeader,$wideRow) -join "`n") $target) $bits
}
$localized = "Ordinateur,Cible,Sous-catégorie,Identifiant,Paramètre,Exclusion`nposte,Système,Connexion,$subcategory,Échec,"
Assert-Equal (ConvertFrom-AuditPolicyReport $localized $target) $null
Assert-Throws { ConvertFrom-AuditPolicyReport "$header`nhost,System,other,{00000000-0000-0000-0000-000000000001},Failure," $target } 'did not contain subcategory'
Assert-Throws { ConvertFrom-AuditPolicyReport "$header,Setting Value`nhost,System,other,$subcategory,Failure,,1" $target } 'settings disagree'
Assert-Throws { ConvertFrom-AuditPolicyReport "$header,Setting Value`nhost,System,other,$subcategory,Failure,,8" $target } 'Invalid AuditPol setting value'
Assert-Throws { ConvertFrom-AuditPolicyReport "$header`nhost,System,other,$subcategory,Failure,`nhost,System,other,$subcategory,Failure," $target } 'more than one'

$evidence = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $evidence | Out-Null
try {
    function auditpol.exe {
        if ($args[0] -eq '/get') {
            Assert-Equal ($args -join ' ') "/get /subcategory:$subcategory /r"
            $global:LASTEXITCODE = $script:nativeExit
            return $localized
        }
        $script:lastSet = $args -join ' '
        $global:LASTEXITCODE = if ($script:failSet) { 5 } else { 0 }
    }
    function Get-NativeAuditPolicyBits([guid]$Target) {
        Assert-Equal $Target $target
        return $script:nativeBits
    }
    $nativeExit = 0
    foreach ($bits in 0..3) {
        $nativeBits = $bits
        Assert-Equal (Get-AuditPolicyBits) $bits
        $savedFailure = [bool]($bits -band 2)
        $savedSuccess = [bool]($bits -band 1)
        Set-ScopedAudit $true $null
        Assert-Equal $lastSet "/set /subcategory:$subcategory /failure:enable"
        Set-ScopedAudit $savedFailure $savedSuccess
        $expectedFailure = if ($savedFailure) { 'enable' } else { 'disable' }
        $expectedSuccess = if ($savedSuccess) { 'enable' } else { 'disable' }
        Assert-Equal $lastSet "/set /subcategory:$subcategory /failure:$expectedFailure /success:$expectedSuccess"
    }
    $nativeExit = 1314
    Assert-Throws { Get-AuditPolicyBits } 'exit 1314'
    $capture = Get-Content (Join-Path $evidence 'wfp_auditpol_setup_capture.json') -Raw | ConvertFrom-Json
    Assert-Equal $capture.exit_code 1314
    Assert-Equal $capture.output[0] $localized

    $nativeExit = 0
    $statePath = Join-Path $evidence 'wfp_temporary_state.json'
    $restoredPath = Join-Path $evidence 'wfp_restored_state.json'
    $program = Join-Path $evidence 'dedicated-host.exe'
    Set-Content -LiteralPath $program -Value 'test fixture'
    $rule = 'test-scoped-wfp'
    $ruleCreations = 0
    $ruleRemovals = 0
    function Get-NetFirewallProfile { [pscustomobject]@{ Enabled = 'True' } }
    function Get-NetFirewallRule { return $script:mockRule }
    function Get-NetFirewallApplicationFilter {
        process { [pscustomobject]@{ Program = $program } }
    }
    function New-NetFirewallRule {
        $script:ruleCreations++
        $script:mockRule = [pscustomobject]@{ Direction='Outbound'; Action='Block'; Enabled='True' }
    }
    function Remove-NetFirewallRule {
        process { $script:ruleRemovals++; $script:mockRule = $null }
    }
    $nativeBits = 1
    $Action = 'Setup'
    $failSet = $true
    Assert-Throws { & $setup } 'could not set the captured audit settings'
    Assert-Equal (Test-Path -LiteralPath $statePath) $true
    Assert-Equal $ruleCreations 1
    $failSet = $false
    $nativeBits = 3
    & $setup
    Assert-Equal $ruleCreations 1
    Assert-Equal (Read-SavedState).prior_failure_enabled $false
    Assert-Equal (Read-SavedState).prior_success_enabled $true
    $Action = 'Cleanup'
    $failSet = $true
    Assert-Throws { & $cleanup } 'could not set the captured audit settings'
    Assert-Equal $ruleRemovals 1
    Assert-Equal (Test-Path -LiteralPath $statePath) $true
    $failSet = $false
    & $cleanup
    & $cleanup
    Assert-Equal $ruleRemovals 1
    Assert-Equal (Test-Path -LiteralPath $statePath) $false
    Assert-Equal $lastSet "/set /subcategory:$subcategory /failure:disable /success:enable"
} finally {
    foreach ($name in ('wfp_auditpol_setup_capture.json','wfp_restored_state.json','wfp_temporary_state.json','dedicated-host.exe')) {
        Remove-Item -LiteralPath (Join-Path $evidence $name) -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $evidence
}
Write-Output 'Passed all four audit settings, localization, malformed CSV, command capture and retry tests.'
