param([Parameter(Mandatory)][string]$Config)
$ErrorActionPreference = 'Stop'
$c = Get-Content -Raw -LiteralPath $Config | ConvertFrom-Json
$code = 1
try {
    $p = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if ($p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'The application must run with a limited token.' }
    $env:PATH = $c.base + [IO.Path]::PathSeparator + $env:PATH
    $env:PYTHONPATH = $c.root
    $env:PYTHONNOUSERSITE = '1'
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:VSOUL_LIVE_ONLY = '0'
    $env:VSOUL_PHASE2E_RECONSTRUCTION_ENABLED = '0'
    $env:VSOUL_PHASE2D_GAZE_ENABLED = '0'
    Set-Location -LiteralPath $c.root
    & $c.worker (Join-Path $c.root 'scripts\verify_qwen_runtime.py') $Config *> (Join-Path $c.evidence 'operator.log')
    $code = $LASTEXITCODE
} catch {
    $_ | Out-File -LiteralPath (Join-Path $c.evidence 'operator.log') -Append
} finally {
    Set-Content -LiteralPath (Join-Path $c.evidence 'operator_exit.txt') -Value $code
}
exit $code
