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
    $env:VSOUL_PUBLIC_RELEASE_ENABLED = '0'
    $env:VSOUL_INTERNAL_PILOT_ENABLED = '0'
    $env:VSOUL_PHASE2E_RECONSTRUCTION_ENABLED = '0'
    $env:VSOUL_PHASE2D_GAZE_ENABLED = '0'
    Set-Location -LiteralPath $c.root
    $scriptPath = Join-Path $c.root 'scripts\verify_qwen_runtime.py'
    $arguments = '"{0}" "{1}"' -f $scriptPath, $Config
    # Windows PowerShell can turn native stderr into a terminating error.
    # Keep stderr as evidence and use the native process exit code.
    $worker = Start-Process -FilePath $c.worker -ArgumentList $arguments -WorkingDirectory $c.root `
        -RedirectStandardOutput (Join-Path $c.evidence 'operator.log') `
        -RedirectStandardError (Join-Path $c.evidence 'operator.stderr.log') `
        -WindowStyle Hidden -Wait -PassThru
    $code = $worker.ExitCode
} catch {
    $_ | Out-File -LiteralPath (Join-Path $c.evidence 'operator.log') -Append
} finally {
    Set-Content -LiteralPath (Join-Path $c.evidence 'operator_exit.txt') -Value $code
}
exit $code
