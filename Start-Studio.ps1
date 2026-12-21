# Local Windows desktop only. Run from a provisioned checkout with .venv and
# the pinned assets in local.json, including both local DeLight adapters.
# The sibling clearance/site, rc3/addon and rc2_full/broker directories
# provide the offline Python packages, add-ons and verified Valkey runtime.
# Weights, runtime binaries and user data are provisioned separately.
$ErrorActionPreference = 'Stop'
$uri = 'http://127.0.0.1:8715'
$dir = $PSScriptRoot
function Test-VSoulDesktopReady {
    try {
        $reply = Invoke-RestMethod -Uri "$uri/health" -TimeoutSec 2
        return ($reply.ready -and $reply.local -and !$reply.public -and !$reply.private_review -and $reply.studio_delight -eq 0.5 -and $reply.enhance_delight -eq 0.75)
    } catch { return $false }
}
if (!(Test-VSoulDesktopReady)) {
    if (Get-NetTCPConnection -State Listen -LocalPort 8715 -ErrorAction SilentlyContinue) { throw 'Port 8715 is already in use.' }
    $worker = Start-Process -FilePath (Join-Path $dir '.venv/Scripts/python.exe') -ArgumentList '-I','-S','-B','-u','desk.py' -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput "$dir/desktop.log" -RedirectStandardError "$dir/desktop.err" -PassThru
    for ($i=0; $i -lt 100; $i++) {
        Start-Sleep -Seconds 3
        if ($worker.HasExited) { throw "Studio stopped. Check $dir/desktop.err" }
        if (Test-VSoulDesktopReady) { break }
    }
}
if (!(Test-VSoulDesktopReady)) { throw 'Studio is still starting. Check desktop.err.' }
Start-Process -FilePath $uri
