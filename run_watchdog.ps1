# vsoul-studio GPU hang watchdog.
#
# Problem this solves: a CUDA driver wedge or C-extension deadlock inside
# the single GPU worker thread cannot be cancelled from Python -- there is
# no way to force-kill a stuck thread, only an OS process. When that
# happens the queue worker loop parks forever on its one in-flight job and
# every subsequent queued job silently starves, with no crash and no
# existing in-process mechanism able to recover.
#
# This script is invoked on a fixed interval by a Windows Scheduled Task
# (see install_watchdog.ps1). It checks whether logs/heartbeat.json --
# written by job_store.worker_heartbeat(), on every queue-loop iteration
# and every job progress tick -- has gone stale. If so, it kills the
# process named in logs/server.pid and restarts the app.
#
# The app has no code path that knows this script exists: it only ever
# writes the heartbeat/PID files it already writes for its own logging
# purposes. Disabling the watchdog (Unregister-ScheduledTask) requires no
# code change.

$ProjectRoot = "C:\AI\vsoul-studio"
$HeartbeatFile = Join-Path $ProjectRoot "logs\heartbeat.json"
$PidFile = Join-Path $ProjectRoot "logs\server.pid"
$FailCountFile = Join-Path $ProjectRoot "logs\watchdog_restart_count.json"
$WatchdogLogFile = Join-Path $ProjectRoot "logs\watchdog.log"

# 10 min: ~3x the worst known legitimate silent gap (the ~3-minute
# prompt-embedding cache-miss reload in qwen_edit_pipeline.py), and well
# above the existing 5-minute per-job stuck-processing sweep -- that sweep
# usually catches a stuck *job* first and marks it failed while the
# process is still alive to persist the record. This threshold is for
# detecting the *process* itself being wedged, not one slow job.
$StaleSeconds = 600

# After this many restarts within the window below, stop auto-restarting
# and raise a louder, operator-visible alert instead of silently looping.
$MaxConsecutiveRestarts = 3
$RestartWindowSeconds = 1800

function Write-WatchdogLog($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [WATCHDOG] $msg"
    Add-Content -Path $WatchdogLogFile -Value $line
}

if (-not (Test-Path $HeartbeatFile)) {
    Write-WatchdogLog "No heartbeat file yet -- assuming startup in progress or watchdog freshly installed. Skipping this check."
    exit 0
}

$age = (Get-Date) - (Get-Item $HeartbeatFile).LastWriteTime
if ($age.TotalSeconds -le $StaleSeconds) {
    exit 0
}

Write-WatchdogLog "Heartbeat stale by $([int]$age.TotalSeconds)s (threshold ${StaleSeconds}s). Restarting."

$now = Get-Date
$failState = [PSCustomObject]@{ count = 0; windowStart = $now.ToString("o") }
if (Test-Path $FailCountFile) {
    try {
        $loaded = Get-Content $FailCountFile -Raw | ConvertFrom-Json
        $windowStart = [datetime]$loaded.windowStart
        if (($now - $windowStart).TotalSeconds -le $RestartWindowSeconds) {
            $failState = $loaded
        }
    } catch {
        Write-WatchdogLog "Could not parse $FailCountFile ($_) -- treating as a fresh restart window."
    }
}
$failState.count += 1

if ($failState.count -gt $MaxConsecutiveRestarts) {
    Write-WatchdogLog "ALERT: $($failState.count) restarts within ${RestartWindowSeconds}s -- giving up, NOT restarting. Operator must investigate manually."
    try {
        if (-not [System.Diagnostics.EventLog]::SourceExists("VSoulWatchdog")) {
            New-EventLog -LogName Application -Source "VSoulWatchdog"
        }
        Write-EventLog -LogName Application -Source "VSoulWatchdog" -EntryType Error -EventId 1 `
            -Message "vsoul-studio watchdog: $($failState.count) consecutive restarts within ${RestartWindowSeconds}s. Auto-restart disabled. Manual intervention required."
    } catch {
        Write-WatchdogLog "Could not write Windows Event Log alert: $_"
    }
    exit 1
}
$failState | ConvertTo-Json | Set-Content -Path $FailCountFile

if (Test-Path $PidFile) {
    $targetPid = (Get-Content $PidFile -Raw).Trim()
    try {
        $proc = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -like "python*") {
            taskkill /F /PID $targetPid
            Write-WatchdogLog "Killed PID $targetPid."
        } else {
            Write-WatchdogLog "PID file points to PID $targetPid but it is not a running python process -- skipping kill, process may already be gone."
        }
    } catch {
        Write-WatchdogLog "taskkill failed or process already gone: $_"
    }
} else {
    Write-WatchdogLog "No PID file found -- cannot target a specific process, skipping kill step."
}

Remove-Item $HeartbeatFile -ErrorAction SilentlyContinue
Remove-Item $PidFile -ErrorAction SilentlyContinue

Start-Process -FilePath (Join-Path $ProjectRoot ".venv\Scripts\python.exe") `
    -ArgumentList "main.py" `
    -WorkingDirectory $ProjectRoot `
    -WindowStyle Hidden

Write-WatchdogLog "Restart issued."
