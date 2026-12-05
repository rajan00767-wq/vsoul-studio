# One-time setup: registers run_watchdog.ps1 as a Windows Scheduled Task
# that fires every 2 minutes. Run this once, manually, as Administrator.
#
#   powershell -ExecutionPolicy Bypass -File install_watchdog.ps1
#
# To remove it later:
#   Unregister-ScheduledTask -TaskName "VSoulStudioWatchdog" -Confirm:$false

$ScriptPath = Join-Path $PSScriptRoot "run_watchdog.ps1"

$Action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-ExecutionPolicy Bypass -NoProfile -File `"$ScriptPath`""
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 2) -RepetitionDuration ([TimeSpan]::MaxValue)
$Settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName "VSoulStudioWatchdog" `
    -Action $Action -Trigger $Trigger -Settings $Settings `
    -RunLevel Highest -User "SYSTEM" -Force

Write-Host "Registered 'VSoulStudioWatchdog' scheduled task (every 2 min, runs as SYSTEM)."
