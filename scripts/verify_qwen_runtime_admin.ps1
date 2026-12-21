param(
    [string]$Operator = (Get-CimInstance Win32_ComputerSystem).UserName,
    [ValidateRange(1024,65535)][int]$Port = 8093,
    [ValidateRange(1,15)][int]$RedisDatabase = 12,
    [string]$GpuLocalUseReview,
    [guid]$PhotoJobId = [guid]::Empty,
    [guid]$WarmPhotoJobId = [guid]::Empty,
    [ValidateRange(5,240)][int]$PhotoExecutionMinutes = 45,
    [ValidateRange(2,120)][int]$PhotoInactivityMinutes = 15
)
$ErrorActionPreference = 'Stop'
$p = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
if (!$p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Run this script from Administrator PowerShell.' }
if (!$Operator) { throw 'Specify the signed-in desktop account using -Operator DOMAIN\User.' }
$root = Split-Path $PSScriptRoot -Parent
$venvConfig = Join-Path $root '.venv\pyvenv.cfg'
$homeLine = Get-Content -LiteralPath $venvConfig | Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1
if (!$homeLine) { throw 'The workspace Python home is missing.' }
$base = Join-Path (($homeLine -split '=',2)[1].Trim()) 'python.exe'
if (!(Test-Path -LiteralPath $base -PathType Leaf)) { throw 'Workspace Python is unavailable.' }
if (@(Get-NetFirewallProfile -PolicyStore ActiveStore | Where-Object Enabled -ne 'True').Count) { throw 'A firewall profile is disabled.' }
$edge = Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'
$photo = $PhotoJobId -ne [guid]::Empty
$warmPhoto = $WarmPhotoJobId -ne [guid]::Empty
if ($warmPhoto -and (!$photo -or $PhotoJobId -eq $WarmPhotoJobId)) { throw 'Supply distinct cold and warm photographic job IDs.' }
if ($photo -and $GpuLocalUseReview) { throw 'Select one runtime operation.' }
$redisExecutable = if ($photo) { (Get-Command redis-server.exe -ErrorAction Stop).Source }
if ($GpuLocalUseReview) {
    $GpuLocalUseReview = (Resolve-Path -LiteralPath $GpuLocalUseReview).Path
} elseif (!$photo -and !(Test-Path -LiteralPath $edge -PathType Leaf)) {
    throw 'Microsoft Edge is unavailable.'
}
$tag = 'VSoulQualification-' + [guid]::NewGuid().ToString('N')
$run = Join-Path $root "scratch\runtime_verification\$tag"
$hostDir = Join-Path $run 'Scripts'
$browserDir = Join-Path $run 'Edge'
$evidence = Join-Path $run 'evidence'
$lib = Join-Path $run 'Lib'
New-Item -ItemType Directory -Path $hostDir,$browserDir,$evidence,$lib | Out-Null
$worker = Join-Path $hostDir 'vsoul-qualification-python.exe'
$browser = Join-Path $browserDir 'msedge.exe'
Copy-Item -LiteralPath $base -Destination $worker
Copy-Item -LiteralPath (Join-Path $root '.venv\pyvenv.cfg') -Destination (Join-Path $run 'pyvenv.cfg')
New-Item -ItemType Junction -Path (Join-Path $lib 'site-packages') -Target (Join-Path $root '.venv\Lib\site-packages') | Out-Null
$programs = @($worker)
if (!$GpuLocalUseReview -and !$photo) {
    & robocopy.exe (Split-Path $edge -Parent) $browserDir /E /R:0 /W:0 /NFL /NDL /NJH /NJS /NP
    if ($LASTEXITCODE -ge 8) { throw "Edge staging failed ($LASTEXITCODE)." }
    if ((Get-FileHash -LiteralPath $edge).Hash -ne (Get-FileHash -LiteralPath $browser).Hash) { throw 'Edge copy hash mismatch.' }
    $programs += $browser
}
$config = Join-Path $run 'request.json'
[ordered]@{root=$root; base=(Split-Path $base -Parent); worker=$worker; browser=$browser
    evidence=$evidence; port=$Port; redis_database=$RedisDatabase; operator=$Operator; gpu_local_use_review=$GpuLocalUseReview
    photo_job_id=$(if ($photo) { $PhotoJobId.ToString() })
    warm_photo_job_id=$(if ($warmPhoto) { $WarmPhotoJobId.ToString() }); redis_executable=$redisExecutable} |
    ConvertTo-Json | Set-Content -LiteralPath $config -Encoding UTF8
$rules = @()
$registered = $false
$ruleStart = Get-Date
try {
    foreach ($program in $programs) {
        $name = "$tag-$([IO.Path]::GetFileNameWithoutExtension($program))"
        $rules += $name
        New-NetFirewallRule -Name $name -DisplayName $name -Direction Outbound -Action Block -Profile Any -Program $program -RemoteAddress @(
            '0.0.0.0-126.255.255.255','128.0.0.0-255.255.255.255','::2-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff'
        ) | Out-Null
        $active = Get-NetFirewallRule -Name $name -PolicyStore ActiveStore
        if ($active.Action -ne 'Block' -or $active.Enabled -ne 'True' -or
            ($active | Get-NetFirewallApplicationFilter).Program -ne $program) { throw "Rule inactive for $program." }
    }
    $rules | ForEach-Object {
        $r = Get-NetFirewallRule -Name $_ -PolicyStore ActiveStore
        [ordered]@{name=$_;program=($r | Get-NetFirewallApplicationFilter).Program
            remote_addresses=@(($r | Get-NetFirewallAddressFilter).RemoteAddress)}
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidence 'firewall_rules.json') -Encoding UTF8
    $launch = Join-Path $PSScriptRoot 'verify_qwen_runtime_operator.ps1'
    $action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument ('-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "{0}" -Config "{1}"' -f $launch,$config)
    $taskPrincipal = New-ScheduledTaskPrincipal -UserId $Operator -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $tag -Action $action -Principal $taskPrincipal | Out-Null
    $registered = $true
    Start-ScheduledTask -TaskName $tag
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $limit = if ($photo) { $PhotoExecutionMinutes } else { 10 }
    $exitFile = Join-Path $evidence 'operator_exit.txt'
    $seenRunning = $false
    if ($photo) {
        $job = Join-Path $root "scratch/uniform_qualification/$PhotoJobId"
        $terminal = Join-Path $job 'terminal_receipt.json'
        $signals = @((Join-Path $job 'stages.jsonl'), $terminal,
            (Join-Path $evidence 'operator.log'), (Join-Path $evidence 'photographic_execution.json'))
        if ($warmPhoto) {
            $warmJob = Join-Path $root "scratch/uniform_qualification/$WarmPhotoJobId"
            $signals += @((Join-Path $warmJob 'stages.jsonl'), (Join-Path $warmJob 'terminal_receipt.json'))
        }
        $lastProgress = [DateTime]::UtcNow
    }
    while (!(Test-Path -LiteralPath $exitFile)) {
        $state = (Get-ScheduledTask -TaskName $tag).State
        if ($state -eq 'Running') { $seenRunning = $true }
        $reason = $null
        if ($timer.Elapsed.TotalMinutes -ge $limit) { $reason = 'execution_limit' }
        if ($photo) {
            foreach ($path in $signals) {
                $signal = Get-Item -LiteralPath $path -ErrorAction SilentlyContinue
                if ($signal -and $signal.LastWriteTimeUtc -gt $lastProgress) {
                    $lastProgress = $signal.LastWriteTimeUtc
                }
            }
            if (!$reason -and ([DateTime]::UtcNow - $lastProgress).TotalMinutes -ge $PhotoInactivityMinutes) {
                $reason = 'progress_inactivity_limit'
            }
        }
        if (!$reason -and $seenRunning -and $state -ne 'Running') {
            $reason = 'operator_exited_without_receipt'
        }
        if ($reason) {
            if (Test-Path -LiteralPath $exitFile) { break }
            [ordered]@{reason=$reason; elapsed_seconds=$timer.Elapsed.TotalSeconds;
                terminal_receipt_present=($photo -and (Test-Path -LiteralPath $terminal));
                scheduled_task_state=[string]$state} |
                ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'operator_watchdog.json') -Encoding UTF8
            throw "Operator verification stopped ($reason). Inspect $evidence."
        }
        Start-Sleep -Seconds 2
    }
    if ((Get-Content -LiteralPath $exitFile -Raw).Trim() -ne '0') { throw "Operator verification failed. Inspect $evidence." }
    Write-Host "Evidence: $evidence"
} finally {
    try {
        if ($GpuLocalUseReview -or $photo) {
            try {
                $scopedEvents = @(Get-WinEvent -FilterHashtable @{LogName='Security';Id=5157;StartTime=$ruleStart} -ErrorAction Stop |
                    Where-Object { $_.Message -match [regex]::Escape($tag) } |
                    Select-Object TimeCreated,Id,RecordId,Message)
                [ordered]@{status='queried';events=$scopedEvents} |
                    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidence 'wfp_block_events.json') -Encoding UTF8
            } catch {
                [ordered]@{status='unavailable_or_no_matching_events';detail=$_.Exception.Message} |
                    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'wfp_block_events.json') -Encoding UTF8
            }
        }
        if ($registered) {
            Stop-ScheduledTask -TaskName $tag -ErrorAction SilentlyContinue
            Unregister-ScheduledTask -TaskName $tag -Confirm:$false -ErrorAction SilentlyContinue
        }
        Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -in $programs } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        if ($photo) {
            Get-CimInstance Win32_Process -Filter "Name='redis-server.exe'" |
                Where-Object { $_.ExecutablePath -eq $redisExecutable -and $_.CommandLine -like "*$evidence*" } |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        }
    } finally {
        foreach ($name in $rules) { Remove-NetFirewallRule -Name $name -ErrorAction SilentlyContinue }
        $remaining = @($rules | Where-Object { Get-NetFirewallRule -Name $_ -PolicyStore ActiveStore -ErrorAction SilentlyContinue })
        [ordered]@{ remaining_rules=$remaining; parent_environment_changed=$false; audit_policy_changed=$false } |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'cleanup.json') -Encoding UTF8
        if ($remaining.Count) { throw "Temporary rules remain active: $($remaining -join ', ')" }
    }
}
