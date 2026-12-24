# Registers a Windows scheduled task that runs the snapshot job inside WSL
# every few hours. A cron job inside WSL would not fire while WSL is stopped;
# Task Scheduler starts WSL itself, and catches up on a missed run.
#
# Usage (normal PowerShell, no admin needed):
#   powershell -ExecutionPolicy Bypass -File scripts\register_snapshot_task.ps1
# Remove it later with:
#   Unregister-ScheduledTask -TaskName SpendItRight-Snapshot -Confirm:$false

param(
    [string]$Distro = "Ubuntu-24.04",
    [string]$RepoPath = "~/spend-it-right",
    [int]$EveryHours = 6
)

$bashCmd = "cd $RepoPath && ./scripts/run_snapshot.sh"
$action = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d $Distro -- bash -lc `"$bashCmd`""
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Hours $EveryHours) `
    -RepetitionDuration (New-TimeSpan -Days 365)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 2)

Register-ScheduledTask -TaskName "SpendItRight-Snapshot" -Action $action -Trigger $trigger `
    -Settings $settings -Description "Spend It Right: YouTube snapshot every $EveryHours h" -Force

Write-Host "Registered SpendItRight-Snapshot: first run in ~2 minutes, then every $EveryHours hours."
