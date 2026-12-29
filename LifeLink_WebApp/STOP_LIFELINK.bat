@echo off
setlocal
set "LIFELINK_BAT_FILE=%~f0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$t=[System.IO.File]::ReadAllText($env:LIFELINK_BAT_FILE); try { $p=($t -split ('### LIFELINK' + ' POWERSHELL ###'),2); if ($p.Count -ne 2) { throw 'Invalid launcher file' }; Invoke-Expression $p[1]; exit 0 } catch { Write-Host ('STOP ERROR: ' + $_.Exception.Message) -ForegroundColor Red; exit 1 }"
set "LAUNCH_EXIT=%ERRORLEVEL%"
if not "%LAUNCH_EXIT%"=="0" pause
exit /b %LAUNCH_EXIT%
### LIFELINK POWERSHELL ###
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $env:LIFELINK_BAT_FILE
$sessionFile = Join-Path $root '.lifelink-runtime\session.json'
if (-not (Test-Path -LiteralPath $sessionFile)) {
    Write-Host 'No launcher session found. No unrelated processes were touched.' -ForegroundColor Yellow
    return
}
$session = Get-Content -LiteralPath $sessionFile -Raw | ConvertFrom-Json
function Is-OurProcess($entry) {
    try {
        $p = Get-Process -Id ([int]$entry.pid) -ErrorAction Stop
        return ($p.StartTime.ToUniversalTime().Ticks.ToString() -eq [string]$entry.startTicks)
    } catch { return $false }
}
function Descendants-Of([int]$parentId) {
    $all = @(Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId)
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($parentId)
    $seen = @{}
    $result = @()
    while ($queue.Count -gt 0) {
        $parent = [int]$queue.Dequeue()
        foreach ($child in $all) {
            $childId = [int]$child.ProcessId
            if ([int]$child.ParentProcessId -eq $parent -and -not $seen.ContainsKey($childId)) {
                $seen[$childId] = $true
                $result += $childId
                $queue.Enqueue($childId)
            }
        }
    }
    return $result
}
foreach ($entry in @($session.processes) | Sort-Object -Property order -Descending) {
    if (-not (Is-OurProcess $entry)) {
        Write-Host ("Skipped $($entry.name): launcher process already ended.")
        continue
    }
    Write-Host ("Stopping $($entry.name) (PID $($entry.pid)) ...") -ForegroundColor Cyan
    $children = @(Descendants-Of ([int]$entry.pid))
    [array]::Reverse($children)
    foreach ($child in $children) {
        Stop-Process -Id $child -Force -ErrorAction SilentlyContinue
    }
    Stop-Process -Id ([int]$entry.pid) -Force -ErrorAction SilentlyContinue
}
Remove-Item -LiteralPath $sessionFile -Force -ErrorAction SilentlyContinue
Write-Host 'LifeLink launcher processes stopped. Other Python and Node apps were not targeted.' -ForegroundColor Green
