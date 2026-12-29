@echo off
setlocal
set "LIFELINK_BAT_FILE=%~f0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$t=[System.IO.File]::ReadAllText($env:LIFELINK_BAT_FILE); try { $p=($t -split ('### LIFELINK' + ' POWERSHELL ###'),2); if ($p.Count -ne 2) { throw 'Invalid launcher file' }; Invoke-Expression $p[1]; exit 0 } catch { Write-Host ('START ERROR: ' + $_.Exception.Message) -ForegroundColor Red; exit 1 }"
set "LAUNCH_EXIT=%ERRORLEVEL%"
if not "%LAUNCH_EXIT%"=="0" pause
exit /b %LAUNCH_EXIT%
### LIFELINK POWERSHELL ###
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $env:LIFELINK_BAT_FILE
$backend = Join-Path $root 'backend'
$web = Join-Path $root 'web'
$runtimeDir = Join-Path $root '.lifelink-runtime'
$sessionFile = Join-Path $runtimeDir 'session.json'

function Is-OurProcess($entry) {
    try {
        $p = Get-Process -Id ([int]$entry.pid) -ErrorAction Stop
        return ($p.StartTime.ToUniversalTime().Ticks.ToString() -eq [string]$entry.startTicks)
    } catch { return $false }
}
function Port-Is-Open([int]$port) {
    $socket = New-Object System.Net.Sockets.TcpClient
    try {
        $socket.Connect('127.0.0.1', $port)
        return $true
    } catch { return $false }
    finally { $socket.Close() }
}
function Descendants-Of([int]$parentId) {
    $all = @(Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId)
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
function Stop-Recorded($records) {
    foreach ($entry in @($records) | Sort-Object -Property order -Descending) {
        if (-not (Is-OurProcess $entry)) { continue }
        $children = @(Descendants-Of ([int]$entry.pid))
        [array]::Reverse($children)
        foreach ($child in $children) {
            Stop-Process -Id $child -Force -ErrorAction SilentlyContinue
        }
        Stop-Process -Id ([int]$entry.pid) -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $backend 'server.py'))) { throw 'Put both BAT files inside LifeLink_WebApp next to backend and web.' }
if (-not (Test-Path -LiteralPath (Join-Path $backend 'bridge.py'))) { throw 'Missing backend\bridge.py' }
if (-not (Test-Path -LiteralPath (Join-Path $web 'package.json'))) { throw 'Missing web\package.json' }

if (Test-Path -LiteralPath $sessionFile) {
    try {
        $previous = Get-Content -LiteralPath $sessionFile -Raw | ConvertFrom-Json
        $active = @($previous.processes | Where-Object { Is-OurProcess $_ })
        if ($active.Count -gt 0) {
            Write-Host 'LifeLink is already running. Use STOP_LIFELINK.bat before a new start.' -ForegroundColor Yellow
            Start-Process 'http://localhost:8443/'
            return
        }
    } catch {
        Write-Host 'Old session record is unreadable; checking listening ports next.' -ForegroundColor Yellow
    }
    Remove-Item -LiteralPath $sessionFile -Force -ErrorAction SilentlyContinue
}

# Check ports first, before installing anything.
foreach ($port in @(5050,8000,8443)) {
    if (Port-Is-Open $port) {
        throw ("Port $port is already in use. Close the previous LifeLink instance first; nothing was stopped automatically.")
    }
}

# The original source expects these external camera scripts. Python packages can
# be installed automatically, but missing PROJECT SOURCE scripts cannot be.
$visionDir = if ($env:LIFELINK_VISION_DIR) { $env:LIFELINK_VISION_DIR } else { Join-Path (Split-Path -Parent $root) 'LifeLink_MediaPipe_Test' }
$visionDir = [System.IO.Path]::GetFullPath($visionDir)
$bleDir = $visionDir
$env:LIFELINK_VISION_DIR = $visionDir
$missingScripts = @()
foreach ($required in @('vision\automatic_runtime.py','vision\multimodal_recognition_v3.py','vision\profiles.json','vision\profiles\demo_multimodal.json')) {
    $candidate = Join-Path $root $required
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { $missingScripts += $candidate }
}
$weights = if ($env:LIFELINK_YOLO_WEIGHTS) { $env:LIFELINK_YOLO_WEIGHTS } else { Join-Path $visionDir 'yolo26n.pt' }
if (-not (Test-Path -LiteralPath $weights -PathType Leaf)) { $missingScripts += $weights }
$bleScript = Join-Path $bleDir 'bluetooth_monitor.py'
if (-not (Test-Path -LiteralPath $bleScript -PathType Leaf)) { $missingScripts += $bleScript }
if ($missingScripts.Count -gt 0) {
    Write-Host 'Missing required automatic engine, weights or original Bluetooth script:' -ForegroundColor Red
    $missingScripts | ForEach-Object { Write-Host ('  - ' + $_) }
    throw 'Restore missing files from this package or the existing vision folder.'
}

# Python launcher discovery, with 3.12 preferred for mediapipe 0.10.21.
$baseExe = $null
$baseArgs = @()
$py = Get-Command 'py.exe' -ErrorAction SilentlyContinue
if ($py) {
    $oldPref = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { & $py.Source -3.12 -c 'import sys' 2>$null | Out-Null; $baseOk = ($LASTEXITCODE -eq 0) } finally { $ErrorActionPreference = $oldPref }
    if ($baseOk) { $baseExe = $py.Source; $baseArgs = @('-3.12') }
}
if (-not $baseExe) {
    $pyCmd = Get-Command 'python.exe' -ErrorAction SilentlyContinue
    if ($pyCmd) {
        $oldPref = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        try { & $pyCmd.Source -c 'import sys' 2>$null | Out-Null; $baseOk = ($LASTEXITCODE -eq 0) } finally { $ErrorActionPreference = $oldPref }
        if ($baseOk) { $baseExe = $pyCmd.Source; $baseArgs = @() }
    }
}
if (-not $baseExe -and $py) {
    $oldPref = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { & $py.Source -3 -c 'import sys' 2>$null | Out-Null; $baseOk = ($LASTEXITCODE -eq 0) } finally { $ErrorActionPreference = $oldPref }
    if ($baseOk) { $baseExe = $py.Source; $baseArgs = @('-3') }
}
if (-not $baseExe) { throw 'Python not found. Install Python 3.12 with pip, then run START again.' }

function Ensure-Venv([string]$pythonExe, [string]$label) {
    if (Test-Path -LiteralPath $pythonExe -PathType Leaf) { return }
    $folder = Split-Path -Parent (Split-Path -Parent $pythonExe)
    # Layout: <folder>\\.venv\\Scripts\\python.exe
    Write-Host ("Creating $label Python virtual environment at $folder ...") -ForegroundColor Cyan
    & $baseExe @baseArgs -m venv $folder
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
        throw "Could not create $label Python virtual environment at $folder"
    }
}
function Test-Imports([string]$exe, [string]$check) {
    # Missing imports are expected on first launch. Avoid turning their stderr
    # into a terminating PowerShell error while checking.
    $oldPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe -c $check 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally { $ErrorActionPreference = $oldPref }
}
function Ensure-Packages([string]$exe, [string]$check, [string[]]$packages, [string]$label) {
    if (Test-Imports $exe $check) {
        Write-Host ("$label packages OK") -ForegroundColor Green
        return
    }
    Write-Host ("Installing missing $label libraries (internet required on first setup) ...") -ForegroundColor Yellow
    & $exe -m pip install --disable-pip-version-check @packages
    if ($LASTEXITCODE -ne 0) { throw "Package installation failed for $label. Check the pip errors above." }
    if (-not (Test-Imports $exe $check)) {
        throw "$label packages are still not importable. Check Python version and package compatibility."
    }
    Write-Host ("$label packages installed") -ForegroundColor Green
}

# Backend Python dependencies: create a project-local venv if none existed.
$backendCandidates = @(
    (Join-Path $root '.venv\Scripts\python.exe'),
    (Join-Path $backend '.venv\Scripts\python.exe')
)
$pythonPath = $backendCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $pythonPath) {
    $pythonPath = Join-Path $root '.venv\Scripts\python.exe'
    Ensure-Venv $pythonPath 'Backend'
}
# Uvicorn without its optional WebSocket implementation accepts normal HTTP,
# but browser WebSocket upgrades may be handled as GET requests and return 404.
# Keep the backend source untouched; ensure that the actual launcher venv can
# handle /ws/{role}/{room} before starting the bridge.
Ensure-Packages $pythonPath 'import fastapi; import uvicorn; import websockets' @('-r', (Join-Path $backend 'requirements.txt'), 'websockets>=12,<16') 'Backend/WebSocket'

# Keep the original vision-directory paths and existing environments. Create
# virtual environments ONLY when they are missing, then install missing imports.
$handPy = Join-Path $visionDir '.venv\Scripts\python.exe'
$yoloPy = Join-Path $visionDir '.venv_yolo\Scripts\python.exe'
Ensure-Venv $handPy 'MediaPipe / Bluetooth'
Ensure-Packages $handPy 'import cv2; import mediapipe; import dollarpy; import bleak' @('mediapipe==0.10.21','dollarpy','opencv-contrib-python','bleak') 'Hand/Bluetooth'
Ensure-Venv $yoloPy 'YOLO / Camera Controller'
Ensure-Packages $yoloPy 'import cv2; import mediapipe; import ultralytics; import lap' @('ultralytics','mediapipe==0.10.21','lap>=0.5.12') 'YOLO/Camera Controller'

if ($visionDir -ne $bleDir) {
    $blePy = Join-Path $bleDir '.venv\Scripts\python.exe'
    Ensure-Venv $blePy 'Original Bluetooth monitor'
    Ensure-Packages $blePy 'import bleak' @('bleak') 'Original Bluetooth monitor'
}

# React dependencies: prefer reproducible npm ci, using the committed lockfile.
if (-not (Get-Command 'npm.cmd' -ErrorAction SilentlyContinue)) {
    throw 'npm.cmd not found. Install Node.js (LTS) and run START again.'
}
$viteExe = Join-Path $web 'node_modules\.bin\vite.cmd'
if (-not (Test-Path -LiteralPath $viteExe -PathType Leaf)) {
    Write-Host 'Installing React/Vite dependencies (npm) ...' -ForegroundColor Yellow
    Push-Location $web
    try {
        if (Test-Path -LiteralPath (Join-Path $web 'package-lock.json')) {
            & npm.cmd ci --no-audit --no-fund
        } else {
            & npm.cmd install --no-audit --no-fund --package-lock=false
        }
        if ($LASTEXITCODE -ne 0) { throw 'npm installation failed. See the errors above.' }
    } finally { Pop-Location }
    if (-not (Test-Path -LiteralPath $viteExe -PathType Leaf)) {
        throw 'npm finished but Vite is still missing in web\\node_modules.'
    }
    Write-Host 'Frontend libraries installed' -ForegroundColor Green
} else {
    Write-Host 'Frontend libraries OK' -ForegroundColor Green
}

New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null
$records = @()
$step = 0
function Write-Session {
    $state = @{ created = (Get-Date).ToUniversalTime().ToString('o'); root = $root; processes = @($script:records) }
    $state | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $sessionFile -Encoding UTF8
}
function Launch-Component($name,$exe,$arguments,$workingDir,$port) {
    $outFile = Join-Path $runtimeDir ($name + '.out.log')
    $errFile = Join-Path $runtimeDir ($name + '.err.log')
    Write-Host ("Starting $name ...") -ForegroundColor Cyan
    $p = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $workingDir -PassThru -WindowStyle Hidden -RedirectStandardOutput $outFile -RedirectStandardError $errFile
    $script:step++
    $script:records += @{ name = $name; pid = [int]$p.Id; startTicks = $p.StartTime.ToUniversalTime().Ticks.ToString(); order = $script:step }
    Write-Session
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline) {
        if (Port-Is-Open $port) {
            Write-Host ("  $name READY on port $port (PID $($p.Id))") -ForegroundColor Green
            return
        }
        if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) {
            throw ("$name exited. Check $outFile and $errFile")
        }
        Start-Sleep -Milliseconds 500
    }
    throw ("$name did not open port $port. Check $outFile and $errFile")
}

# AR is optional: it waits for the private hotspot without blocking the
# WebApp. Register the process in the SAME session so the existing STOP
# launcher shuts it down with the other LifeLink components.
function Launch-OptionalAR {
    $scriptPath = Join-Path $backend 'start_ar_api.py'
    $apiPath = Join-Path $backend 'ar_api.py'
    if (-not (Test-Path -LiteralPath $scriptPath -PathType Leaf) -or -not (Test-Path -LiteralPath $apiPath -PathType Leaf)) {
        Write-Host 'AR not installed; the WebApp will continue normally.' -ForegroundColor Yellow
        return
    }
    $outFile = Join-Path $runtimeDir 'ar.out.log'
    $errFile = Join-Path $runtimeDir 'ar.err.log'
    $p = $null
    try {
        $p = Start-Process -FilePath $pythonPath -ArgumentList @('-u','start_ar_api.py','--managed') -WorkingDirectory $backend -PassThru -WindowStyle Hidden -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        $script:step++
        $script:records += @{ name = 'ar'; pid = [int]$p.Id; startTicks = $p.StartTime.ToUniversalTime().Ticks.ToString(); order = $script:step }
        Write-Session
        Write-Host 'AR auto-start enabled. Waiting for the private Windows hotspot if needed.' -ForegroundColor Green
        Write-Host '  Phone health: http://192.168.137.1:8010/health'
        Write-Host ('  AR log: ' + $outFile)
    } catch {
        # If registration fails, do not leave an unrecorded service running.
        if ($null -ne $p) {
            try {
                if (-not $p.HasExited) {
                    $children = @(Descendants-Of ([int]$p.Id))
                    [array]::Reverse($children)
                    foreach ($child in $children) {
                        Stop-Process -Id $child -Force -ErrorAction SilentlyContinue
                    }
                    Stop-Process -InputObject $p -Force -ErrorAction SilentlyContinue
                }
            } catch {}
            $script:records = @($script:records | Where-Object { $_.pid -ne $p.Id })
            try { Write-Session } catch {}
        }
        Write-Host ('AR auto-start unavailable; WebApp remains running. ' + $_.Exception.Message) -ForegroundColor Yellow
    }
}

try {
    Launch-Component 'tcp' $pythonPath @('-u','server.py') $backend 5050
    Launch-Component 'bridge' $pythonPath @('-u','-m','uvicorn','bridge:app','--host','127.0.0.1','--port','8000') $backend 8000
    Launch-Component 'web' 'cmd.exe' '/d /s /c "npm.cmd run dev"' $web 8443
    Launch-OptionalAR
    Write-Host 'LifeLink started. Automatic camera and Bluetooth are managed by the bridge.' -ForegroundColor Green
    Write-Host ('Log folder: ' + $runtimeDir)
    Start-Process 'http://localhost:8443/'
} catch {
    Write-Host ('Start failed: ' + $_.Exception.Message) -ForegroundColor Red
    Stop-Recorded $records
    Remove-Item -LiteralPath $sessionFile -Force -ErrorAction SilentlyContinue
    throw
}
