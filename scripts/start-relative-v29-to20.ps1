param(
  [string]$Deadline = "2026-09-04T20:00:00+08:00",
  [int]$Port = 5184
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runDirectory = Join-Path $root "alphazero\runs\relative-baseline-v29-gpu-warmup-to20-20260904"
$launcherStatusPath = Join-Path $runDirectory "launcher_status.json"
$runStatusPath = Join-Path $runDirectory "run_status.json"
$deadlineStatusPath = Join-Path $runDirectory "deadline_status.json"
$deadlineValue = [DateTimeOffset]::Parse($Deadline)

function Write-LauncherStatus {
  param([hashtable]$Payload)
  $Payload.updatedAt = [DateTimeOffset]::Now.ToString("o")
  $Payload | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $launcherStatusPath -Encoding UTF8
}

if ([DateTimeOffset]::Now -ge $deadlineValue) { throw "Deadline has already passed." }
if (Test-Path -LiteralPath $runDirectory) { throw "Run directory already exists: $runDirectory" }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Training port is busy: $Port" }
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $root "alphazero\live_evolution_model.json") -Destination (Join-Path $runDirectory "live_evolution_model.before.json")

$env:PORT = [string]$Port
$env:NODE_OPTIONS = "--max-old-space-size=1536"
$server = Start-Process -FilePath (Get-Command node -ErrorAction Stop).Source -ArgumentList "server.js" -WorkingDirectory $root -RedirectStandardOutput (Join-Path $runDirectory "server.stdout.log") -RedirectStandardError (Join-Path $runDirectory "server.stderr.log") -PassThru -WindowStyle Hidden
$endpoint = "http://127.0.0.1:$Port/api/evolution-background"
for ($attempt = 0; $attempt -lt 45; $attempt += 1) {
  try { Invoke-RestMethod -Uri $endpoint -Method Get -TimeoutSec 3 | Out-Null; break } catch { Start-Sleep -Seconds 1 }
}
try { Invoke-RestMethod -Uri $endpoint -Method Get -TimeoutSec 3 | Out-Null } catch { throw "Training service did not become ready: $($_.Exception.Message)" }

$startBody = @{
  cmd = "start"
  parallelGames = 6
  steps = 3
  tuningGames = 64
  tuningWarmupSteps = 8
  tuningMaxPlies = 72
  rematchGames = 32
  computeBackend = "auto"
  mutationCampaign = @{
    name = "relative-baseline-v29-gpu-prescreen-warmup"
    exploreRounds = 1
    exploreStepScale = 0.30
    exploreMinimumKeys = 4
    exploreMaximumKeys = 6
    annealStartStepScale = 0.258
    annealDecay = 0.86
    annealFloorStepScale = 0.08
    annealMinimumKeys = 4
    annealMaximumKeys = 6
  }
} | ConvertTo-Json -Depth 8
$response = Invoke-RestMethod -Uri $endpoint -Method Post -ContentType "application/json" -Body $startBody -TimeoutSec 75
Write-LauncherStatus @{ state = "started"; serverPid = $server.Id; port = $Port; deadline = $deadlineValue.ToString("o"); nodeOptions = $env:NODE_OPTIONS; response = $response }

Start-Process -FilePath powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "watch-evolution-health.ps1"), "-Port", $Port, "-Deadline", $Deadline, "-ServerPid", $server.Id, "-StatusPath", $runStatusPath) -WindowStyle Hidden | Out-Null
Start-Process -FilePath powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "stop-evolution-at-deadline.ps1"), "-Port", $Port, "-Deadline", $Deadline, "-ServerPid", $server.Id, "-StatusPath", $deadlineStatusPath) -WindowStyle Hidden | Out-Null
