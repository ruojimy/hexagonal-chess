param(
  [string]$StartAt = "2026-09-01T23:30:00+08:00",
  [string]$Deadline = "2026-09-02T09:00:00+08:00",
  [int]$Port = 5180
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runDirectory = Join-Path $root "alphazero\runs\explore-anneal-v25-to9-20260902"
$launcherStatusPath = Join-Path $runDirectory "launcher_status.json"
$runStatusPath = Join-Path $runDirectory "run_status.json"
$deadlineStatusPath = Join-Path $runDirectory "deadline_status.json"
$stdoutPath = Join-Path $runDirectory "server.stdout.log"
$stderrPath = Join-Path $runDirectory "server.stderr.log"
$startValue = [DateTimeOffset]::Parse($StartAt)
$deadlineValue = [DateTimeOffset]::Parse($Deadline)

function Write-LauncherStatus {
  param([hashtable]$Payload)
  $Payload.updatedAt = [DateTimeOffset]::Now.ToString("o")
  $Payload | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $launcherStatusPath -Encoding UTF8
}

if ($deadlineValue -le $startValue) { throw "Deadline must be after StartAt." }
if (Test-Path -LiteralPath $runDirectory) { throw "Run directory already exists: $runDirectory" }
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
Write-LauncherStatus @{ state = "armed"; startAt = $startValue.ToString("o"); deadline = $deadlineValue.ToString("o"); port = $Port }

while ([DateTimeOffset]::Now -lt $startValue) {
  $remaining = ($startValue - [DateTimeOffset]::Now).TotalSeconds
  Start-Sleep -Seconds ([Math]::Max(1, [Math]::Min(30, [Math]::Ceiling($remaining))))
}

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
  Write-LauncherStatus @{ state = "port-busy"; port = $Port; startAt = $startValue.ToString("o"); deadline = $deadlineValue.ToString("o") }
  exit 2
}

Copy-Item -LiteralPath (Join-Path $root "alphazero\live_evolution_model.json") -Destination (Join-Path $runDirectory "live_evolution_model.before.json")
$nodePath = (Get-Command node -ErrorAction Stop).Source
$env:PORT = [string]$Port
$env:NODE_OPTIONS = "--max-old-space-size=1536"
$server = Start-Process -FilePath $nodePath -ArgumentList "server.js" -WorkingDirectory $root -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru -WindowStyle Hidden

$endpoint = "http://127.0.0.1:$Port/api/evolution-background"
$ready = $false
for ($attempt = 0; $attempt -lt 30; $attempt += 1) {
  try {
    Invoke-RestMethod -Uri $endpoint -Method Get -TimeoutSec 3 | Out-Null
    $ready = $true
    break
  } catch {
    Start-Sleep -Seconds 1
  }
}
if (-not $ready) {
  Write-LauncherStatus @{ state = "server-not-ready"; serverPid = $server.Id; port = $Port; deadline = $deadlineValue.ToString("o") }
  exit 3
}

$startBody = @{
  cmd = "start"
  parallelGames = 6
  steps = 3
  tuningGames = 64
  tuningWarmupSteps = 8
  tuningMaxPlies = 72
  computeBackend = "auto"
  mutationCampaign = @{
    name = "explore-anneal-v25-restart-balance"
    exploreRounds = 1
    exploreStepScale = 0.60
    exploreMinimumKeys = 7
    exploreMaximumKeys = 10
    annealStartStepScale = 0.30
    annealDecay = 0.86
    annealFloorStepScale = 0.08
    annealMinimumKeys = 4
    annealMaximumKeys = 6
  }
} | ConvertTo-Json -Depth 8
$startResponse = Invoke-RestMethod -Uri $endpoint -Method Post -ContentType "application/json" -Body $startBody -TimeoutSec 45
Write-LauncherStatus @{
  state = "started"
  serverPid = $server.Id
  port = $Port
  startAt = $startValue.ToString("o")
  deadline = $deadlineValue.ToString("o")
  nodeOptions = $env:NODE_OPTIONS
  response = $startResponse
}

$healthScript = Join-Path $PSScriptRoot "watch-evolution-health.ps1"
$stopScript = Join-Path $PSScriptRoot "stop-evolution-at-deadline.ps1"
Start-Process -FilePath powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $healthScript, "-Port", $Port, "-Deadline", $Deadline, "-ServerPid", $server.Id, "-StatusPath", $runStatusPath) -WindowStyle Hidden | Out-Null
Start-Process -FilePath powershell.exe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $stopScript, "-Port", $Port, "-Deadline", $Deadline, "-ServerPid", $server.Id, "-StatusPath", $deadlineStatusPath) -WindowStyle Hidden | Out-Null
