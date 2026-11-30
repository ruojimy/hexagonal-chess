param(
  [Parameter(Mandatory = $true)]
  [int]$Port,

  [Parameter(Mandatory = $true)]
  [string]$Deadline,

  [Parameter(Mandatory = $true)]
  [int]$ServerPid,

  [Parameter(Mandatory = $true)]
  [string]$StatusPath
)

$ErrorActionPreference = "Stop"
$deadlineValue = [DateTimeOffset]::Parse($Deadline)
$endpoint = "http://127.0.0.1:$Port/api/evolution-background"

function Write-DeadlineStatus {
  param([hashtable]$Payload)
  $directory = Split-Path -Parent $StatusPath
  if ($directory -and -not (Test-Path -LiteralPath $directory)) {
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
  }
  $Payload.updatedAt = [DateTimeOffset]::Now.ToString("o")
  $Payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $StatusPath -Encoding UTF8
}

Write-DeadlineStatus @{
  state = "armed"
  deadline = $deadlineValue.ToString("o")
  port = $Port
  serverPid = $ServerPid
}

while ([DateTimeOffset]::Now -lt $deadlineValue) {
  $remaining = ($deadlineValue - [DateTimeOffset]::Now).TotalSeconds
  Start-Sleep -Seconds ([Math]::Max(1, [Math]::Min(30, [Math]::Ceiling($remaining))))
}

try {
  $stopResponse = Invoke-RestMethod -Uri $endpoint -Method Post -ContentType "application/json" -Body '{"cmd":"stop"}' -TimeoutSec 30
  Write-DeadlineStatus @{
    state = "stop-requested"
    deadline = $deadlineValue.ToString("o")
    training = [bool]$stopResponse.training
    active = [bool]$stopResponse.active
    stopping = [bool]$stopResponse.stopping
    batches = [int]$stopResponse.batches
  }

  $settledDeadline = [DateTimeOffset]::Now.AddSeconds(90)
  do {
    Start-Sleep -Seconds 2
    $status = Invoke-RestMethod -Uri $endpoint -Method Get -TimeoutSec 15
    if (-not $status.training -and -not $status.active) {
      Write-DeadlineStatus @{
        state = "stopped"
        deadline = $deadlineValue.ToString("o")
        training = $false
        active = $false
        batches = [int]$status.batches
        lastRound = $status.lastRound
        summary = $status.summary
        computeBackend = $status.computeBackend
      }
      exit 0
    }
  } while ([DateTimeOffset]::Now -lt $settledDeadline)
} catch {
  Write-DeadlineStatus @{
    state = "api-stop-error"
    deadline = $deadlineValue.ToString("o")
    error = $_.Exception.Message
  }
}

# The API normally settles within seconds. If it does not, terminate only the
# exact Node server process supplied by the launcher and only after checking
# that its command line is this project's server.js process.
$server = Get-CimInstance Win32_Process -Filter "ProcessId = $ServerPid" -ErrorAction SilentlyContinue
if ($server -and $server.Name -eq "node.exe" -and $server.CommandLine -match "server\.js") {
  Stop-Process -Id $ServerPid -Force -ErrorAction SilentlyContinue
  Write-DeadlineStatus @{
    state = "server-force-stopped"
    deadline = $deadlineValue.ToString("o")
    serverPid = $ServerPid
  }
  exit 0
}

Write-DeadlineStatus @{
  state = "stop-unconfirmed"
  deadline = $deadlineValue.ToString("o")
  serverPid = $ServerPid
}
exit 2
