param(
  [Parameter(Mandatory = $true)] [int]$Port,
  [Parameter(Mandatory = $true)] [string]$Deadline,
  [Parameter(Mandatory = $true)] [int]$ServerPid,
  [Parameter(Mandatory = $true)] [string]$StatusPath
)

$ErrorActionPreference = "Continue"
$deadlineValue = [DateTimeOffset]::Parse($Deadline)
$endpoint = "http://127.0.0.1:$Port/api/evolution-background"

function Write-HealthStatus {
  param([hashtable]$Payload)
  $Payload.updatedAt = [DateTimeOffset]::Now.ToString("o")
  $Payload | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $StatusPath -Encoding UTF8
}

while ([DateTimeOffset]::Now -lt $deadlineValue) {
  $server = Get-Process -Id $ServerPid -ErrorAction SilentlyContinue
  if (-not $server) {
    Write-HealthStatus @{ state = "server-exited-before-deadline"; serverPid = $ServerPid; deadline = $deadlineValue.ToString("o") }
    exit 2
  }

  try {
    $status = Invoke-RestMethod -Uri $endpoint -Method Get -TimeoutSec 20
    Write-HealthStatus @{
      state = if ($status.training -or $status.active) { "healthy" } else { "idle-before-deadline" }
      serverPid = $ServerPid
      deadline = $deadlineValue.ToString("o")
      training = [bool]$status.training
      active = [bool]$status.active
      batches = [int]$status.batches
      completedJobs = [int]$status.completedJobs
      failedJobs = [int]$status.failedJobs
      errors = [int]$status.errors
      lastError = [string]$status.lastError
      roundProgress = $status.roundProgress
      lastRound = $status.lastRound
      mutationCampaign = $status.mutationCampaign
      leafReplay = $status.leafReplay
      computeBackend = $status.computeBackend
      summary = $status.summary
    }
  } catch {
    Write-HealthStatus @{ state = "health-request-error"; serverPid = $ServerPid; deadline = $deadlineValue.ToString("o"); error = $_.Exception.Message }
  }
  Start-Sleep -Seconds 180
}
