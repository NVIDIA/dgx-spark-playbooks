<#
.SYNOPSIS
  Show, and optionally end, everything Hermes-related that is still running after you closed the window.

.DESCRIPTION
  Closing the Hermes window does not always stop what Hermes started: its background service
  (python.exe -m hermes_cli.main gateway run), tool servers, and its own local-model server
  (llama-server.exe under the Hermes folder, which can hold tens of GB of GPU memory) can keep running.
  This lists them, with the memory each one has committed (the resident figure understates a model server
  badly), and with -Apply ends them.

  Without -Apply nothing changes. With -Apply you type STOP; windows are asked to close first, then anything
  still running is ended. Unsaved work in a Hermes session is lost. Ollama and DaVinci Resolve are not touched.

.EXAMPLE
  .\Stop-Hermes.ps1            # list what is running
  .\Stop-Hermes.ps1 -Apply     # end it (you type STOP)
#>
param(
  [switch]$Apply,
  [string]$HermesHome,
  [string]$OnlyUnder,        # limit to programs inside this folder (for tests)
  [string]$ConfirmWord       # lets automation supply STOP; anything else is refused
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'VpCommon.ps1')

$HermesHome = Find-HermesHome $HermesHome
function Get-Targets {
  $t = @(Get-HermesProcesses $HermesHome)
  if ($OnlyUnder) {
    $prefix = $OnlyUnder.TrimEnd('\') + '\'
    $t = @($t | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase) })
  }
  $t
}

$targets = @(Get-Targets)
if ($targets.Count -eq 0) { Say 'No Hermes-related processes are running.' Green; exit 0 }

Say "Hermes-related processes still running ($($targets.Count)):" Cyan
$rows = foreach ($p in $targets) {
  $gb = try { [math]::Round((Get-Process -Id $p.ProcessId -ErrorAction Stop).PrivateMemorySize64 / 1GB, 1) } catch { $null }
  [pscustomobject]@{
    PID = $p.ProcessId; Name = $p.Name; Started = $p.Started
    CommittedGB = $gb
    What = $(if ($p.Name -match '^llama-server') { 'local model server' } elseif ($p.CommandLine -match 'gateway run') { 'Hermes background service' } else { '' })
  }
}
$rows | Format-Table -AutoSize | Out-String | Write-Host
$big = @($rows | Where-Object { $_.CommittedGB -ge 10 })
if ($big.Count) { Say ("{0} process(es) hold 10 GB or more. A local model server like this keeps GPU memory even with the window closed." -f $big.Count) Yellow }

if (-not $Apply) { Say 'Nothing changed. Add -Apply to end these processes.' Green; exit 0 }

Say 'This ends the processes above. Unsaved work in a Hermes session is lost. Ollama and DaVinci Resolve are not touched.' Yellow
$word = if ($ConfirmWord) { $ConfirmWord } else { Read-Host 'Type STOP to continue (anything else cancels)' }
if ($word -cne 'STOP') { Say 'Cancelled. Nothing was changed.' Green; exit 0 }

# 1. ask windows to close politely
foreach ($p in $targets) {
  $proc = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
  if ($proc -and $proc.MainWindowHandle -ne 0) { [void]$proc.CloseMainWindow() }
}
$deadline = (Get-Date).AddSeconds(10)
do { Start-Sleep -Milliseconds 500; $left = @(Get-Targets) } while ($left.Count -and (Get-Date) -lt $deadline)

# 2. end whatever is still running, with the children it started
if ($left.Count) {
  Say "Ending $($left.Count) process(es) that did not close ..." Yellow
  foreach ($id in (Get-ProcessTree ([int[]]($left | ForEach-Object { $_.ProcessId })))) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
  # A process holding tens of GB (a local model server) can take a long time to disappear while Windows releases
  # its memory, so wait for it instead of reporting it as stuck after a couple of seconds.
  $started = Get-Date; $told = $false
  do {
    Start-Sleep -Seconds 2
    $still = @(Get-Targets)
    $waited = ((Get-Date) - $started).TotalSeconds
    if ($still.Count -and -not $told -and $waited -gt 6) {
      Say 'Waiting for the process(es) to release their memory (a large model can take a minute or more) ...' Yellow
      $told = $true
    }
  } while ($still.Count -and $waited -lt 120)
}
$still = @(Get-Targets)
if ($still.Count) {
  Say "Still running: PID $((($still | ForEach-Object { $_.ProcessId })) -join ', '). Close what holds them, or run this again." Red
  exit 1
}
Say 'Done. Nothing Hermes-related is running. GPU memory held by a local model server is released.' Green
