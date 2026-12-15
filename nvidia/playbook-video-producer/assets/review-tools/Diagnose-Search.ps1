<#
.SYNOPSIS
  Read-only: explain why a search such as "find all moments of an RTX Spark laptop" finds nothing.

.DESCRIPTION
  Uses the checkout's own Python to read the prep indexes, transcripts and settings, and to run the same
  search code the agent runs (without touching Resolve). Prints, clip by clip, how many frames were
  described, whether any descriptions failed, which query words appear, the similarity score, and a
  plain-language verdict. Changes nothing.

.EXAMPLE
  .\Diagnose-Search.ps1
  .\Diagnose-Search.ps1 -Query "golden gate bridge" -Clip 8491293-uhd_4096_2160_24fps
#>
param(
  [string]$Query = 'RTX spark laptop',
  [string]$Clip,
  [string]$Repo,
  [string]$HermesHome,
  [int]$Top = 3
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'VpCommon.ps1')
$HermesHome = Find-HermesHome $HermesHome
$Repo = Find-Repo $Repo $HermesHome ($PSBoundParameters.ContainsKey('Repo'))
if (-not $Repo) { throw 'Video Producer checkout not found (pass -Repo).' }
$py = Join-Path $Repo '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "Missing $py - run the installer first." }
$script = Join-Path $PSScriptRoot 'search_diagnose.py'
$argList = @($script, $Query, '--top', "$Top", '--root', $Repo)
if ($Clip) { $argList += @('--clip', $Clip) }
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
Push-Location $Repo
# stderr (library progress noise) is dropped; the script prints its own errors to stdout.
try { & $py @argList 2>$null } finally { Pop-Location }
