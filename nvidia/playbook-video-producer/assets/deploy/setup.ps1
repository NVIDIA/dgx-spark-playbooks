# setup.ps1 - one-shot environment setup for video_producer.
# This is "deploy/ IS the product": it turns a bare machine into a working stack.
# Idempotent - safe to re-run. Refreshes PATH, ensures the toolchain, builds the
# venv, installs deps, seeds .env, sets Resolve env vars (if Resolve is present),
# then runs a smoke test. ASCII-only (PowerShell 5.1 gotcha - see best-practices).
param([switch]$SkipInstalls)

$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent    # relocatable: project root = parent of deploy\

function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' +
              [Environment]::GetEnvironmentVariable('Path','User')
}
function Info($m){ Write-Host "[setup] $m" -ForegroundColor Cyan }

function Ensure-Tool($name,$wingetId,$extra){
  Refresh-Path
  $have = Get-Command $name -ErrorAction SilentlyContinue |
          Where-Object { $_.Source -notlike '*WindowsApps*' }
  if($have){ Info "$name present"; return }
  if($SkipInstalls){ Write-Warning "$name missing (skipped by -SkipInstalls)"; return }
  Info "installing $name ..."
  winget install --id $wingetId -e --accept-source-agreements --accept-package-agreements @extra
  Refresh-Path
}

Info "starting"
Ensure-Tool python 'Python.Python.3.12' @('--architecture','arm64')
Ensure-Tool git    'Git.Git'            @()
Ensure-Tool node   'OpenJS.NodeJS.LTS'  @()

Set-Location $Root
if(-not (Test-Path .venv)){ Info "creating venv"; python -m venv .venv }
Info "upgrading pip"
.\.venv\Scripts\python.exe -m pip install -q --upgrade pip
Info "installing python deps (can take a while on ARM64; some build from source)"
.\.venv\Scripts\python.exe -m pip install -r deploy\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed' }
Info 'installing verified native ARM64 FFmpeg (no Gyan/x64 fallback)'
.\.venv\Scripts\python.exe deploy\install_native_assets.py ffmpeg
if ($LASTEXITCODE -ne 0) { throw 'Native FFmpeg installation failed' }
$env:Path = (Join-Path $Root 'vendor\ffmpeg') + ';' + $env:Path

if(-not (Test-Path .env)){ Info "seeding .env from template"; Copy-Item .env.example .env }

# Resolve bridge env vars - only if Resolve is actually installed.
$fusion = 'C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll'
$api    = 'C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting'
if(Test-Path $fusion){
  Info "Resolve found - setting RESOLVE_SCRIPT_* (User scope)"
  setx RESOLVE_SCRIPT_API "$api"    | Out-Null
  setx RESOLVE_SCRIPT_LIB "$fusion" | Out-Null
} else {
  Write-Warning "Resolve not installed yet - skipping bridge env vars (re-run after installing Resolve Studio)"
}

Info "smoke test: timecode unit tests"
.\.venv\Scripts\python.exe -m pytest tests\test_timecode.py -q

Info "final verify:"
& powershell -ExecutionPolicy Bypass -File deploy\verify.ps1
Info "setup complete."
