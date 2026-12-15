# Public installer. Resolve and Ollama are user-installed prerequisites.
param(
    [string]$Python,
    [string]$HermesHome,
    [switch]$CheckOnly,
    [switch]$Bootstrap,
    [switch]$EditingOnly,
    [switch]$SkipModels,
    [switch]$SkipDesktop,
    [switch]$SymlinkRoute   # optional alternative: skills junction + one MCP server in the current profile, no Video Producer profile
)
$ErrorActionPreference = 'Stop'
# The public entry point must reject the conflict before runtime/environment setup too.
if ($SymlinkRoute -and -not $CheckOnly) {
    $HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
    $profileDir = Join-Path $HermesHome 'profiles\video-producer'
    if (Test-Path -LiteralPath $profileDir) { throw "Choose one setup route before continuing: the Video Producer profile already exists at $profileDir." }
}
# Keep host package paths out of the isolated video environment.
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$Root = Split-Path $PSScriptRoot -Parent
if ($Bootstrap) { throw 'Install public Hermes Desktop first, then run deploy/add-to-hermes.ps1. Video Producer no longer installs Hermes.' }
if ($CheckOnly) {
    & (Join-Path $PSScriptRoot 'setup-hermes.ps1') -Python $Python -HermesHome $HermesHome -CheckOnly
    return
}
if (-not $Python) { $Python = & (Join-Path $PSScriptRoot 'hermes-python.ps1') -HermesHome $HermesHome }
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python. Use native ARM64 Python 3.14 from the public Hermes installation." }
& $Python (Join-Path $Root 'tools/native_audit.py') $Python
if ($LASTEXITCODE -ne 0) { throw 'Native ARM64 Python is required.' }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Install Git and reopen PowerShell.' }
if (-not $Bootstrap -and -not (Test-Path 'C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe')) {
    throw 'ResolveMCP.exe was not found. Download DaVinci Resolve Studio 21.1 or later for Windows ARM64 from https://www.blackmagicdesign.com/products/davinciresolve (or use a matching installer already in Downloads). Install and activate Studio, set Preferences > System > General > External scripting = Local, then rerun setup. See docs/reviewer-installation.md.'
}
# setup-hermes checks installed, running ARM64 Ollama before downloading dependencies.
& (Join-Path $PSScriptRoot 'setup-hermes.ps1') -Python $Python -HermesHome $HermesHome -SkipModels:$SkipModels -SymlinkRoute:$SymlinkRoute
if ($SymlinkRoute) { Write-Host 'Setup complete (symlink route). Follow the message above to relaunch Hermes.'; return }
Write-Host 'Setup complete. In your Hermes app, click the V profile button at the bottom of the left sidebar (Video Producer), then open New session.'
