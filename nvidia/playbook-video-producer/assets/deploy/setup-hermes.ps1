# Install Video Producer's editing stack into an existing Hermes profile.
param(
    [string]$Python,
    [string]$HermesHome,
    [switch]$CheckOnly,
    [switch]$Bootstrap,
    [switch]$EditingOnly,
    [switch]$SkipModels,
    [switch]$SkipDesktop,
    [switch]$SymlinkRoute   # optional: skills junction + one MCP server in the CURRENT profile; no Video Producer profile
)
$ErrorActionPreference = 'Stop'
# Reject conflicting routes before probing runtimes or changing the environment.
if ($SymlinkRoute -and -not $CheckOnly) {
    $HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
    $profileDir = Join-Path $HermesHome 'profiles\video-producer'
    if (Test-Path -LiteralPath $profileDir) { throw "Choose one setup route before continuing: the Video Producer profile already exists at $profileDir." }
}
# Also isolate direct invocations, not only calls through install.ps1.
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$Root = Split-Path $PSScriptRoot -Parent
function Run([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed ($LASTEXITCODE)" }
}
if ($Bootstrap) { throw 'Install public Hermes Desktop first, then run deploy/add-to-hermes.ps1. Video Producer no longer installs Hermes.' }
if (-not $Python) { $Python = & (Join-Path $PSScriptRoot 'hermes-python.ps1') -CheckOnly:$CheckOnly -HermesHome $HermesHome }
Push-Location $Root
try {
    Run $Python @('tools/native_audit.py', $Python)
    if ($CheckOnly) {
        Run $Python @('deploy/check_reviewer.py', '--output', 'data/setup/reviewer-prerequisites.json')
        return
    }
    $HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
    Write-Host "Using Hermes home: $HermesHome"
    Run $Python @('deploy/check_reviewer.py', '--skip-project-python', '--output', 'data/setup/reviewer-prerequisites.json')
    if (Test-Path '.venv\Scripts\python.exe') {
        $Version = & '.\.venv\Scripts\python.exe' -E -s -c 'import sys; print(str(sys.version_info.major)+chr(46)+str(sys.version_info.minor))'
        if ($LASTEXITCODE -ne 0 -or $Version -ne '3.14') {
            $Existing = Get-Item -LiteralPath (Join-Path $Root '.venv') -Force
            if ($Existing.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { throw 'Review the linked .venv before migrating it.' }
            if ($Existing.FullName -ne [System.IO.Path]::GetFullPath((Join-Path $Root '.venv'))) { throw 'Unexpected environment path.' }
            $Backup = Join-Path $Root ('.venv-backup-' + [guid]::NewGuid().ToString('N'))
            Move-Item -LiteralPath $Existing.FullName -Destination $Backup
            Write-Host "Preserved the previous video environment at $Backup"
        }
    }
    if (-not (Test-Path '.venv\Scripts\python.exe')) { Run $Python @('-m','venv','.venv') }
    $ProjectPython = Join-Path $Root '.venv\Scripts\python.exe'
    Run $ProjectPython @('tools/native_audit.py', $ProjectPython)
    Run $ProjectPython @('-m','pip','install','--no-compile','--only-binary=:all:','-r','deploy/requirements.txt')
    Run $ProjectPython @('-m','pip','check')
    Run $ProjectPython @('-c', "import os; os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None); from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')")
    Run $ProjectPython @('deploy/install_native_assets.py','ffmpeg','whisper','whisper-model')
    if (-not $SkipModels) { & (Join-Path $PSScriptRoot 'pull-models.ps1') }
    Run $ProjectPython @('deploy/check_reviewer.py', '--installed', '--output', 'data/setup/reviewer-installed.json')
    if ($SymlinkRoute) {
        Run $ProjectPython @('deploy/configure_hermes.py', '--symlink-route')
        & (Join-Path $PSScriptRoot 'setup-symlink-route.ps1') -HermesHome $HermesHome -SetOllamaKeepAlive
        if (-not $?) { throw 'setup-symlink-route.ps1 failed.' }
        Write-Host 'Video Producer installed (symlink route). Fully quit Hermes and relaunch it with deploy\run-hermes.ps1 -Desktop, then open New session in your current profile (there is no V button on this route) and check that the skills and where_is_it respond. Restart Ollama once so OLLAMA_KEEP_ALIVE applies.'
        return
    }
    Run $ProjectPython @('deploy/configure_hermes.py', '--home', $HermesHome, '--video-profile', '--hermes-python', $Python)
    Write-Host 'Video Producer installed. In your Hermes app, click the V profile button at the bottom of the left sidebar (hover to see Video Producer), then open New session to verify its tools. You do not need the three-dot menu. If the button is missing, reopen Hermes.'
} finally { Pop-Location }
