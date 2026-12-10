# Reuse the public Hermes installation's interpreter without changing its packages.
param([switch]$CheckOnly, [string]$HermesHome)
$ErrorActionPreference = 'Stop'
$HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
$Base = $HermesHome
if ((Split-Path (Split-Path $Base -Parent) -Leaf) -eq 'profiles') { $Base = Split-Path (Split-Path $Base -Parent) -Parent }
$InstallRoot = Join-Path $Base 'hermes-agent'
# The public launcher reports its interpreter; do not guess PM's versioned store path.
foreach ($Directory in @((Join-Path $InstallRoot '.hermes/bin'), (Join-Path $Base 'bin'))) {
    foreach ($Name in @('hermes.exe', 'hermes.cmd')) {
        $Launcher = Join-Path $Directory $Name
        if (-not (Test-Path -LiteralPath $Launcher -PathType Leaf)) { continue }
        $Json = & $Launcher --print-runtime-command --module hermes_cli.main
        if ($LASTEXITCODE -ne 0) { throw 'Hermes runtime discovery failed. Complete public Hermes setup, or pass -Python with native ARM64 Python 3.14.' }
        $RuntimeCommand = ($Json -join "`n") | ConvertFrom-Json
        if ($RuntimeCommand.Count -lt 2 -or $RuntimeCommand[0] -isnot [string] -or -not (Test-Path -LiteralPath $RuntimeCommand[0] -PathType Leaf)) {
            throw 'Hermes returned an invalid runtime command. Pass -Python with native ARM64 Python 3.14.'
        }
        return $RuntimeCommand[0]
    }
}
# Older public source installations used a conventional venv.
if (-not (Test-Path -LiteralPath (Join-Path $InstallRoot 'pm'))) {
    foreach ($Directory in @('venv', '.venv')) {
        $Python = Join-Path $InstallRoot "$Directory/Scripts/python.exe"
        if (Test-Path -LiteralPath $Python -PathType Leaf) { return $Python }
    }
}
throw 'Public Hermes runtime not found. Install Hermes from https://hermes-agent.nousresearch.com/desktop and finish setup, or pass -Python with native ARM64 Python 3.14.'
