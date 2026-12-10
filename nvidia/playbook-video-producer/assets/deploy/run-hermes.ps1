# Compatibility launcher for the public app. Windows Start is the normal entry point.
param([switch]$Desktop, [string]$HermesHome)
$ErrorActionPreference = 'Stop'
$HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
$Base = $HermesHome
if ((Split-Path (Split-Path $Base -Parent) -Leaf) -eq 'profiles') { $Base = Split-Path (Split-Path $Base -Parent) -Parent }
foreach ($Name in @('hermes.exe', 'hermes.cmd')) {
    $Launcher = Join-Path $Base "bin/$Name"
    if (Test-Path -LiteralPath $Launcher -PathType Leaf) {
        & $Launcher desktop
        if ($LASTEXITCODE -ne 0) { throw 'Hermes Desktop did not launch successfully.' }
        return
    }
}
throw 'Open the public Hermes app from Windows Start, or complete its installation from https://hermes-agent.nousresearch.com/desktop.'
