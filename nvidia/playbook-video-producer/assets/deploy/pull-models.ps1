# Shared model installation; optional HQ vision is explicit.
param(
    [string]$Ollama,
    [switch]$IncludeVisionHQ,
    [switch]$DriverOnly
)
$ErrorActionPreference = 'Stop'
if (-not $Ollama) { $Ollama = & (Join-Path $PSScriptRoot 'ollama-path.ps1') }
function Run-Ollama([string[]]$Arguments) {
    & $Ollama @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Ollama failed ($LASTEXITCODE): $Arguments" }
}
Run-Ollama @('pull', 'devstral-small-2')
if (-not $DriverOnly) { Run-Ollama @('pull', 'gemma4:12b') }
Run-Ollama @('create', 'devstral-small-2:hermes', '-f', (Join-Path $PSScriptRoot 'hermes\Modelfile.devstral-hermes'))
Run-Ollama @('create', 'devstral-small-2:hermes-static', '-f', (Join-Path $PSScriptRoot 'hermes\Modelfile.devstral-hermes-static'))
if ($IncludeVisionHQ) { Run-Ollama @('pull', 'gemma4:26b') }
