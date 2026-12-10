# Install the checksum-pinned public ARM64 Whisper bundle and model.
param([string]$Python)
$ErrorActionPreference = 'Stop'
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
if (-not $Python) { $Python = & (Join-Path $PSScriptRoot 'hermes-python.ps1') }
& $Python (Join-Path $PSScriptRoot 'install_native_assets.py') whisper whisper-model
if ($LASTEXITCODE -ne 0) { throw 'Whisper installation failed.' }
Write-Host 'Whisper uses its bundled CUDA runtime. The demo option is documented in docs/configuration.md#demo-runtime-option.'
