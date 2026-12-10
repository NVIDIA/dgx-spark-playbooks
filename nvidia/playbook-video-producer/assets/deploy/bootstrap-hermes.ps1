# Compatibility entry point: Hermes now owns its installation and local setup.
param([string]$HermesHome)
$ErrorActionPreference = 'Stop'
Write-Host 'Install public Hermes Desktop and complete its local setup first. See docs/reviewer-installation.md.'
& (Join-Path $PSScriptRoot 'add-to-hermes.ps1') -HermesHome $HermesHome
