# Compatibility entry point: add Video Producer to the installed public Hermes app.
param(
    [string]$Python,
    [string]$HermesHome,
    [switch]$CheckOnly,
    [switch]$Bootstrap,
    [switch]$EditingOnly,
    [switch]$SkipModels,
    [switch]$SkipDesktop
)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'setup-hermes.ps1') -Python $Python -HermesHome $HermesHome -CheckOnly:$CheckOnly -SkipModels:$SkipModels -SkipDesktop:$SkipDesktop -Bootstrap:$Bootstrap -EditingOnly:$EditingOnly
