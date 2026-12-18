#requires -Version 5.1
[CmdletBinding(DefaultParameterSetName='Rehearse')]
param(
    [Parameter(ParameterSetName='Rehearse')][switch]$Rehearse,
    [Parameter(ParameterSetName='CheckRfp')][switch]$CheckRfp,
    [Parameter(ParameterSetName='ColdStart')][switch]$ColdStart,
    [Parameter(ParameterSetName='ColdRehearse')][switch]$ColdRehearse
)
$ErrorActionPreference = 'Stop'
$root = if ($env:HERMES_HOME) { $env:HERMES_HOME } else { Join-Path $env:LOCALAPPDATA 'hermes' }
$settingsFile = Join-Path $root 'profiles\aec-lite\plugins\aec-station-presenter\station.json'
$settings = Get-Content -LiteralPath $settingsFile -Raw | ConvertFrom-Json
$presenter = Join-Path $PSScriptRoot 'assets\presenter.py'
if ((Resolve-Path -LiteralPath $presenter).ProviderPath -ne (Resolve-Path -LiteralPath $settings.presenter).ProviderPath) {
    throw 'Use Install-Station.ps1 -Stage Profile to register this local copy.'
}
if ($CheckRfp) {
    & $settings.python -E -s -B -u (Join-Path $PSScriptRoot 'assets\openshell_session.py') --check-rfp $settings.inputs
    if ($LASTEXITCODE -ne 0) { throw 'The sandboxed RFP check failed. See the diagnostic directory printed above.' }
    return
}
$cli = @('-E','-s','-B','-u',$presenter,'--inputs',$settings.inputs,'--openshell')
if ($ColdStart -or $ColdRehearse) {
    . (Join-Path $PSScriptRoot 'assets\Cold-Station.ps1')
    $receipt = Initialize-ColdStation $PSScriptRoot
    $cli += @('--cold-receipt',$receipt)
}
if ($Rehearse -or $ColdRehearse) { $cli += '--rehearse' }
if ($settings.freecad) { $cli += @('--freecad',$settings.freecad) }
if ($settings.blender) { $cli += @('--blender',$settings.blender) }
& $settings.python @cli
if ($LASTEXITCODE -ne 0) { throw 'The Station presenter stopped. Inspect the diagnostic above.' }
