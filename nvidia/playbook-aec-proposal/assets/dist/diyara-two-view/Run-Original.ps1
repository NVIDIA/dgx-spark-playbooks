[CmdletBinding()]
param(
    [ValidateSet('Check','CheckDisplay','Build','Finish','Demo','Models','Present','Register')][string]$Stage='Check',
    [string]$TargetComputer=$env:COMPUTERNAME,
    [string]$Inputs,
    [string]$ExistingRun,
    [ValidateSet('Live','Reference')][string]$Images='Live',
    [string]$ComfyModels,
    [string]$FreeCADExe,
    [string]$BlenderExe
)
$ErrorActionPreference='Stop'
if ($env:COMPUTERNAME -ne $TargetComputer) { throw "Open PowerShell on $TargetComputer. This session is on $env:COMPUTERNAME." }
$machine=Get-CimInstance Win32_ComputerSystem
if ($machine.SystemType -notmatch 'ARM64' -or -not ((& nvidia-smi.exe --query-gpu=name --format=csv,noheader) -match 'GB300')) {
    throw 'Run the playbook in the signed-in GB300 Windows ARM64 session.'
}
if (-not $Inputs -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'inputs\public-design.json'))) { $Inputs = Join-Path $PSScriptRoot 'inputs' }
if (-not $Inputs) { $Inputs=Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'dist\diyara-original-inputs' }
$python=Join-Path $env:LOCALAPPDATA 'AecLite\bridge-py313\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Complete the Station AEC Lite Setup stage to install the bridge interpreter.' }
if ($Stage -in @('Register','Present')) {
    $hermesCommand = Get-Command hermes.exe -ErrorAction SilentlyContinue
    $hermes = if ($hermesCommand) { $hermesCommand.Source } else { Join-Path $env:LOCALAPPDATA 'hermes\bin\hermes.exe' }
    $hermesRoot = if ($env:HERMES_HOME) { $env:HERMES_HOME } else { Join-Path $env:LOCALAPPDATA 'hermes' }
    $profileDir = Join-Path $hermesRoot 'profiles\aec-lite'
    if (-not (Test-Path -LiteralPath (Join-Path $profileDir 'config.yaml'))) { throw 'Configure the aec-lite Hermes profile with the baseline playbook first.' }
    $plugin = Join-Path $profileDir 'plugins\aec-station-presenter'
    $settingsFile = Join-Path $plugin 'station.json'
    if ((Test-Path -LiteralPath $plugin) -and -not (Test-Path -LiteralPath $settingsFile)) { throw "An existing plugin occupies $plugin. Inspect it before installation." }
    [IO.Directory]::CreateDirectory($plugin) | Out-Null
    foreach ($name in @('plugin.yaml','__init__.py')) {
        Copy-Item -LiteralPath (Join-Path (Join-Path $PSScriptRoot 'hermes-plugin') $name) -Destination (Join-Path $plugin $name) -Force
    }
    $settings = @{ python=$python; presenter=(Join-Path $PSScriptRoot 'assets\presenter.py'); inputs=(Resolve-Path -LiteralPath $Inputs).ProviderPath; freecad=$FreeCADExe; blender=$BlenderExe }
    [IO.File]::WriteAllText($settingsFile,($settings | ConvertTo-Json),[Text.UTF8Encoding]::new($false))
    & $hermes -p aec-lite plugins enable aec-station-presenter --no-allow-tool-override
    if ($LASTEXITCODE -ne 0) { throw 'Hermes could not enable the presenter plugin for the aec-lite profile.' }
    & $python -E -s -B (Join-Path $plugin '__init__.py') --seed-history (Join-Path $profileDir '.hermes_history')
    if ($LASTEXITCODE -ne 0) { throw 'Could not add the two AEC suggestions to the profile.' }
    & $hermes -p aec-lite aec-present --refresh-chat
    if ($LASTEXITCODE -ne 0) { throw 'Hermes could not invoke the registered AEC presenter.' }
    if ($Stage -eq 'Register') {
        Write-Host 'Presenter registered. Start the demo with: hermes -p aec-lite aec-present'
        return
    }
    & $hermes -p aec-lite aec-present
    if ($LASTEXITCODE -ne 0) { throw 'The Hermes presenter stopped. See the message above.' }
    return
}
$cli=@((Join-Path $PSScriptRoot 'assets\run_original.py'),$Stage,'--inputs',$Inputs,'--images',$Images)
if ($ExistingRun) { $cli+=@('--existing-run',$ExistingRun) }
if ($ComfyModels) { $cli+=@('--models',$ComfyModels) }
if ($BlenderExe) { $cli+=@('--blender',$BlenderExe) }
& $python -E -s -B -u @cli
if ($LASTEXITCODE -ne 0) { throw "Original tower $Stage stopped. Review the printed diagnostic and run directory." }
