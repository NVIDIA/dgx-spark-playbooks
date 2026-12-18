#requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('Plan','Desktop','Services','Profile','OpenShell','CheckOpenShell')]
    [string]$Stage = 'Plan',
    [string]$FreeCADExe,
    [string]$BlenderExe,
    [string]$FreeCADModDirectory,
    [string]$Inputs,
    [string]$OriginalVisualInputs,
    [switch]$UpgradeHermes
)
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'assets\station-downloads.json') -Raw | ConvertFrom-Json
$homeDir = Join-Path $env:LOCALAPPDATA 'AecLite'
$cacheDir = Join-Path $homeDir 'cache'
$appsDir = Join-Path $homeDir 'apps'
$hermesRoot = if ($env:HERMES_HOME) { $env:HERMES_HOME } else { Join-Path $env:LOCALAPPDATA 'hermes' }
$hermes = Join-Path $hermesRoot 'bin\hermes.exe'
$bridge = Join-Path $homeDir 'bridge-py313\Scripts\python.exe'
function Find-Portable($folder,$filename) {
    if (Test-Path -LiteralPath $folder) {
        $found = @(Get-ChildItem -LiteralPath $folder -Recurse -File -Filter $filename)
        if ($found.Count -eq 1) { return $found[0].FullName }
    }
}
function Download($item, $folder) {
    [IO.Directory]::CreateDirectory($folder) | Out-Null
    $path = Join-Path $folder $item.file
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $item.sha256) { throw "Checksum mismatch: $path" }
        return $path
    }
    $partial = "$path.partial"
    & curl.exe --fail --location --retry 3 --continue-at - --output $partial $item.url
    if ($LASTEXITCODE -ne 0) { throw "Download interrupted. Rerun $Stage to resume $($item.file)." }
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $item.sha256) { throw "Checksum mismatch. Inspect $partial and download again." }
    [IO.File]::Move($partial,$path)
    return $path
}
function Extract-Portable($item,$name,$exe) {
    $dest = Join-Path $appsDir $name
    $found = Find-Portable $dest $exe
    if ($found) { return $found }
    $archive = Download $item $cacheDir
    [IO.Directory]::CreateDirectory($appsDir) | Out-Null
    $stageDir = Join-Path $appsDir ('extract-' + [guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($stageDir) | Out-Null
    $seven = Join-Path $env:ProgramFiles '7-Zip\7z.exe'
    & $seven x $archive "-o$stageDir" -y | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Find-Portable $stageDir $exe)) { throw "Extraction failed. Inspect $stageDir." }
    [IO.Directory]::Move($stageDir,$dest)
    return (Find-Portable $dest $exe)
}
function Test-HermesRelease {
    # The Windows installer deploys a pinned Git checkout. --version also contacts GitHub.
    $checkout = Join-Path $hermesRoot 'hermes-agent'
    if (-not (Test-Path -LiteralPath $hermes -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $checkout '.git'))) { return $false }
    $head = & git.exe -C $checkout rev-parse --verify HEAD
    return ($LASTEXITCODE -eq 0 -and $head -eq '750c82d8c6ea29fe0d431cd71d4baef86692eb64')
}
function Run-Hermes([string[]]$Arguments) {
    & $hermes @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Hermes command failed: $($Arguments -join ' ')" }
}
function Base-Script {
    $support = Join-Path $PSScriptRoot 'support\Get-AecLite.ps1'
    if (Test-Path -LiteralPath $support) { return $support }
    $tree = Join-Path (Split-Path -Parent $PSScriptRoot) 'aec-lite\assets\Get-AecLite.ps1'
    if (Test-Path -LiteralPath $tree) { return $tree }
    $ready = Join-Path $PSScriptRoot 'baseline\ready'
    $file = Join-Path $ready 'aec-lite\assets\Get-AecLite.ps1'
    if (-not (Test-Path -LiteralPath $file)) {
        $zip = Join-Path $PSScriptRoot 'baseline\aec-lite-station.zip'
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '33204e9479225cd9f9acfe2354a419067e0e09ded95b1552887dcf6bfb88f660') { throw 'Unexpected baseline ZIP.' }
        Expand-Archive -LiteralPath $zip -DestinationPath $ready
    }
    return $file
}
if ($Stage -eq 'Plan') {
    foreach ($group in 'desktop','bridge_and_services','image_models') {
        $manifest.$group | Select-Object file,url,target
    }
    return
}
if ((Get-CimInstance Win32_ComputerSystem).SystemType -notmatch 'ARM64' -or -not ((& nvidia-smi.exe --query-gpu=name --format=csv,noheader) -match '\bGB300\b')) {
    throw 'Run this in Windows on the GB300 Station. Install the Station GPU driver and verify nvidia-smi first.'
}
if (-not (Test-Path -LiteralPath $hermes) -and (Get-Command hermes.exe -ErrorAction SilentlyContinue)) { $hermes = (Get-Command hermes.exe).Source }
if ($Stage -eq 'Desktop') {
    foreach ($id in '7zip.7zip','Git.Git') {
        $exe = if ($id -eq 'Git.Git') { 'Git\cmd\git.exe' } else { '7-Zip\7z.exe' }
        if (-not (Test-Path -LiteralPath (Join-Path $env:ProgramFiles $exe))) {
            & winget.exe install --exact --id $id --source winget --architecture arm64
            if ($LASTEXITCODE -ne 0) { throw "Install $id from its linked publisher page, then retry." }
        }
    }
    $env:Path = (Join-Path $env:ProgramFiles 'Git\cmd') + ';' + $env:Path
    if (-not $FreeCADExe) { $FreeCADExe = Extract-Portable $manifest.desktop[0] 'FreeCAD-26.3-arm64' 'FreeCAD.exe' }
    if (-not $BlenderExe) { $BlenderExe = Extract-Portable $manifest.desktop[1] 'Blender-5.3.1-arm64' 'blender.exe' }
    foreach ($exePath in $FreeCADExe,$BlenderExe) { if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) { throw "Missing $exePath" } }
    if (-not (Test-Path -LiteralPath (Join-Path $env:ProgramFiles 'LibreOffice\program\soffice.exe'))) {
        $msi = Download $manifest.desktop[2] $cacheDir
        $install = Start-Process msiexec.exe -ArgumentList ('/i "' + $msi + '" /passive /norestart') -Wait -PassThru -WindowStyle Hidden
        if ($install.ExitCode -in 3010,1641) { throw 'Restart Windows, sign back in and rerun Desktop.' }
        if ($install.ExitCode -ne 0) { throw "LibreOffice installer returned $($install.ExitCode)." }
    }
    $installHermes = -not (Test-HermesRelease)
    if ($installHermes -and (Test-Path -LiteralPath $hermes -PathType Leaf) -and -not $UpgradeHermes) {
        throw 'Existing Hermes differs from the pinned v1.0.2 release. Rerun Desktop with -UpgradeHermes to update it.'
    }
    if ($installHermes) {
        $installer = Download $manifest.desktop[3] $cacheDir
        Unblock-File -LiteralPath $installer
        & powershell.exe -NoProfile -File $installer -NonInteractive -Commit 750c82d8c6ea29fe0d431cd71d4baef86692eb64 -SkipBrowser -SkipComputerUse
        if ($LASTEXITCODE -ne 0) { throw 'Hermes installation failed. Inspect the vendor diagnostic.' }
    }
    if (-not (Test-HermesRelease)) { throw 'Could not verify the local Hermes v1.0.2 executable and pinned Git checkout.' }
    Write-Host 'Verified Hermes Agent v1.0.2 from its local release commit.'
    Write-Host "FreeCAD: $FreeCADExe"
    Write-Host "Blender: $BlenderExe"
    Write-Host 'Open a new PowerShell for the next stage.'
    return
}
if ($Stage -eq 'Services') {
    $base = Base-Script
    $opts = @{}
    if ($FreeCADModDirectory) { $opts.FreeCADModDirectory = $FreeCADModDirectory }
    if (-not $FreeCADExe) { $FreeCADExe = Find-Portable (Join-Path $appsDir 'FreeCAD-26.3-arm64') 'FreeCAD.exe' }
    if ($FreeCADExe) { $opts.FreeCADExe = $FreeCADExe }
    & $base -Stage Setup -TargetComputer $env:COMPUTERNAME -DesktopUpdates @opts
    & $bridge -I -m pip install 'prompt-toolkit==3.0.52' 'websocket-client==1.9.0' 'PyYAML==6.0.3'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install presenter dependencies.' }
    $portable = @(Get-ChildItem -Path (Join-Path $homeDir 'runtime\*\ComfyUI_windows_portable\ComfyUI\models') -Directory)
    if ($portable.Count -ne 1) { throw 'Expected one ComfyUI portable models folder.' }
    foreach ($item in $manifest.image_models) { Download $item (Join-Path $portable[0].FullName $item.target) | Out-Host }
    return
}
if ($Stage -eq 'Profile') {
    $config = Join-Path $hermesRoot 'profiles\aec-lite\config.yaml'
    if (-not (Test-Path -LiteralPath $config)) { Run-Hermes @('profile','create','aec-lite') }
    $base = Base-Script
    & $bridge -I (Join-Path $PSScriptRoot 'assets\configure_profile.py') $config (Split-Path -Parent $base)
    if ($LASTEXITCODE -ne 0) { throw 'Could not configure the dedicated AEC profile.' }
    if (-not $Inputs) { $Inputs = Join-Path $PSScriptRoot 'inputs' }
    if ($OriginalVisualInputs) {
        & $bridge -E -s -B (Join-Path $PSScriptRoot 'assets\original_visuals.py') (Resolve-Path -LiteralPath $OriginalVisualInputs).ProviderPath
        if ($LASTEXITCODE -ne 0) { throw 'The approved UB-03 visual input pack failed verification.' }
    }
    if (-not $FreeCADExe) { $FreeCADExe = Find-Portable (Join-Path $appsDir 'FreeCAD-26.3-arm64') 'FreeCAD.exe' }
    if (-not $BlenderExe) { $BlenderExe = Find-Portable (Join-Path $appsDir 'Blender-5.3.1-arm64') 'blender.exe' }
    if (Test-Path -LiteralPath (Join-Path $Inputs 'public-design.json')) {
        if (-not $BlenderExe) { throw 'Set -BlenderExe to the installed Blender 5.3.1 executable.' }
        $null = Download ($manifest.bridge_and_services | Where-Object id -eq 'diyara-dusk') $cacheDir
    }
    & (Join-Path $PSScriptRoot 'Run-Original.ps1') -Stage Register -Inputs $Inputs -FreeCADExe $FreeCADExe -BlenderExe $BlenderExe
    return
}
if ($Stage -eq 'OpenShell') {
    Run-Hermes @('-p','aec-lite','plugins','install','NousResearch/hermes-nvidia/openshell','--ref','95c41a1f61527908da7b767be7229d8a54952d28','--enable')
    Run-Hermes @('-p','aec-lite','sandbox','runtime','install')
    Run-Hermes @('-p','aec-lite','sandbox','check')
    Run-Hermes @('-p','aec-lite','sandbox','on')
}
& $bridge -I (Join-Path $PSScriptRoot 'assets\openshell_session.py') $hermes
if ($LASTEXITCODE -ne 0) { throw 'OpenShell is not ready for the aec-lite profile. Inspect sandbox check and sandbox status.' }
