# Launch the project profile from Desktop or Start without changing other Hermes installs.
param(
    [string]$ProgramsDirectory = [Environment]::GetFolderPath('Programs'),
    [string]$DesktopDirectory = [Environment]::GetFolderPath('DesktopDirectory')
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$Launcher = Join-Path $PSScriptRoot 'run-hermes.ps1'
$DesktopExe = Join-Path $Root 'vendor\hermes-agent\apps\desktop\release\win-arm64-unpacked\Hermes.exe'
if (-not (Test-Path -LiteralPath $DesktopExe)) { throw 'Build Hermes Desktop before creating its shortcut.' }
if (-not (Test-Path -LiteralPath $Launcher)) { throw "Missing launcher: $Launcher" }
$Shell = New-Object -ComObject WScript.Shell
$ShortcutPaths = @()
foreach ($Directory in @($ProgramsDirectory, $DesktopDirectory) | Select-Object -Unique) {
    $null = New-Item -ItemType Directory -Path $Directory -Force
    $ShortcutPaths += Join-Path $Directory 'Video Producer - Hermes.lnk'
    # Repair direct-executable shortcuts only when they belong to this checkout.
    $LegacyPath = Join-Path $Directory 'Hermes.lnk'
    if (Test-Path -LiteralPath $LegacyPath) {
        $Legacy = $Shell.CreateShortcut($LegacyPath)
        if ($Legacy.TargetPath -ieq $DesktopExe) { $ShortcutPaths += $LegacyPath }
    }
}
foreach ($ShortcutPath in $ShortcutPaths) {
    $Shortcut = $Shell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $Shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Launcher`" -Desktop"
    $Shortcut.WorkingDirectory = $Root
    $Shortcut.IconLocation = "$DesktopExe,0"
    $Shortcut.Description = 'Open Video Producer in its configured Hermes profile'
    $Shortcut.WindowStyle = 7
    $Shortcut.Save()
}
Write-Host 'Open the Video Producer - Hermes Desktop shortcut (also available in Windows Start/Search).'
