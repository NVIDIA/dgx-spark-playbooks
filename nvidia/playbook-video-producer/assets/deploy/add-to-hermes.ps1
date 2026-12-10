# Register the setup and remove skills in the existing Hermes profile; install no runtime.
param([string]$HermesHome)
$ErrorActionPreference = 'Stop'
$HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
$Root = Split-Path $PSScriptRoot -Parent
# Check both registrations before changing either one.
foreach ($Name in 'video-producer-setup', 'video-producer-remove') {
    $Marker = Join-Path $HermesHome "skills\$Name\project-root.txt"
    if (Test-Path -LiteralPath $Marker) {
        $ExistingRoot = [System.IO.File]::ReadAllText($Marker).Trim()
        if ($ExistingRoot -and ([System.IO.Path]::GetFullPath($ExistingRoot).TrimEnd('\') -ne [System.IO.Path]::GetFullPath($Root).TrimEnd('\'))) {
            throw "Video Producer is already registered from $ExistingRoot. Preserve that installation; use a separate Hermes home for this bundle, or review removal from the old checkout with -Scope Unregister -Remove skills before explicitly applying it."
        }
    }
}
foreach ($Name in 'video-producer-setup', 'video-producer-remove') {
    $SkillDirectory = Join-Path $HermesHome "skills\$Name"
    $null = New-Item -ItemType Directory -Path $SkillDirectory -Force
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "skills\$Name\SKILL.md") -Destination (Join-Path $SkillDirectory 'SKILL.md')
    [System.IO.File]::WriteAllText((Join-Path $SkillDirectory 'project-root.txt'), $Root)
}
Write-Host "Added the Video Producer setup and remove skills to $HermesHome."
Write-Host 'Open a new session in your Hermes app and send: /video-producer-setup Set up Video Producer on this machine.'
Write-Host 'To remove Video Producer later, send: /video-producer-remove (it shows a plan first).'
