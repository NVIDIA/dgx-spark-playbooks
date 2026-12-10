<#
.SYNOPSIS
  Make local Devstral selectable in your DEFAULT Hermes profile. Changes nothing unless you add -Apply.

.DESCRIPTION
  The Video Producer installer adds the Ollama provider only to the Video Producer profile's own config, so the
  default profile's model list does not show Ollama or Devstral. This adds the same provider entry to the
  default profile's config.yaml.

  It does NOT choose a model. Your default profile keeps whatever model you selected; after running this, pick
  Devstral (or any cloud model) in Hermes's model settings yourself. Nothing else in the file is changed:
  comments and your other settings are kept, and an existing "ollama" provider is left alone.

  Without -Apply it prints the lines it would add. With -Apply it backs up config.yaml first, re-checks the
  result (and parses it as YAML when the project's Python is available), and restores the backup if the check
  fails. Close Hermes first so it does not rewrite the file while you edit it.

.EXAMPLE
  .\deploy\add-ollama-provider.ps1             # show what would be added
  .\deploy\add-ollama-provider.ps1 -Apply      # add it (backup first)
#>
param(
  [switch]$Apply,
  [string]$HermesHome
)
$ErrorActionPreference = 'Stop'
$Model = 'devstral-small-2:hermes-static'
$Url = 'http://127.0.0.1:11434/v1'
$HermesHome = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
$Root = Split-Path $PSScriptRoot -Parent
$Config = Join-Path $HermesHome 'config.yaml'
if (-not (Test-Path $Config)) { throw "No Hermes config at $Config. Open Hermes once, or pass -HermesHome." }

$utf8 = New-Object Text.UTF8Encoding($false)
function Read-Lines($p) { [string[]][IO.File]::ReadAllLines($p, $utf8) }
function Item-Lines([string]$indent) {
  @("$indent- name: ollama",
    "$indent  base_url: $Url",
    "$indent  api_key: ollama",
    "$indent  models:",
    "$indent    '$Model':",
    "$indent      context_length: 65536")
}

$lines = New-Object System.Collections.ArrayList
$lines.AddRange((Read-Lines $Config))
$key = -1
for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i] -match '^custom_providers:') { $key = $i; break } }

$new = $null          # the lines to add
$mode = ''            # append | replace-empty | insert
$at = -1
if ($key -lt 0) {
  $mode = 'append'; $new = @('', 'custom_providers:') + (Item-Lines '  ')
} elseif ($lines[$key] -match '^custom_providers:\s*\[\s*\]\s*(#.*)?$') {
  $mode = 'replace-empty'; $new = @('custom_providers:') + (Item-Lines '  '); $at = $key
} elseif ($lines[$key] -match '^custom_providers:\s*(#.*)?$') {
  # block style: find its extent, any existing ollama entry, and the indent of its list items
  $end = $key
  for ($j = $key + 1; $j -lt $lines.Count; $j++) {
    if ($lines[$j] -match '^\S' -and $lines[$j] -notmatch '^\s*#') { break }
    if ($lines[$j].Trim() -ne '') { $end = $j }
  }
  $block = @($lines[($key + 1)..$end])
  if (@($block | Where-Object { $_ -match '^\s*-?\s*name:\s*[''"]?ollama[''"]?\s*(#.*)?$' }).Count) {
    $hasModel = @($block | Where-Object { $_ -like "*$Model*" }).Count -gt 0
    Write-Host 'An "ollama" provider is already in the default profile config; nothing to add.' -ForegroundColor Green
    if (-not $hasModel) { Write-Host "It does not list $Model. Add it under that entry's models: by hand (context_length: 65536)." -ForegroundColor Yellow }
    exit 0
  }
  $indent = '  '
  foreach ($b in $block) { if ($b -match '^(\s*)-\s') { $indent = $Matches[1]; break } }
  $mode = 'insert'; $new = Item-Lines $indent; $at = $end + 1
} else {
  Write-Host 'custom_providers is written in a compact one-line style that cannot be edited safely here.' -ForegroundColor Yellow
  Write-Host "Add this entry to it by hand in $Config (or ask for help):" -ForegroundColor Yellow
  Item-Lines '  ' | ForEach-Object { Write-Host "  $_" }
  exit 2
}

Write-Host "Default profile config: $Config" -ForegroundColor Cyan
Write-Host 'This would add (nothing else changes; your selected model stays as it is):' -ForegroundColor Cyan
$new | ForEach-Object { Write-Host "  + $_" -ForegroundColor Green }
if (-not $Apply) { Write-Host 'PLAN ONLY: nothing was changed. Close Hermes, then add -Apply to write it.' -ForegroundColor Green; exit 0 }

$backup = "$Config.before-ollama-$(Get-Date -Format yyyyMMdd-HHmmss)"
Copy-Item $Config $backup
switch ($mode) {
  'append'        { if ($lines.Count -and $lines[$lines.Count - 1].Trim() -eq '') { $new = $new[1..($new.Count - 1)] }; $lines.AddRange($new) }
  'replace-empty' { $lines.RemoveAt($at); $lines.InsertRange($at, $new) }
  'insert'        { $lines.InsertRange($at, $new) }
}
[IO.File]::WriteAllLines($Config, [string[]]$lines, $utf8)

# re-check; parse as YAML too when the project's Python (which has PyYAML) is available
$ok = (@(Read-Lines $Config | Where-Object { $_ -match '^\s*-?\s*name:\s*ollama\s*$' }).Count -ge 1)
$py = Join-Path $Root '.venv\Scripts\python.exe'
if ($ok -and (Test-Path $py)) {
  & $py -c "import sys, yaml; d = yaml.safe_load(open(sys.argv[1], encoding='utf-8')); sys.exit(0 if any(isinstance(p, dict) and p.get('name') == 'ollama' for p in (d.get('custom_providers') or [])) else 1)" $Config
  $ok = ($LASTEXITCODE -eq 0)
}
if (-not $ok) {
  Copy-Item $backup $Config -Force
  Write-Host "The edited file did not check out, so the original was restored (backup: $backup). Nothing changed." -ForegroundColor Red
  exit 1
}
Write-Host "Added. Backup: $backup" -ForegroundColor Green
Write-Host "Next: open Hermes, and in the default profile's model settings pick Devstral ($Model) or a cloud model." -ForegroundColor Cyan
