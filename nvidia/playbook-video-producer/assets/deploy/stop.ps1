# Guided shutdown; never deletes files or force-kills apps.
param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent

function Get-DemoProcesses {
    Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^(hermes(?:-[\w-]+)?|Resolve)\.exe$' -or
        ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($Root + '\', [StringComparison]::OrdinalIgnoreCase) -and
         $_.Name -match '^(pythonw?|ffmpeg|whisper-cli)\.exe$')
    }
}
$Processes = @(Get-DemoProcesses)
$Processes | Select-Object ProcessId, Name, ExecutablePath | Format-Table -AutoSize
if ($CheckOnly) {
    Write-Host 'Read-only check. Check job completion and unsaved changes in the apps.'
    return
}
if ($Processes.Count) {
    Write-Host 'In Hermes, finish or cancel preparation, searches and exports; wait for them to stop.'
    Write-Host 'In Resolve, finish or stop rendering, then press Ctrl+S and save the project.'
    Write-Host 'Save any clip-library edits in the browser before continuing.'
    Write-Host 'This closes Hermes and Resolve, including other sessions/projects in those apps.'
    if ((Read-Host 'Type SAVED once jobs have stopped and the project is saved (anything else cancels)') -cne 'SAVED') {
        throw 'Shutdown cancelled; no processes or models were stopped.'
    }
    $IndexPath = Join-Path $Root 'data/index'
    $null = New-Item -ItemType Directory -Force -Path $IndexPath
    $null = New-Item -ItemType File -Force -Path (Join-Path $IndexPath 'library_stop.flag')
    foreach ($Item in $Processes) {
        $Process = Get-Process -Id $Item.ProcessId -ErrorAction SilentlyContinue
        if ($Process -and $Process.MainWindowHandle -ne 0) {
            if (-not $Process.CloseMainWindow()) { Write-Warning "Quit $($Item.Name) manually." }
        }
    }
    Write-Host 'Waiting up to 30 seconds. Respond to save/quit dialogs; use Quit if Hermes stays in the tray.'
    $Deadline = (Get-Date).AddSeconds(30)
    do {
        $Remaining = @(Get-DemoProcesses)
        if (-not $Remaining.Count) { break }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $Deadline)
    if ($Remaining.Count) {
        $Remaining | Select-Object ProcessId, Name, ExecutablePath | Format-Table -AutoSize
        throw 'Shutdown incomplete. Quit the listed apps/workers normally, then rerun. Models remain loaded; nothing was force-killed.'
    }
}
# Ollama is shared: resolve effective models using the app's own configuration.
if (@(Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue).Count) {
    $Python = Join-Path $Root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python)) { throw 'Project Python missing; cannot resolve demo models. No models unloaded.' }
    $ModelJson = & $Python -I (Join-Path $Root 'tools/model_config.py') --selected
    if ($LASTEXITCODE -ne 0) { throw 'Could not resolve demo models. No models unloaded.' }
    $Models = @($ModelJson | ConvertFrom-Json) | Select-Object -Unique
    if (-not $Models.Count) { throw 'No configured demo models resolved. No models unloaded.' }
    $Loaded = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/ps' -TimeoutSec 10
    foreach ($Model in $Loaded.models) {
        if ($Model.name -in $Models) {
            $Body = @{ model = $Model.name; keep_alive = 0; stream = $false } | ConvertTo-Json
            $null = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:11434/api/generate' -ContentType 'application/json' -Body $Body -TimeoutSec 30
        }
    }
    $Loaded = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/ps' -TimeoutSec 10
    if (@($Loaded.models | Where-Object { $_.name -in $Models }).Count) {
        throw 'Demo models remain loaded or were reloaded by another client. Shutdown incomplete.'
    }
}
Write-Host 'Demo apps/workers stopped and demo models unloaded. Shared Ollama service left available.'
Write-Host 'Footage, projects, exports, caches, profiles and downloaded models are preserved.'
