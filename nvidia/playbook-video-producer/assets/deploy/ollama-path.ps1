# Ollama is an application outside Python's venv. Prefer its normal Windows install.
param([switch]$AddToUserPath)
$ErrorActionPreference = 'Stop'
$Exe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
    $Command = Get-Command ollama.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $Command) {
        throw "Ollama was not found at $Exe or on PATH. Install and start Ollama for Windows ARM64 from https://ollama.com/download/windows, then rerun setup. Ollama does not belong in .venv\Scripts."
    }
    $Exe = $Command.Source
}
$Directory = Split-Path $Exe -Parent
# Updating the process also works in terminals started before Ollama was installed.
if (($env:PATH -split ';') -notcontains $Directory) { $env:PATH = $Directory + ';' + $env:PATH }
if ($AddToUserPath) {
    $UserPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')
    if (($UserPath -split ';') -notcontains $Directory) {
        [Environment]::SetEnvironmentVariable('Path', ($UserPath.TrimEnd(';') + ';' + $Directory).TrimStart(';'), 'User')
    }
}
$Exe
