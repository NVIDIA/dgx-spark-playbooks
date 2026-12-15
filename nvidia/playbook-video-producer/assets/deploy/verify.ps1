param([switch]$NativeOnly)
# verify.ps1 — Phase-0 capstone. Prints INSTALLED + version for every dependency.
# Run:  powershell -ExecutionPolicy Bypass -File deploy\verify.ps1
# Refreshes PATH from the registry first, so it works even in a terminal opened
# before the installs finished.

$Root = Split-Path $PSScriptRoot -Parent
if ($NativeOnly) {
    $Python = Join-Path $Root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python)) { throw 'Project venv missing; run setup-hermes.ps1.' }
    $Images = @(
        $Python,
        (Join-Path $Root 'vendor\ffmpeg\ffmpeg.exe'),
        (Join-Path $Root 'vendor\ffmpeg\ffprobe.exe'),
        (Join-Path $Root 'vendor\whisper-cpp\whisper-cli.exe'),
        (& (Join-Path $PSScriptRoot 'ollama-path.ps1')),
        'C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe'
    )
    Write-Host 'Native toolchain gate. Resolve editor/vendor libraries are reported separately; this is not a zero-emulation certificate for Resolve.'
    & $Python (Join-Path $Root 'tools\native_audit.py') @Images --output (Join-Path $Root 'data\setup\native-toolchain.json')
    if ($LASTEXITCODE -ne 0) { throw 'Native toolchain verification failed.' }
    return
}

# --- pick up any just-installed tools ---
$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' +
            [Environment]::GetEnvironmentVariable('Path','User')
$env:Path = @(
    (Join-Path $Root '.venv\Scripts'),
    (Join-Path $Root 'vendor\node'),
    (Join-Path $Root 'vendor\ffmpeg'),
    (Join-Path $Root 'vendor\hermes-agent\venv\Scripts'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Ollama'),
    $env:Path
) -join ';'

$ok = 0; $miss = 0
function Line($name, $found, $version){
  if($found){
    $script:ok++
    Write-Host ('  {0,-14} ' -f $name) -NoNewline
    Write-Host 'INSTALLED ' -ForegroundColor Green -NoNewline
    Write-Host $version -ForegroundColor Gray
  } else {
    $script:miss++
    Write-Host ('  {0,-14} ' -f $name) -NoNewline
    Write-Host 'MISSING' -ForegroundColor Yellow
  }
}
function Tool($name, $exe, [string[]]$verArgs){
  # ignore the Microsoft Store alias stub for python
  $c = Get-Command $exe -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*WindowsApps*' } | Select-Object -First 1
  if($c){
    $v = ''
    try { $v = (& $c.Source @verArgs 2>$null | Select-Object -First 1) } catch {}
    Line $name $true ("{0}  [{1}]" -f $v, $c.Source)
  } else { Line $name $false '' }
}

Write-Host "`n=== video_producer - Phase 0 verify ===`n" -ForegroundColor Cyan

Write-Host "Toolchain:" -ForegroundColor White
Tool 'python'  'python' @('--version')
Tool 'pip'     'pip'    @('--version')
Tool 'git'     'git'    @('--version')
Tool 'node'    'node'   @('--version')
Tool 'npm'     'npm'    @('--version')
Tool 'ffmpeg'  'ffmpeg' @('-version')

Write-Host "`nAI runtime:" -ForegroundColor White
Tool 'ollama'     'ollama'     @('--version')
Tool 'nvidia-smi' 'nvidia-smi' @('--query-gpu=driver_version,name','--format=csv,noheader')

Write-Host "`nOllama models (see models.manifest):" -ForegroundColor White
if(Get-Command ollama -ErrorAction SilentlyContinue){
  $tags = (ollama list 2>$null | Select-Object -Skip 1 | ForEach-Object { ($_ -split '\s+')[0] })
  foreach($want in @('devstral-small-2:latest','devstral-small-2:hermes','devstral-small-2:hermes-static','gemma4:12b')){
    Line $want ($tags -contains $want) ''
  }
} else {
  Line 'devstral-small-2:latest' $false ''
}

Write-Host "`nwhisper.cpp (bundled editor runtime):" -ForegroundColor White
$Root = Split-Path $PSScriptRoot -Parent    # relocatable: project root = parent of deploy\
$whisperExe = Join-Path $Root 'vendor\whisper-cpp\whisper-cli.exe'
$whisperModel = Join-Path $Root 'vendor\whisper-cpp\models\ggml-base.en.bin'
Line 'whisper-cli'    (Test-Path $whisperExe) 'vendor\whisper-cpp\whisper-cli.exe'
Line 'whisper model'  (Test-Path $whisperModel) 'ggml-base.en.bin'
$cudaDir = Join-Path $Root 'vendor\whisper-cpp'
foreach ($dll in @('cublas64_13.dll', 'cublasLt64_13.dll', 'cudart64_13.dll')) {
  Line $dll (Test-Path (Join-Path $cudaDir $dll)) 'bundled Whisper CUDA runtime'
}
if ($env:VP_CUDA_DIR) {
  Write-Host "Demo DLL search directory: $env:VP_CUDA_DIR (verify actual loaded DLL paths separately)"
}

Write-Host "`nHermes Agent (primary demo surface):" -ForegroundColor White
Tool 'hermes' 'hermes' @('--version')

Write-Host "`nDaVinci Resolve:" -ForegroundColor White
$resExe = Test-Path 'C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe'
$fusion = Test-Path 'C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll'
Line 'Resolve'        $resExe 'Studio edition and activated license required'
Line 'fusionscript'   $fusion 'scripting bridge library'
Line 'ResolveMCP' (Test-Path 'C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe') 'vendor MCP transport'

Write-Host "`nProject env:" -ForegroundColor White
Line 'venv'     (Test-Path (Join-Path $Root '.venv')) '.venv'
Line '.env'     (Test-Path (Join-Path $Root '.env')) 'copy from .env.example'

Write-Host ("`nSummary: {0} installed, {1} still to do.`n" -f $ok, $miss) -ForegroundColor Cyan
