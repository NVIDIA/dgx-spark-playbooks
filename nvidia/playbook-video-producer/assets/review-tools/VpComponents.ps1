# Component model shared by Remove-VideoProducer.ps1 and Check-VideoProducer.ps1 (dot-sourced after VpCommon.ps1).
# ASCII only on purpose: Windows PowerShell 5.1 reads BOM-less files as ANSI.
#
# Hermes itself is an application and is never removed by these tools.

# ---- tiers -------------------------------------------------------------------------------------
$script:VpTierUnregister = @('profile', 'config', 'junction', 'shortcuts')
$script:VpTierAgent      = $script:VpTierUnregister + @('skills', 'derived-models', 'venv', 'ffmpeg', 'whisper', 'downloads', 'tools-other', 'project-settings', 'minilm')
$script:VpTierFull       = $script:VpTierAgent + @('devstral', 'gemma', 'keep-alive', 'ollama')
# Only ever removed when asked for by name (they can hold work or models that are not Video Producer's).
$script:VpExplicitOnly   = @('data', 'ollama-data')
$script:VpAllComponents  = $script:VpTierFull + $script:VpExplicitOnly
# Re-creatable by running the installer again, so a request made through Hermes may apply them.
# Everything else is shared or holds user data and must be confirmed by typing in PowerShell.
$script:VpReversible     = $script:VpTierAgent

$script:VpLabels = [ordered]@{
  'profile'          = 'the Video Producer profile in Hermes (moved to a backup folder)'
  'config'           = 'the video_producer tool server and trusted-folder entry in the main Hermes config.yaml (backed up first)'
  'junction'         = 'the .agents\skills junction (the link only)'
  'shortcuts'        = 'Video Producer shortcuts (Start menu, Desktop)'
  'skills'           = 'the /video-producer-setup and /video-producer-remove skills in the main Hermes profile (moved to backup)'
  'derived-models'   = 'the Ollama models devstral-small-2:hermes and :hermes-static (re-created from the base model)'
  'venv'             = 'the checkout .venv (and .venv-backup-*)'
  'ffmpeg'           = 'vendor\ffmpeg'
  'whisper'          = 'vendor\whisper-cpp, including its model'
  'downloads'        = 'vendor\downloads (cached installer downloads)'
  'tools-other'      = 'vendor\hermes-python and vendor\node'
  'project-settings' = 'the settings the installer wrote: its keys in .env and data\model_config.json, and data\setup'
  'minilm'           = 'the MiniLM embedding model in the Hugging Face cache'
  'devstral'         = 'the Ollama model devstral-small-2 (and its derived models)'
  'gemma'            = 'the Ollama model gemma4:12b (and gemma4:26b if present)'
  'keep-alive'       = 'the user variable OLLAMA_KEEP_ALIVE'
  'ollama'           = 'the Ollama app (its own uninstaller if it has one, otherwise its folder)'
  'data'             = 'the checkout data\ folder: preparation caches, transcripts, outputs (YOUR WORK)'
  'ollama-data'      = 'the whole ~\.ollama folder: ALL Ollama models, including ones not used by Video Producer'
}

$script:VpEnvKeys   = @('LLM_MODEL', 'LLM_NUM_CTX', 'VLM_MODEL', 'LLM_BASE_URL', 'VP_RESOLVE_BACKEND', 'VP_TRANSCRIBE_BACKEND')
$script:VpModelKeys = @('orchestrator', 'vision', 'num_ctx')

function Split-VpList($Values) { @($Values | ForEach-Object { $_ -split '[,;\s]+' } | Where-Object { $_ } | ForEach-Object { $_.ToLower() }) }

# Decide which components a request covers. -Scope picks a tier; -Remove adds named components; -Keep subtracts.
function Resolve-VpSelection([string]$Scope, $Remove, $Keep, [bool]$IncludeData, [bool]$IncludePulledModels) {
  $sel = New-Object System.Collections.ArrayList
  switch ($Scope) {
    'Unregister' { $sel.AddRange($script:VpTierUnregister) }
    'Agent'      { $sel.AddRange($script:VpTierAgent) }
    'Full'       { $sel.AddRange($script:VpTierFull) }
  }
  $extra = @(Split-VpList $Remove)
  if ($IncludeData) { $extra += 'data' }
  if ($IncludePulledModels) { $extra += 'devstral', 'gemma' }
  foreach ($e in $extra) {
    if ($script:VpAllComponents -notcontains $e) { throw "Unknown component '$e'. Known: $($script:VpAllComponents -join ', ')" }
    if ($sel -notcontains $e) { [void]$sel.Add($e) }
  }
  $kept = @(Split-VpList $Keep)
  foreach ($k in $kept) {
    if ($script:VpAllComponents -notcontains $k) { throw "Unknown component '$k' in -Keep. Known: $($script:VpAllComponents -join ', ')" }
    while ($sel -contains $k) { $sel.Remove($k) }
  }
  # Reject a broader removal that would also remove an explicitly kept component.
  # Check before dependency expansion so it can never silently override -Keep.
  $contains = @{
    'devstral' = @('derived-models')
    'ollama-data' = @('derived-models', 'devstral', 'gemma')
    'data' = @('project-settings')
  }
  foreach ($parent in $contains.Keys) {
    if ($sel -contains $parent) {
      foreach ($child in $contains[$parent]) {
        if ($kept -contains $child) { throw "Cannot remove '$parent' with -Keep '$child'. Keep '$parent' too or choose a narrower removal." }
      }
    }
  }
  # Derived models are built from the base model, so removing the base removes them too.
  if (($sel -contains 'devstral') -and ($sel -notcontains 'derived-models')) { [void]$sel.Add('derived-models') }
  # Keep a stable, dependency-friendly order (models before the Ollama app that serves them).
  $order = @('config', 'junction', 'shortcuts', 'profile', 'skills', 'derived-models', 'devstral', 'gemma', 'minilm', 'venv', 'ffmpeg',
             'whisper', 'downloads', 'tools-other', 'project-settings', 'data', 'keep-alive', 'ollama', 'ollama-data')
  @($order | Where-Object { $sel -contains $_ })
}

function Test-VpReversibleOnly($Ids) { @($Ids | Where-Object { $script:VpReversible -notcontains $_ }).Count -eq 0 }

# ---- context and per-component presence ----------------------------------------------------------
function Get-VpContext([string]$Repo, [string]$HermesHome, [bool]$ReadOllama = $true) {
  $tags = $null
  if ($ReadOllama) { $t = Get-OllamaApi '/api/tags'; if ($t) { $tags = @($t.models | ForEach-Object { $_.name }) } }
  @{
    Repo = $Repo; HermesHome = $HermesHome
    ProfileDir = Join-Path $HermesHome 'profiles\video-producer'
    ConfigPath = Join-Path $HermesHome 'config.yaml'
    OllamaDir = Join-Path $env:LOCALAPPDATA 'Programs\Ollama'
    OllamaData = Join-Path $env:USERPROFILE '.ollama'
    HfMiniLm = Join-Path $env:USERPROFILE '.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2'
    Tags = $tags    # $null means Ollama is not reachable, so model presence is unknown
  }
}

function Get-VpShortcuts {
  @(Get-ChildItem -Path @("$env:APPDATA\Microsoft\Windows\Start Menu\Programs", [Environment]::GetFolderPath('Desktop')) -Filter 'Video Producer*.lnk' -ErrorAction SilentlyContinue)
}

# Returns Present = $true / $false / $null (unknown), a short Detail, and the size in GB.
function Test-VpComponent([string]$Id, $Ctx) {
  $repo = $Ctx.Repo
  $r = @{ Present = $false; Detail = ''; GB = 0.0 }          # a hashtable so the helper blocks below can fill it in
  $pathCheck = { param($p) if ($p -and (Test-Path $p)) { $r.Present = $true; $r.Detail = $p; $r.GB = Get-DirGB $p } }
  $ollamaModels = {
    param([string[]]$names)
    if ($null -eq $Ctx.Tags) { $r.Present = $null; $r.Detail = 'Ollama not reachable' }
    else { $m = @($Ctx.Tags | Where-Object { $names -contains $_ }); if ($m.Count) { $r.Present = $true; $r.Detail = $m -join ', ' } }
  }
  switch ($Id) {
    'profile' { & $pathCheck $Ctx.ProfileDir }
    'config' {
      if (Test-Path $Ctx.ConfigPath) {
        $lines = Read-Lines $Ctx.ConfigPath
        $hasServer = (@(Get-YamlChildKeys $lines 'mcp_servers') -contains 'video_producer')
        $hasTrust = $repo -and (@(Get-TrustedDirs $lines | Where-Object { ($_ -replace '/', '\').TrimEnd('\') -ieq $repo }).Count -gt 0)
        if ($hasServer -or $hasTrust) {
          $r.Present = $true
          $r.Detail = (@($(if ($hasServer) { 'mcp_servers.video_producer' }), $(if ($hasTrust) { 'trusted-folder entry' })) | Where-Object { $_ }) -join ' + '
        }
      }
    }
    'junction' { if ($repo) { $l = Join-Path $repo '.agents\skills'; if (Test-IsLink $l) { $r.Present = $true; $r.Detail = $l } } }
    'shortcuts' { $s = @(Get-VpShortcuts); if ($s.Count) { $r.Present = $true; $r.Detail = ($s | ForEach-Object { $_.FullName }) -join '; ' } }
    'skills' {
      $d = @(@('video-producer-setup', 'video-producer-remove') | ForEach-Object { Join-Path $Ctx.HermesHome "skills\$_" } | Where-Object { Test-Path $_ })
      if ($d.Count) { $r.Present = $true; $r.Detail = $d -join '; ' }
    }
    'derived-models' { & $ollamaModels @('devstral-small-2:hermes', 'devstral-small-2:hermes-static') }
    'devstral'       { & $ollamaModels @('devstral-small-2:latest', 'devstral-small-2') }
    'gemma'          { & $ollamaModels @('gemma4:12b', 'gemma4:26b') }
    'venv' {
      if ($repo) {
        $cand = @('.venv') + @(Get-ChildItem $repo -Directory -Filter '.venv-backup-*' -Force -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
        $p = @($cand | Where-Object { Test-Path (Join-Path $repo $_) })
        if ($p.Count) { $r.Present = $true; $r.Detail = $p -join ', '; $r.GB = (@($p | ForEach-Object { Get-DirGB (Join-Path $repo $_) }) | Measure-Object -Sum).Sum }
      }
    }
    'ffmpeg'    { if ($repo) { & $pathCheck (Join-Path $repo 'vendor\ffmpeg') } }
    'whisper'   { if ($repo) { & $pathCheck (Join-Path $repo 'vendor\whisper-cpp') } }
    'downloads' { if ($repo) { & $pathCheck (Join-Path $repo 'vendor\downloads') } }
    'tools-other' {
      if ($repo) {
        $p = @(@('vendor\hermes-python', 'vendor\node') | Where-Object { Test-Path (Join-Path $repo $_) })
        if ($p.Count) { $r.Present = $true; $r.Detail = $p -join ', '; $r.GB = (@($p | ForEach-Object { Get-DirGB (Join-Path $repo $_) }) | Measure-Object -Sum).Sum }
      }
    }
    'project-settings' {
      if ($repo) {
        $bits = @()
        $envf = Join-Path $repo '.env'
        if ((Test-Path $envf) -and (@(Read-Lines $envf | Where-Object { $_ -match ('^\s*(' + ($script:VpEnvKeys -join '|') + ')\s*=') }).Count)) { $bits += '.env keys' }
        $mc = Join-Path $repo 'data\model_config.json'
        if (Test-Path $mc) {
          try { $o = [IO.File]::ReadAllText($mc) | ConvertFrom-Json; if (@($o.PSObject.Properties.Name | Where-Object { $script:VpModelKeys -contains $_ }).Count) { $bits += 'model_config.json keys' } }
          catch { $bits += 'model_config.json' }
        }
        if (Test-Path (Join-Path $repo 'data\setup')) { $bits += 'data\setup' }
        if ($bits.Count) { $r.Present = $true; $r.Detail = $bits -join ', ' }
      }
    }
    'minilm'     { & $pathCheck $Ctx.HfMiniLm }
    'keep-alive' { $v = [Environment]::GetEnvironmentVariable('OLLAMA_KEEP_ALIVE', 'User'); if ($v) { $r.Present = $true; $r.Detail = "OLLAMA_KEEP_ALIVE=$v" } }
    'ollama' {
      $proc = @(Get-Process -Name 'ollama*', 'llama-server*' -ErrorAction SilentlyContinue)
      $reg = @(Find-Uninstaller '^Ollama')
      if ((Test-Path $Ctx.OllamaDir) -or $proc.Count -or $reg.Count) {
        $r.Present = $true; $r.Detail = $Ctx.OllamaDir; $r.GB = Get-DirGB $Ctx.OllamaDir
        if ($proc.Count) { $r.Detail += " ($($proc.Count) process(es) running)" }
      }
    }
    'data'        { if ($repo) { & $pathCheck (Join-Path $repo 'data') } }
    'ollama-data' { & $pathCheck $Ctx.OllamaData }
    default { throw "Unknown component '$Id'" }
  }
  [pscustomobject]@{ Id = $Id; Present = $r.Present; Detail = $r.Detail; GB = [math]::Round([double]$r.GB, 1) }
}

# ---- settings-file cleanup that removes only what the installer wrote ------------------------------
function Remove-VpEnvKeys([string]$Path) {
  if (-not (Test-Path $Path)) { return }
  $keep = @(Read-Lines $Path | Where-Object { $_ -notmatch ('^\s*(' + ($script:VpEnvKeys -join '|') + ')\s*=') })
  if (@($keep | Where-Object { $_.Trim() -and $_.Trim() -notlike '#*' }).Count -eq 0) { Remove-Item $Path -Force } else { Write-Lines $Path ([string[]]$keep) }
}

function Remove-VpModelConfigKeys([string]$Path) {
  if (-not (Test-Path $Path)) { return }
  $o = [IO.File]::ReadAllText($Path) | ConvertFrom-Json
  foreach ($k in $script:VpModelKeys) { if ($o.PSObject.Properties.Name -contains $k) { $o.PSObject.Properties.Remove($k) } }
  if (@($o.PSObject.Properties).Count -eq 0) { Remove-Item $Path -Force }
  else { [IO.File]::WriteAllText($Path, ($o | ConvertTo-Json -Depth 20), (New-Object Text.UTF8Encoding($false))) }
}
