<#
.SYNOPSIS
  Read-only health check for a Video Producer install, or proof that a removal worked.

.DESCRIPTION
  Changes nothing. Prints PASS / WARN / FAIL / INFO lines and exits 1 if anything FAILED.

  (default)              is the install complete, wired to exactly one route, with no duplicates?
  -Absent <components>   are these components gone? e.g. -Absent profile,config,venv. Components not named are
                         only reported, never failed. Run Remove-VideoProducer.ps1 -List for the names.
  -Expect AgentRemoved   same as -Absent for every component in the Agent tier
  -Expect EverythingRemoved  same for the Full tier (Hermes is an application and is never checked for removal)

  Routes: "profile" = the Video Producer profile (V button). "symlink" = skills junction + one MCP server
  in the main profile. Having both at once is reported as a FAIL because tools can load twice.

.EXAMPLE
  .\Check-VideoProducer.ps1
  .\Check-VideoProducer.ps1 -Absent profile,config,junction -Json report.json
  .\Check-VideoProducer.ps1 -Expect AgentRemoved
#>
param(
  [ValidateSet('Installed', 'AgentRemoved', 'EverythingRemoved')][string]$Expect = 'Installed',
  [string[]]$Absent,
  [string]$Repo,
  [string]$HermesHome,
  [string]$Json,
  [switch]$SkipOllama      # do not contact Ollama (model presence is then reported as unknown)
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'VpCommon.ps1')
. (Join-Path $PSScriptRoot 'VpComponents.ps1')

$HermesHome = Find-HermesHome $HermesHome
$Repo = Find-Repo $Repo $HermesHome ($PSBoundParameters.ContainsKey('Repo'))
$results = New-Object System.Collections.ArrayList
function Res([string]$Status, [string]$Area, [string]$Msg) {
  [void]$results.Add([pscustomobject]@{ Status = $Status; Area = $Area; Message = $Msg })
  $c = switch ($Status) { 'PASS' { 'Green' } 'WARN' { 'Yellow' } 'FAIL' { 'Red' } default { 'Gray' } }
  Write-Host ('{0,-5} {1,-9} {2}' -f $Status, $Area, $Msg) -ForegroundColor $c
}
function Want([string]$Area, [string]$What, [bool]$IsPresent, [bool]$WantPresent, [string]$Detail = '') {
  if ($IsPresent -eq $WantPresent) { Res 'PASS' $Area ("$What " + $(if ($IsPresent) { 'present' } else { 'absent' }) + $(if ($Detail) { " ($Detail)" })) }
  else { Res 'FAIL' $Area ("$What " + $(if ($IsPresent) { 'is still present' } else { 'is missing' }) + $(if ($Detail) { " ($Detail)" })) }
}
function Finish([string]$Label) {
  Write-Host ''
  $f = @($results | Where-Object Status -eq 'FAIL').Count; $w = @($results | Where-Object Status -eq 'WARN').Count; $p = @($results | Where-Object Status -eq 'PASS').Count
  Say "Summary ($Label): $p pass, $w warn, $f fail" $(if ($f) { 'Red' } elseif ($w) { 'Yellow' } else { 'Green' })
  if ($Json) {
    [ordered]@{ checked_at = (Get-Date).ToString('o'); mode = $Label; repo = $Repo; hermes_home = $HermesHome; results = $results } |
      ConvertTo-Json -Depth 5 | ForEach-Object { [IO.File]::WriteAllText($Json, $_, (New-Object Text.UTF8Encoding($false))) }
    Say "Report written to $Json"
  }
  exit $(if ($f) { 1 } else { 0 })
}

# ---- which mode? ----------------------------------------------------------------------------------
$absentIds = @()
if ($Absent) { $absentIds = @(Resolve-VpSelection '' $Absent $null $false $false) }
elseif ($Expect -eq 'AgentRemoved') { $absentIds = @(Resolve-VpSelection 'Agent' $null $null $false $false) }
elseif ($Expect -eq 'EverythingRemoved') { $absentIds = @(Resolve-VpSelection 'Full' $null $null $false $false) }

Say $(if ($absentIds.Count) { 'Expecting these to be gone: ' + ($absentIds -join ', ') } else { 'Expectation: Installed' }) Cyan
Say "Hermes home: $HermesHome"
Say ("Checkout   : " + $(if ($Repo) { $Repo } else { '(not found)' }))
Write-Host ''

# =============================================================================================
# Removal check
# =============================================================================================
if ($absentIds.Count) {
  $ctx = Get-VpContext $Repo $HermesHome (-not $SkipOllama)
  if (-not $Repo -and (@($absentIds | Where-Object { $_ -in 'venv', 'ffmpeg', 'whisper', 'downloads', 'tools-other', 'project-settings', 'data', 'junction', 'config' }).Count)) {
    Res 'INFO' 'checkout' 'checkout not found, so its local pieces cannot be inspected (pass -Repo)'
  }
  foreach ($id in $script:VpAllComponents) {
    $t = Test-VpComponent $id $ctx
    if ($absentIds -contains $id) {
      if ($null -eq $t.Present) { Res 'INFO' $id "cannot tell: $($t.Detail)" }
      elseif ($t.Present) { Res 'FAIL' $id "still present ($($t.Detail))" }
      else { Res 'PASS' $id 'absent' }
    } else {
      $state = if ($null -eq $t.Present) { 'unknown' } elseif ($t.Present) { 'present (kept)' } else { 'absent' }
      Res 'INFO' $id "not part of this removal: $state"
    }
  }
  Write-Host ''
  $repoLocal = @($absentIds | Where-Object { $_ -in 'venv', 'ffmpeg', 'whisper', 'downloads', 'tools-other', 'project-settings', 'profile', 'config', 'skills' }).Count -gt 0
  if ($repoLocal) {
    # Judge only the checkout being removed; another checkout's servers are not this removal's concern.
    $procs = @(Get-VpProcesses $Repo)
    if ($procs.Count) { Res 'FAIL' 'process' "Video Producer tool/prep processes are still running (PIDs $((($procs | ForEach-Object { $_.ProcessId })) -join ', '))" }
    else { Res 'PASS' 'process' 'no Video Producer tool/prep processes running' }
    $hp = @(Get-HermesProcesses $HermesHome)
    if ($hp.Count -and (@($absentIds | Where-Object { $_ -in 'profile', 'config', 'skills' }).Count)) {
      Res 'WARN' 'process' "Hermes is running ($($hp.Count) process(es)); it may hold old configuration in memory. Close it, run .\review-tools\Stop-Hermes.ps1 -Apply to end anything left running, then reopen it."
    }
  }
  Res 'INFO' 'hermes' 'Hermes itself is an application and is never removed by these tools'
  Res 'INFO' 'resolve' 'DaVinci Resolve is never removed by these tools'
  Finish ('removal: ' + ($absentIds -join ','))
}

# =============================================================================================
# Install check
# =============================================================================================
if (-not $Repo) { Res 'FAIL' 'checkout' 'Video Producer checkout not found (pass -Repo)' }
else {
  Want 'checkout' '.venv' (Test-Path (Join-Path $Repo '.venv\Scripts\python.exe')) $true
  Want 'checkout' 'vendor\ffmpeg' (Test-Path (Join-Path $Repo 'vendor\ffmpeg\ffmpeg.exe')) $true
  Want 'checkout' 'vendor\whisper-cpp' (Test-Path (Join-Path $Repo 'vendor\whisper-cpp\whisper-cli.exe')) $true
  $envFile = Join-Path $Repo '.env'
  $hasEnv = (Test-Path $envFile) -and ((Read-Lines $envFile) -match '^\s*LLM_MODEL\s*=').Count -gt 0
  Want 'checkout' '.env (LLM_MODEL)' $hasEnv $true
  Want 'checkout' 'data\model_config.json' (Test-Path (Join-Path $Repo 'data\model_config.json')) $true
  $rep = Join-Path $Repo 'data\setup\reviewer-installed.json'
  if (Test-Path $rep) {
    $script:bad = @()
    $walk = { param($o) if ($o -is [System.Management.Automation.PSCustomObject]) {
        if ($o.PSObject.Properties.Name -contains 'passed' -and $o.passed -eq $false) { $script:bad += [string]$o.component }
        $o.PSObject.Properties | ForEach-Object { & $walk $_.Value } } elseif ($o -is [System.Collections.IEnumerable] -and $o -isnot [string]) { $o | ForEach-Object { & $walk $_ } } }
    try { & $walk (Get-Content $rep -Raw | ConvertFrom-Json) } catch { Res 'WARN' 'checkout' "could not read $rep" }
    if ($script:bad.Count) { Res 'FAIL' 'checkout' ("installed-state report has failed checks: " + ($script:bad -join ', ')) } else { Res 'PASS' 'checkout' 'installed-state report has no failed checks' }
  } else { Res 'WARN' 'checkout' 'data\setup\reviewer-installed.json not found (run deploy\check_reviewer.py --installed)' }
  Res 'INFO' 'checkout' ("data\ (prep caches, transcripts, outputs) is $(Get-DirGB (Join-Path $Repo 'data')) GB; removal keeps it unless you name it with -Remove data")
}

# ---- Hermes route ---------------------------------------------------------------------------------
$appx = @(Get-AppxPackage -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'Hermes' })
Write-Host ''
Res 'INFO' 'hermes' ($(if ($appx.Count) { 'Hermes app installed: ' + $appx[0].Name } else { 'no Hermes Store package found (a bootstrap/other install may be in use)' }))

$cfgPath = Join-Path $HermesHome 'config.yaml'
$profileDir = Join-Path $HermesHome 'profiles\video-producer'
$mainServers = @(); $mainTrusted = @()
if (Test-Path $cfgPath) {
  $mainLines = [string[]](Read-Lines $cfgPath)
  $mainServers = @(Get-YamlChildKeys $mainLines 'mcp_servers')
  $mainTrusted = @(Get-TrustedDirs $mainLines)
} else { Res 'FAIL' 'hermes' "no main config.yaml at $cfgPath" }

$profileHasServer = $false
if (Test-Path (Join-Path $profileDir 'config.yaml')) {
  $profileHasServer = @(Get-YamlChildKeys (Read-Lines (Join-Path $profileDir 'config.yaml')) 'mcp_servers') -contains 'video_producer'
}
$routeProfile = (Test-Path $profileDir)
$link = if ($Repo) { Join-Path $Repo '.agents\skills' } else { $null }
$junctionOk = $link -and (Test-IsLink $link)
$trustedHere = $Repo -and (@($mainTrusted | Where-Object { ($_ -replace '/', '\').TrimEnd('\') -ieq $Repo }).Count -gt 0)
$mainHasServer = $mainServers -contains 'video_producer'
# The symlink route is defined by its tool server in the MAIN config. A leftover junction or trusted-folder
# line alone is harmless (the installer tolerates a working junction) and must not count as a second route.
$routeSymlink = $mainHasServer
$symlinkLeftovers = (-not $mainHasServer) -and ($junctionOk -or $trustedHere)

if ($routeProfile -and $routeSymlink) {
  Res 'FAIL' 'route' 'BOTH routes are installed: the Video Producer profile AND a video_producer server in the main config. Tools can load twice. Delete the main-config video_producer entry (or remove the profile).'
} elseif ($routeProfile) {
  Res 'PASS' 'route' 'profile route (Video Producer profile)'
  if (-not $profileHasServer) { Res 'WARN' 'route' 'profile config has no mcp_servers.video_producer entry' }
  if ($symlinkLeftovers) { Res 'INFO' 'route' 'leftover symlink-route pieces (junction and/or trusted-folder line) with no main-config server: harmless; Remove-VideoProducer.ps1 clears them' }
} elseif ($routeSymlink) {
  Res 'PASS' 'route' 'symlink route (video_producer server in the main config)'
  if (-not $junctionOk) { Res 'FAIL' 'route' '.agents\skills junction missing' }
  if (-not $trustedHere) { Res 'FAIL' 'route' 'repo is not in skills.trusted_project_dirs' }
} else { Res 'FAIL' 'route' 'no route installed (no Video Producer profile, and no video_producer server in the main config)' }

# ---- running tool servers ---------------------------------------------------------------------
Write-Host ''
$procs = @(Get-VpProcesses $null)
$servers = @($procs | Where-Object { $_.CommandLine -match 'run_mcp\.py|mcp_server\.py' })
$launchers = @($servers | Where-Object { $p = $_.ParentProcessId; -not ($servers | Where-Object { $_.ProcessId -eq $p }) })  # top of each launcher/child pair
if ($launchers.Count -eq 0) { Res 'INFO' 'process' 'no tool server running (it starts when Hermes opens a session)' }
else {
  $byParent = @($launchers | Group-Object ParentProcessId)   # @() so .Count is the number of groups, not of one group's members
  Res 'INFO' 'process' ("$($launchers.Count) tool server(s) from $($byParent.Count) parent process(es)")
  $dup = $false
  foreach ($g in $byParent) {
    if ($g.Count -gt 1) {
      $dup = $true
      Res 'FAIL' 'process' "parent PID $($g.Name) started $($g.Count) tool servers: DUPLICATED tools (PIDs $((@($g.Group | ForEach-Object { $_.ProcessId })) -join ', '))"
      $g.Group | ForEach-Object { Res 'INFO' 'process' ("   PID $($_.ProcessId): " + (Hide-Secrets ($_.CommandLine -replace '\s+', ' '))) }
    }
  }
  foreach ($o in @($launchers | Where-Object { $_.Orphan })) { Res 'WARN' 'process' "orphaned tool server PID $($o.ProcessId) (its parent $($o.ParentProcessId) is gone); Remove-VideoProducer.ps1 -ClearOrphans can end it" }
  if (-not $dup -and -not ($launchers | Where-Object { $_.Orphan })) { Res 'PASS' 'process' 'one tool server per parent process; no orphans' }
}
# A Hermes backend started for a profile whose folder no longer exists is stale (it keeps old config in memory).
foreach ($b in @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '--profile\s+\S+\s+serve' })) {
  if ($b.CommandLine -match '--profile\s+(\S+)') {
    $pn = $Matches[1]
    if ($pn -ne 'default' -and -not (Test-Path (Join-Path $HermesHome "profiles\$pn"))) {
      Res 'WARN' 'process' "Hermes backend PID $($b.ProcessId) (started $($b.CreationDate)) uses --profile $pn but that profile folder does not exist; close Hermes, run .\review-tools\Stop-Hermes.ps1 -Apply to end what is left, and relaunch"
    }
  }
}

# ---- Ollama ---------------------------------------------------------------------------------
Write-Host ''
if ($SkipOllama) { Res 'INFO' 'ollama' 'skipped (-SkipOllama)' }
else {
  $tags = Get-OllamaApi '/api/tags'
  $ver = Get-OllamaApi '/api/version'
  if ($ver) { Res 'INFO' 'ollama' "server running, version $($ver.version)" }
  else { Res 'WARN' 'ollama' 'server not reachable on 127.0.0.1:11434 (open the Ollama app)' }
  if ($ver) {
    $names = @(); if ($tags) { $names = @($tags.models | ForEach-Object { $_.name }) }
    foreach ($m in 'devstral-small-2:hermes-static', 'devstral-small-2:hermes', 'gemma4:12b') { Want 'ollama' "model $m" ($names -contains $m) $true }
    $ps = Get-OllamaApi '/api/ps'
    if ($ps -and $ps.models) {
      $now = [DateTimeOffset]::Now
      $minsLeft = { param($m) try { ([DateTimeOffset]::Parse($m.expires_at) - $now).TotalMinutes } catch { $null } }
      $parts = foreach ($m in $ps.models) {
        $mins = & $minsLeft $m
        $when = if ($null -eq $mins) { '' } elseif ($mins -gt 525600) { ', stays loaded' } elseif ($mins -ge 120) { ", unloads in about $([math]::Round($mins / 60)) h" } else { ", unloads in about $([math]::Round($mins)) min" }
        '{0} ({1} GB{2})' -f $m.name, [math]::Round($m.size / 1GB, 1), $when
      }
      Res 'INFO' 'ollama' ('loaded now: ' + ($parts -join '; '))
      # Is the configured keep-alive actually in effect? Ollama reads OLLAMA_KEEP_ALIVE only when its server starts, so
      # a variable set afterwards changes nothing until Ollama is restarted. Judged on the chat model only: preparation
      # deliberately gives the vision model a short keep-alive so Resolve gets its memory back.
      $ka = [Environment]::GetEnvironmentVariable('OLLAMA_KEEP_ALIVE', 'User'); if (-not $ka) { $ka = [Environment]::GetEnvironmentVariable('OLLAMA_KEEP_ALIVE', 'Machine') }
      $chat = @($ps.models | Where-Object { $_.name -match 'devstral' })
      if ($ka -and $chat.Count) {
        $kaSeconds = if ($ka -match '^-') { -1 } elseif ($ka -match '^\d+(\.\d+)?$') { [double]$ka }
                     else { (([regex]::Matches($ka, '(\d+(\.\d+)?)(h|m|s)') | ForEach-Object { [double]$_.Groups[1].Value * @{ h = 3600; m = 60; s = 1 }[$_.Groups[3].Value] }) | Measure-Object -Sum).Sum }
        $shortest = ($chat | ForEach-Object { & $minsLeft $_ } | Where-Object { $null -ne $_ } | Measure-Object -Minimum).Minimum
        if (($kaSeconds -lt 0 -or $kaSeconds -ge 3600) -and $null -ne $shortest) {
          if ($shortest -lt 10) {
            Res 'WARN' 'ollama' "OLLAMA_KEEP_ALIVE is set to $ka but the loaded chat model unloads in about $([math]::Round($shortest)) min, so the RUNNING Ollama is not using it (it reads the variable only at start). Restart Ollama: quit it, confirm Get-Process llama-server lists nothing, reopen it, load the model again and re-run this check."
          } else { Res 'PASS' 'ollama' "keep-alive is in effect: the loaded chat model stays loaded about $([math]::Round($shortest / 60, 1)) h (OLLAMA_KEEP_ALIVE=$ka)" }
        }
      }
    } else { Res 'INFO' 'ollama' 'no model is loaded right now, so the keep-alive cannot be checked (load Devstral with a message or `ollama run`, then run this again)' }
  }
}
foreach ($n in 'OLLAMA_KEEP_ALIVE', 'OLLAMA_NUM_PARALLEL') {
  $v = [Environment]::GetEnvironmentVariable($n, 'User')
  if ($v) { Res 'INFO' 'env' "$n = $v (user variable)" }
}

# ---- GPU memory ---------------------------------------------------------------------------------
# Devstral is about 14 GB of weights and 24 GB loaded with its 65,536-token context (measured with `ollama ps`:
# 24.2 GB). If something else holds the GPU (another
# local model server, a stale llama-server, Resolve), Ollama answers "cudaMalloc failed: out of memory" and Hermes
# sits on "loading". Installed-state checks cannot see that, so look at it directly.
Write-Host ''
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { Res 'INFO' 'gpu' 'nvidia-smi not found, so GPU memory was not checked' }
else {
  $row = (& nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  if ($row -and ($row -split ',').Count -ge 3) {
    $p = $row -split ',' | ForEach-Object { $_.Trim() }
    $totalGB = [math]::Round([double]$p[1] / 1024, 1); $usedGB = [math]::Round([double]$p[2] / 1024, 1); $freeGB = [math]::Round($totalGB - $usedGB, 1)
    Res 'INFO' 'gpu' "$($p[0]): $usedGB GB used of $totalGB GB ($freeGB GB free)"
    if ($freeGB -lt 18) {
      Res 'WARN' 'gpu' "only $freeGB GB of GPU memory is free. Devstral needs about 14 GB plus working memory, so Ollama may fail to load it ('cudaMalloc failed: out of memory') and Hermes will sit on 'loading'. Free some memory: unload other local models, quit other GPU-heavy apps."
    } else { Res 'PASS' 'gpu' "$freeGB GB of GPU memory is free (Devstral needs about 14 GB plus working memory)" }
    # Likely holders: local model servers and Ollama's runner, which can outlive Ollama itself.
    $holders = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^(llama|ollama|lms|vllm|koboldcpp|llamafile)' -or $_.CommandLine -match '\.gguf|qwen' -and $_.Name -notmatch '^(powershell|pwsh|cmd|conhost)\.exe$' })
    foreach ($h in $holders) {
      # Resident memory (working set) understates a model server badly: the weights are mapped or live on the GPU.
      # The committed ("private") figure is the one that shows the footprint (a 27B model showed 1.1 GB resident
      # but 27.8 GB private).
      $privateGB = try { [math]::Round((Get-Process -Id $h.ProcessId -ErrorAction Stop).PrivateMemorySize64 / 1GB, 1) } catch { $null }
      $isHermesLocal = ($h.Name -match '^llama-server' -and $h.CommandLine -match '[\\/]hermes[\\/]')
      $label = if ($isHermesLocal) { "Hermes's own local-model server (not Ollama)" } else { 'possible GPU user' }
      $cmd = if ($h.CommandLine) { (Hide-Secrets ($h.CommandLine -replace '\s+', ' ')) } else { '' }
      if ($cmd.Length -gt 120) { $cmd = $cmd.Substring(0, 120) + ' ...' }
      $mem = if ($null -ne $privateGB) { "$privateGB GB committed, $([int]($h.WorkingSetSize / 1MB)) MB resident" } else { "$([int]($h.WorkingSetSize / 1MB)) MB resident" }
      $sev = if ($null -ne $privateGB -and $privateGB -ge 10) { 'WARN' } else { 'INFO' }
      $advice = if ($sev -eq 'WARN') { ' This is holding a large share of GPU memory; Devstral may not load beside it. Quit Hermes to stop it, and in the default profile choose a cloud model so it does not start again.' } else { '' }
      Res $sev 'gpu' ("${label}: PID $($h.ProcessId) $($h.Name), $mem.$advice $cmd")
    }
  } else { Res 'INFO' 'gpu' 'nvidia-smi gave no usable memory figures' }
}

# ---- Resolve (never removed by these tools) ---------------------------------------------------
Write-Host ''
$rmcp = 'C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe'
Res 'INFO' 'resolve' ($(if (Test-Path $rmcp) { 'DaVinci Resolve (ResolveMCP.exe) present; these tools never remove it' } else { 'ResolveMCP.exe not found' }))

Finish 'Installed'
