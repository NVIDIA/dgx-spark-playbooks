<#
.SYNOPSIS
  Remove Video Producer, or any part of it. Prints a PLAN by default; nothing changes until you add
  -Apply (and confirm).

.DESCRIPTION
  Pick a tier with -Scope, then fine-tune with -Remove (add components) and -Keep (subtract):

    -Scope Unregister   hide Video Producer from Hermes: its profile, its entries in the main Hermes
                        config, the skills junction, shortcuts. Models and tools stay installed.
    -Scope Agent        (default) Unregister + remove what the installer put in the checkout and its
                        own models: the setup/remove skills, .venv, ffmpeg, whisper, download cache,
                        installer settings, MiniLM, and the derived Devstral models. Ollama, the pulled
                        models and your data\ stay.
    -Scope Full         Agent + the pulled models (devstral-small-2, gemma4:12b), OLLAMA_KEEP_ALIVE and
                        the Ollama app itself.

  With -Remove and no -Scope, only the named components are removed. Run -List to see every component.
  Components that hold your work or are not Video Producer's are never in a tier: data (preparation
  caches, transcripts, outputs) and ollama-data (the whole ~\.ollama model folder). Name them to remove them.

  Hermes itself is an application and is never removed. DaVinci Resolve, Git, the NVIDIA driver, your
  footage and Resolve projects, and the checkout folder itself are never touched either.

  Hermes-side files are MOVED to a backup folder (default ~\vp-removed-<time>). The backup can hold
  credentials: add -Purge to delete it at the end.

  Confirmation: you type REMOVE (or DELETE when the plan includes anything outside the Agent tier, such as
  models, Ollama or your data). -ConfirmWord lets a caller supply the word non-interactively, but ONLY for
  the Agent-tier components, which can be re-created by running the installer again. Anything shared or
  holding data must be confirmed by typing in PowerShell.

  Hermes must be closed first. The script refuses while Hermes or its tool servers run (its background
  service can run inside python.exe and keep files open after the window closes). -StopHermes ends them
  after you confirm. -ClearOrphans ends tool servers whose parent is gone. -ApplyAfterExit starts a
  detached helper that waits for Hermes to exit and then applies (used by the /video-producer-remove skill).

.EXAMPLE
  .\Remove-VideoProducer.ps1 -List
  .\Remove-VideoProducer.ps1                                   # plan for the Agent tier
  .\Remove-VideoProducer.ps1 -Scope Unregister -Apply          # hide it from Hermes, keep everything installed
  .\Remove-VideoProducer.ps1 -Scope Agent -Keep ffmpeg,whisper -Apply
  .\Remove-VideoProducer.ps1 -Remove ollama -Apply             # only the Ollama app
  .\Remove-VideoProducer.ps1 -Scope Full -Apply                # everything Video Producer needs, except Hermes
#>
param(
  [ValidateSet('Unregister', 'Agent', 'Full')][string]$Scope,
  [string[]]$Remove,
  [string[]]$Keep,
  [switch]$List,
  [switch]$Apply,
  [switch]$IncludeData,          # same as -Remove data
  [switch]$IncludePulledModels,  # same as -Remove devstral,gemma
  [switch]$ClearOrphans,
  [switch]$StopHermes,
  [switch]$Purge,
  [switch]$SkipOllamaModels,     # leave Ollama's models alone even if selected
  [switch]$SkipProcessCheck,     # skip the "nothing is running" pre-flight; automation/tests only
  [string]$ConfirmWord,
  [switch]$ApplyAfterExit,
  [int]$WaitForHermesExitMinutes = 0,   # used by the detached helper
  [switch]$NoNotify,
  [string]$Repo,
  [string]$HermesHome,
  [string]$BackupRoot
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'VpCommon.ps1')
. (Join-Path $PSScriptRoot 'VpComponents.ps1')

$HermesHome = Find-HermesHome $HermesHome
$Repo = Find-Repo $Repo $HermesHome ($PSBoundParameters.ContainsKey('Repo'))
# Refuse a selected bundle that does not own this home's registration.
foreach ($SkillName in 'video-producer-setup', 'video-producer-remove') {
  $Marker = Join-Path $HermesHome "skills\$SkillName\project-root.txt"
  if ($Repo -and (Test-Path -LiteralPath $Marker)) {
    $RegisteredRoot = [IO.File]::ReadAllText($Marker).Trim()
    if ($RegisteredRoot -and ([IO.Path]::GetFullPath($RegisteredRoot).TrimEnd('\') -ne [IO.Path]::GetFullPath($Repo).TrimEnd('\'))) {
      throw "This Hermes home is registered to another checkout: $RegisteredRoot. Run removal from that checkout with its explicit -Repo path, or select the Hermes home belonging to this bundle."
    }
  }
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
if (-not $BackupRoot) { $BackupRoot = Join-Path $env:USERPROFILE "vp-removed-$stamp" }
$Remove = @(Split-VpList $Remove); $Keep = @(Split-VpList $Keep)
# -Scope defaults to Agent, unless only specific components were named with -Remove.
$tier = if ($PSBoundParameters.ContainsKey('Scope')) { $Scope } elseif ($Remove.Count) { '' } else { 'Agent' }

$ctx = Get-VpContext $Repo $HermesHome (-not $SkipOllamaModels)

# ---- -List -----------------------------------------------------------------------------------
if ($List) {
  Say 'Components (Hermes itself is never removed):' Cyan
  foreach ($id in $script:VpAllComponents) {
    $tier = if ($script:VpTierUnregister -contains $id) { 'Unregister+' } elseif ($script:VpTierAgent -contains $id) { 'Agent+' } elseif ($script:VpTierFull -contains $id) { 'Full' } else { 'by name only' }
    $t = Test-VpComponent $id $ctx
    $state = if ($null -eq $t.Present) { 'unknown' } elseif ($t.Present) { 'present' } else { 'absent' }
    $size = if ($t.GB -ge 0.1) { '{0} GB' -f $t.GB } else { '' }
    Write-Host ('{0,-17} {1,-13} {2,-8} {3,8}  {4}' -f $id, $tier, $state, $size, $script:VpLabels[$id])
  }
  Write-Host ''
  Say 'Tiers: Unregister+ is in all three scopes; Agent+ is in Agent and Full. Components marked "by name only" are removed only if you name them.' Gray
  exit 0
}

$selection = @(Resolve-VpSelection $tier $Remove $Keep $IncludeData.IsPresent $IncludePulledModels.IsPresent)
if ($selection.Count -eq 0) { Say 'Nothing selected. Use -Scope or -Remove (see -List).' Yellow; exit 0 }
$reversibleOnly = Test-VpReversibleOnly $selection
$word = if ($reversibleOnly) { 'REMOVE' } else { 'DELETE' }

$plan = New-Object System.Collections.ArrayList
$log = New-Object System.Collections.ArrayList
$notes = New-Object System.Collections.ArrayList
# Each step is a script block that receives its inputs as parameters (no closures, so the helper
# functions from VpCommon.ps1 stay visible inside it).
# $LockPath: the folder to ask Windows about when a step fails with "being used by another process" (defaults
# to Detail, which is a path for most steps but a description for a few).
function Add-Item([string]$Component, [string]$Name, [string]$Detail, [double]$GB, [scriptblock]$Run, [object[]]$Arguments = @(), [string]$LockPath = '') {
  [void]$plan.Add([pscustomobject]@{ Component = $Component; Name = $Name; Detail = $Detail; GB = $GB; Run = $Run; Arguments = $Arguments; LockPath = $LockPath })
}

Say ("Selection   : " + ($selection -join ', ')) Cyan
Say "Hermes home : $HermesHome"
Say ("Checkout    : " + $(if ($Repo) { $Repo } else { '(not found; checkout-local items will be skipped)' }))
Say "Backup folder (if applying): $BackupRoot"
Write-Host ''

# ---- build the plan -------------------------------------------------------------------------
$vp = @(Get-VpProcesses $Repo)
$orphans = @($vp | Where-Object { $_.Orphan })
if ($ClearOrphans -and $orphans.Count) {
  $kill = @(Get-ProcessTree ([int[]]($orphans | ForEach-Object { $_.ProcessId })))
  Add-Item 'processes' 'End orphaned tool servers' ("PIDs " + ($kill -join ', ') + ' (parent already gone)') 0 {
    param($ids) foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
  } @(, $kill)
}

foreach ($id in $selection) {
  $t = Test-VpComponent $id $ctx
  if ($null -eq $t.Present) {
    [void]$notes.Add($(if ($SkipOllamaModels) { "$id : skipped (-SkipOllamaModels)." } else { "$id : cannot tell (Ollama is not reachable). Open Ollama and re-run to include it." }))
    continue
  }
  if (-not $t.Present) { continue }
  switch ($id) {
    'config' {
      Add-Item $id 'Edit main config.yaml (backup first)' ($t.Detail) 0 {
        New-Item -ItemType Directory -Force $BackupRoot | Out-Null
        Copy-Item $ctx.ConfigPath (Join-Path $BackupRoot 'config.yaml')
        Write-Lines $ctx.ConfigPath (Remove-VpFromConfigLines (Read-Lines $ctx.ConfigPath) 'video_producer' $Repo)
        $check = Read-Lines $ctx.ConfigPath
        if (@(Get-YamlChildKeys $check 'mcp_servers') -contains 'video_producer') {
          Copy-Item (Join-Path $BackupRoot 'config.yaml') $ctx.ConfigPath -Force
          throw 'config.yaml edit did not take effect; original restored.'
        }
      }
    }
    'junction' { Add-Item $id 'Remove the .agents\skills junction (link only)' $t.Detail 0 { param($p) [IO.Directory]::Delete($p) } @($t.Detail) }
    'shortcuts' { Add-Item $id 'Delete Video Producer shortcuts' $t.Detail 0 { param($files) $files | Remove-Item -Force } @(, @(Get-VpShortcuts)) }
    'profile' {
      Add-Item $id 'Move the Video Producer profile to backup' $t.Detail $t.GB {
        New-Item -ItemType Directory -Force (Join-Path $BackupRoot 'profiles') | Out-Null
        Move-Item $ctx.ProfileDir (Join-Path $BackupRoot 'profiles\video-producer')
      }
    }
    'skills' {
      Add-Item $id 'Move the setup and remove skills to backup' $t.Detail 0 {
        New-Item -ItemType Directory -Force (Join-Path $BackupRoot 'skills') | Out-Null
        foreach ($n in 'video-producer-setup', 'video-producer-remove') {
          $p = Join-Path $ctx.HermesHome "skills\$n"
          if (Test-Path $p) { Move-Item $p (Join-Path $BackupRoot "skills\$n") }
        }
      }
    }
    { $_ -in 'derived-models', 'devstral', 'gemma' } {
      $names = @($t.Detail -split ',\s*')
      Add-Item $id "Remove Ollama models ($id)" $t.Detail 0 { param($models) foreach ($m in $models) { Remove-OllamaModel $m } } @(, $names)
    }
    'minilm' { Add-Item $id 'Delete the MiniLM embedding model cache' $t.Detail $t.GB { param($p) Remove-PathSafe $p } @($t.Detail) }
    'venv' {
      foreach ($n in @($t.Detail -split ',\s*')) {
        $p = Join-Path $Repo $n
        Add-Item $id "Delete $n (in the checkout)" $p (Get-DirGB $p) { param($path) Remove-PathSafe $path } @($p)
      }
    }
    { $_ -in 'ffmpeg', 'whisper', 'downloads' } { Add-Item $id "Delete $($t.Detail.Replace("$Repo\", ''))" $t.Detail $t.GB { param($p) Remove-PathSafe $p } @($t.Detail) }
    'tools-other' {
      foreach ($n in @($t.Detail -split ',\s*')) {
        $p = Join-Path $Repo $n
        Add-Item $id "Delete $n (in the checkout)" $p (Get-DirGB $p) { param($path) Remove-PathSafe $path } @($p)
      }
    }
    'project-settings' {
      Add-Item $id 'Remove the settings the installer wrote' $t.Detail 0 {
        # Each part is tried on its own, so one failure neither hides the others nor skips them.
        $problems = @()
        foreach ($part in @(
            @{ Name = '.env keys';              Do = { Remove-VpEnvKeys (Join-Path $Repo '.env') } },
            @{ Name = 'model_config.json keys'; Do = { Remove-VpModelConfigKeys (Join-Path $Repo 'data\model_config.json') } },
            @{ Name = 'data\setup';             Do = { Remove-PathSafe (Join-Path $Repo 'data\setup') } })) {
          try { & $part.Do }
          catch {
            Start-Sleep -Seconds 2                       # a file may be briefly held (antivirus, an exiting process)
            try { & $part.Do } catch { $problems += "$($part.Name): $($_.Exception.Message)" }
          }
        }
        if ($problems.Count) { throw ('could not remove: ' + ($problems -join '; ')) }
      } @() (Join-Path $Repo 'data\setup')
    }
    'data' { Add-Item $id 'Delete the checkout data folder (preparation caches, transcripts, outputs)' $t.Detail $t.GB { param($p) Remove-PathSafe $p } @($t.Detail) }
    'keep-alive' { Add-Item $id 'Remove the user variable OLLAMA_KEEP_ALIVE' $t.Detail 0 { [Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE', $null, 'User') } }
    'ollama' {
      $ou = @(Find-Uninstaller '^Ollama')
      foreach ($u in $ou) {
        Add-Item $id "Run the registered uninstaller for $($u.DisplayName)" $u.UninstallString 0 {
          param($cmdline)
          Get-Process -Name 'ollama*', 'llama-server*' -ErrorAction SilentlyContinue | Stop-Process -Force
          Start-Process cmd.exe -ArgumentList '/c', $cmdline -Wait
        } @($u.UninstallString)
      }
      if (Test-Path $ctx.OllamaDir) {
        Add-Item $id 'Stop Ollama and delete its program folder' $ctx.OllamaDir $t.GB {
          Get-Process -Name 'ollama*', 'llama-server*' -ErrorAction SilentlyContinue | Stop-Process -Force
          Start-Sleep -Seconds 2
          Remove-PathSafe $ctx.OllamaDir
          $up = [Environment]::GetEnvironmentVariable('Path', 'User')
          if ($up) { [Environment]::SetEnvironmentVariable('Path', ((($up -split ';') | Where-Object { $_ -and $_.TrimEnd('\') -ne $ctx.OllamaDir }) -join ';'), 'User') }
        }
      } elseif (-not $ou.Count) {
        Add-Item $id 'Stop the running Ollama processes' $t.Detail 0 { Get-Process -Name 'ollama*', 'llama-server*' -ErrorAction SilentlyContinue | Stop-Process -Force }
      }
    }
    'ollama-data' {
      Add-Item $id 'Delete ALL Ollama models and data (~\.ollama)' $t.Detail $t.GB {
        Get-Process -Name 'ollama*', 'llama-server*' -ErrorAction SilentlyContinue | Stop-Process -Force
        Start-Sleep -Seconds 1
        Remove-PathSafe $ctx.OllamaData
      }
    }
  }
}
if ($Repo -and (@($selection | Where-Object { $_ -in 'ffmpeg', 'whisper', 'downloads', 'tools-other' }).Count)) {
  Add-Item 'tools-other' 'Remove the vendor folder if it is now empty' (Join-Path $Repo 'vendor') 0 {
    $v = Join-Path $Repo 'vendor'
    if ((Test-Path $v) -and -not (Get-ChildItem $v -Force)) { Remove-Item $v -Force }
  }
}
if ($Repo -and ($selection -contains 'data') -eq $false -and (Test-Path (Join-Path $Repo 'data')) -and $selection.Count) {
  Write-Host ("KEEPING data\ ({0} GB: preparation caches, transcripts, outputs). Name it with -Remove data to delete it." -f (Get-DirGB (Join-Path $Repo 'data'))) -ForegroundColor Green
}
foreach ($n in $notes) { Say "NOTE: $n" Yellow }

# ---- show the plan ---------------------------------------------------------------------------
if ($plan.Count -eq 0) { Say 'Nothing to remove for this selection. (Run Check-VideoProducer.ps1 to see the current state.)' Green; exit 0 }
Say 'PLAN' Cyan
$i = 0; $totalGB = 0.0
foreach ($it in $plan) {
  $i++; $totalGB += $it.GB
  $size = if ($it.GB -ge 0.1) { ('  [{0} GB]' -f $it.GB) } else { '' }
  Write-Host ("{0,2}. {1}{2}" -f $i, $it.Name, $size)
  Write-Host ("      " + $it.Detail) -ForegroundColor DarkGray
}
Write-Host ''
Say ("About {0:N1} GB is affected." -f $totalGB)
if (-not $reversibleOnly) { Say 'This includes shared tools, models or your data. They must be re-downloaded or reinstalled to use them again.' Yellow }
Say 'Never touched: Hermes, DaVinci Resolve, Git, the NVIDIA driver, footage, Resolve projects, the checkout folder itself.' Gray

if (-not $Apply) {
  Write-Host ''
  Say 'PLAN ONLY: nothing was changed. Add -Apply to carry it out.' Green
  exit 0
}

# ---- confirmation rules ----------------------------------------------------------------------
if ($ConfirmWord) {
  if (-not $reversibleOnly) {
    Say "-ConfirmWord is only accepted for components that can be re-created by running the installer again. This plan includes shared tools, models or your data, so you must confirm it yourself: run the same command in PowerShell without -ConfirmWord and type $word. Nothing was changed." Red
    exit 2
  }
  if ($ConfirmWord -cne $word) { Say "-ConfirmWord must be $word. Nothing was changed." Red; exit 2 }
}
if ($ApplyAfterExit) {
  if (-not $ConfirmWord) { Say '-ApplyAfterExit needs -ConfirmWord (the helper runs unattended) and only works for the Agent tier. Nothing was changed.' Red; exit 2 }
  New-Item -ItemType Directory -Force $BackupRoot | Out-Null
  $fwd = @('-Apply', '-ConfirmWord', $ConfirmWord, '-Repo', "`"$Repo`"", '-HermesHome', "`"$HermesHome`"", '-BackupRoot', "`"$BackupRoot`"", '-WaitForHermesExitMinutes', '30')
  if ($PSBoundParameters.ContainsKey('Scope')) { $fwd += @('-Scope', $Scope) }
  if ($Remove.Count) { $fwd += @('-Remove', ($Remove -join ',')) }
  if ($Keep.Count) { $fwd += @('-Keep', ($Keep -join ',')) }
  foreach ($sw in 'ClearOrphans', 'SkipOllamaModels', 'NoNotify', 'SkipProcessCheck', 'IncludeData', 'IncludePulledModels', 'Purge') { if ($PSBoundParameters.ContainsKey($sw)) { $fwd += "-$sw" } }
  $cmd = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" ' + ($fwd -join ' ')
  [IO.File]::WriteAllText((Join-Path $BackupRoot 'status.txt'), "Waiting for Hermes to exit (up to 30 minutes), then removing: $($selection -join ', ')`r`nStarted $(Get-Date)`r`n")
  # Win32_Process.Create starts the helper outside this process's job object, so it survives Hermes closing.
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
  if ($r.ReturnValue -ne 0) { Say "Could not start the background helper (code $($r.ReturnValue))." Red; exit 1 }
  Say "A background helper (PID $($r.ProcessId)) will wait for Hermes to exit, then remove: $($selection -join ', ')." Green
  Say "Close Hermes now, then run .\review-tools\Stop-Hermes.ps1 -Apply to be sure nothing is left running (the helper waits for that). Progress and the result: $BackupRoot\status.txt and removal-log.txt." Green
  exit 0
}

# ---- pre-flight: nothing may be running -------------------------------------------------------------
Write-Host ''
$hermesFree = @('derived-models', 'devstral', 'gemma', 'keep-alive', 'ollama', 'ollama-data', 'minilm')
$needsHermesClosed = @($selection | Where-Object { $hermesFree -notcontains $_ }).Count -gt 0
$deadline = (Get-Date).AddMinutes($WaitForHermesExitMinutes)
function Get-Blockers {
  $h = @(); if ($needsHermesClosed -and -not $SkipProcessCheck) { $h = @(Get-HermesProcesses $HermesHome) }
  $l = @(); if ($needsHermesClosed -and -not $SkipProcessCheck) { $l = @(Get-VpProcesses $Repo | Where-Object { -not $_.Orphan }) }
  $o = @(); if (-not $SkipProcessCheck) { $o = @(Get-VpProcesses $Repo | Where-Object { $_.Orphan }) }
  @{ Hermes = $h; Live = $l; Orphans = $o }
}
$b = Get-Blockers
while ($WaitForHermesExitMinutes -gt 0 -and ($b.Hermes.Count -or $b.Live.Count) -and -not $StopHermes -and (Get-Date) -lt $deadline) {
  Start-Sleep -Seconds 5; $b = Get-Blockers
}
$hermesRunning = $b.Hermes
if ($hermesRunning.Count -and -not $StopHermes) {
  Say "Hermes is still running ($($hermesRunning.Count) process(es)). Its background service can run inside python.exe and keep files open even after the window is closed:" Red
  $hermesRunning | Format-Table ProcessId, Name, Started, ExecutablePath -AutoSize -Wrap | Out-String | Write-Host
  Say "Close Hermes and run .\review-tools\Stop-Hermes.ps1 -Apply (or add -StopHermes here to end these processes after you confirm), then run this again. Nothing was changed." Red
  if ($WaitForHermesExitMinutes -gt 0) {
    New-Item -ItemType Directory -Force $BackupRoot | Out-Null
    [IO.File]::WriteAllText((Join-Path $BackupRoot 'status.txt'), "Timed out waiting for Hermes to exit. Nothing was removed.`r`n$(Get-Date)`r`n")
  }
  exit 1
}
if ($b.Live.Count -and -not $StopHermes) {
  Say "Tool/prep processes are still running (PIDs $((($b.Live | ForEach-Object { $_.ProcessId })) -join ', ')). Finish or stop the job and quit Hermes, then run again. Nothing was changed." Red
  exit 1
}
if ($b.Orphans.Count -and -not $ClearOrphans) {
  Say "Orphaned tool servers exist (PIDs $((($b.Orphans | ForEach-Object { $_.ProcessId })) -join ', ')). Re-run with -ClearOrphans to end them. Nothing was changed." Red
  exit 1
}

if (-not $ConfirmWord) {
  $ans = Read-Host "Type $word to carry out the plan above (anything else cancels)"
  if ($ans -cne $word) { Say 'Cancelled. Nothing was changed.' Green; exit 0 }
}

# ---- run -----------------------------------------------------------------------------------
New-Item -ItemType Directory -Force $BackupRoot | Out-Null
if ($StopHermes -and $hermesRunning.Count) {
  Say "Ending $($hermesRunning.Count) Hermes process(es) ..." Yellow
  foreach ($id in (Get-ProcessTree ([int[]]($hermesRunning | ForEach-Object { $_.ProcessId })))) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
  Start-Sleep -Seconds 3
}
$failed = 0; $n = 0
foreach ($it in $plan) {
  $n++
  Write-Host ("[{0}/{1}] {2}" -f $n, $plan.Count, $it.Name) -ForegroundColor Cyan
  $stepArgs = @($it.Arguments)   # splat with @name (not @(...)), so each element becomes its own argument
  try { & $it.Run @stepArgs; [void]$log.Add("OK    $($it.Name) :: $($it.Detail)") }
  catch {
    $failed++; Say ("   FAILED: " + $_.Exception.Message) Red; [void]$log.Add("FAIL  $($it.Name) :: $($_.Exception.Message)")
    $lockWhere = if ($it.LockPath) { $it.LockPath } else { $it.Detail }
    if ($_.Exception.Message -match 'being used by another process' -and (Test-Path $lockWhere)) {
      $holders = @(Find-FolderHolders $lockWhere)
      if ($holders.Count) {
        Say "   Programs holding that folder:" Yellow
        foreach ($h in $holders) {
          $ci = Get-CimInstance Win32_Process -Filter "ProcessId=$($h.ProcessId)" -ErrorAction SilentlyContinue
          Say ("     PID {0} {1}: {2}" -f $h.ProcessId, $ci.Name, $h.Why) Yellow
          if ($ci) {
            Say ("         started {0}, parent PID {1}" -f $ci.CreationDate, $ci.ParentProcessId) DarkYellow
            Say ("         program : {0}" -f $ci.ExecutablePath) DarkYellow
            $shown = Hide-Secrets $ci.CommandLine
            Say ("         command : {0}" -f ($(if ($shown.Length -gt 200) { $shown.Substring(0, 200) + ' ...' } else { $shown }))) DarkYellow
          }
        }
        Say "   If that is Hermes's background service, close Hermes and run .\review-tools\Stop-Hermes.ps1 -Apply (or end that PID yourself), then run this again." Yellow
        [void]$log.Add("      holders: " + (($holders | ForEach-Object { "$($_.ProcessId) $($_.Why)" }) -join '; '))
      } else {
        Say "   No program was found with files open in it. A process whose working directory is that folder (a terminal opened there) or a file-explorer window can still block the move, and Windows does not list those. Close any such window and run again." Yellow
      }
    }
  }
}
Write-Lines (Join-Path $BackupRoot 'removal-log.txt') ([string[]](@("Selection: $($selection -join ', ')", "Time: $stamp", '') + $log))

# ---- verify what we just did ---------------------------------------------------------------
Write-Host ''
Say 'Verifying with Check-VideoProducer.ps1 ...' Cyan
$checkArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'Check-VideoProducer.ps1'), '-Absent', ($selection -join ','), '-HermesHome', $HermesHome)
if ($Repo) { $checkArgs += @('-Repo', $Repo) }
if ($SkipOllamaModels) { $checkArgs += '-SkipOllama' }
$checkOut = & powershell.exe @checkArgs
$checkExit = $LASTEXITCODE
$checkOut | ForEach-Object { Write-Host $_ }

Write-Host ''
if ($Purge -and $ConfirmWord) {
  Say "-Purge needs you to type DELETE yourself, so the backup was kept at $BackupRoot" Yellow
} elseif ($Purge) {
  if ((Read-Host "Type DELETE to permanently delete the backup folder $BackupRoot (it may hold Hermes credentials)") -ceq 'DELETE') { Remove-PathSafe $BackupRoot; Say 'Backup deleted.' Yellow }
  else { Say "Backup kept at $BackupRoot" Green }
} else { Say "Backup and log kept at $BackupRoot (delete it when you are satisfied; it may hold Hermes credentials)." Green }

$summary = if ($failed -or $checkExit) { "Finished with problems: $failed step(s) failed, verification exit $checkExit. See $BackupRoot\removal-log.txt." } else { 'Done. Verification passed.' }
if ($WaitForHermesExitMinutes -gt 0) {
  [IO.File]::WriteAllText((Join-Path $BackupRoot 'status.txt'), "$summary`r`n$(Get-Date)`r`n")
  # msg.exe shows a notice in the user's session and returns at once. (A message box could land on an
  # invisible desktop when the helper is started through WMI and would block forever.)
  if (-not $NoNotify -and (Get-Command msg.exe -ErrorAction SilentlyContinue)) {
    try { & msg.exe '*' /TIME:600 "Video Producer removal: $summary" } catch {}
  }
}
if ($failed -or $checkExit) { Say $summary Red; exit 1 }
Say $summary Green
