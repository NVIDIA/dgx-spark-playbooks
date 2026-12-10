# Shared helpers for Check-VideoProducer.ps1 and Remove-VideoProducer.ps1 (dot-sourced; not run directly).
# ASCII only on purpose: Windows PowerShell 5.1 reads BOM-less files as ANSI.

function Say($m, $c = 'Gray') { Write-Host $m -ForegroundColor $c }

# Command lines are pasted into chats and bug reports. Some processes carry secrets on them (a local model server
# started with --api-key, for example), so redact the value that follows a secret-looking option before printing.
function Hide-Secrets([string]$Text) {
  if (-not $Text) { return $Text }
  [regex]::Replace($Text, '(?i)(--?(?:api[-_]?key|token|password|passwd|secret|auth\w*)[ =])("[^"]*"|\S+)', '$1***')
}

function Find-HermesHome([string]$Explicit) {
  if ($Explicit) { return $Explicit }
  if ($env:HERMES_HOME) { return $env:HERMES_HOME }
  return (Join-Path $env:LOCALAPPDATA 'hermes')
}

# The checkout is found, in order, from: -Repo; the setup skill's project-root.txt (the checkout Hermes
# actually uses); the checkout these scripts sit in (review-tools\ is inside the repo); common locations.
function Find-Repo([string]$Explicit, [string]$HermesHome, [bool]$ExplicitSupplied = $false) {
  if ($ExplicitSupplied -or $Explicit) {
    if ([string]::IsNullOrWhiteSpace($Explicit) -or -not (Test-Path -LiteralPath (Join-Path $Explicit 'deploy\install.ps1') -PathType Leaf)) {
      throw "Invalid explicit -Repo '$Explicit': expected a checkout containing deploy\install.ps1."
    }
    return (Resolve-Path -LiteralPath $Explicit -ErrorAction Stop).Path.TrimEnd('\')
  }
  $cands = @()
  $marker = Join-Path $HermesHome 'skills\video-producer-setup\project-root.txt'
  if (Test-Path $marker) { $cands += [IO.File]::ReadAllText($marker).Trim() }
  $cands += (Split-Path $PSScriptRoot -Parent)
  $cands += 'D:\Video-Producer-Agent', 'C:\Video-Producer-Agent'
  foreach ($c in $cands) {
    if ($c -and (Test-Path (Join-Path $c 'deploy\install.ps1'))) { return (Resolve-Path $c).Path.TrimEnd('\') }
  }
  return $null
}

function Get-DirGB([string]$Path) {
  if (-not (Test-Path $Path)) { return 0 }
  $s = (Get-ChildItem $Path -Recurse -Force -ErrorAction SilentlyContinue | Where-Object { -not $_.PSIsContainer } | Measure-Object Length -Sum).Sum
  [math]::Round(([double]$s) / 1GB, 1)
}

function Test-IsLink([string]$Path) {
  $i = Get-Item $Path -Force -ErrorAction SilentlyContinue
  [bool]($i -and ($i.Attributes -band [IO.FileAttributes]::ReparsePoint))
}

# Delete a path. A junction/symlink is removed as a link only, never followed into its target.
function Remove-PathSafe([string]$Path) {
  if (-not (Test-Path $Path)) { return }
  if (Test-IsLink $Path) { [IO.Directory]::Delete($Path); return }
  # Unlink any junctions inside first so a recursive delete cannot reach their targets.
  Get-ChildItem $Path -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue |
    Sort-Object { $_.FullName.Length } -Descending | ForEach-Object { try { [IO.Directory]::Delete($_.FullName) } catch {} }
  Remove-Item $Path -Recurse -Force
}

# ---- Video Producer tool/prep processes -----------------------------------------------------
function Get-VpProcesses([string]$Repo) {
  $all = @(Get-CimInstance Win32_Process)
  $ids = @{}; $all | ForEach-Object { $ids[[int]$_.ProcessId] = $true }
  $all | Where-Object {
    $_.CommandLine -match 'run_mcp\.py|mcp_server\.py|[\\/]tools[\\/]prep\.py' -and
    (-not $Repo -or $_.CommandLine -like "*$Repo*")
  } | ForEach-Object {
    [pscustomobject]@{ ProcessId = $_.ProcessId; ParentProcessId = $_.ParentProcessId
                       Orphan = (-not $ids.ContainsKey([int]$_.ParentProcessId)); CommandLine = $_.CommandLine }
  }
}

# ---- Ollama ---------------------------------------------------------------------------------
function Get-OllamaApi([string]$Path) {
  try { Invoke-RestMethod "http://127.0.0.1:11434$Path" -TimeoutSec 4 } catch { $null }
}

# ---- minimal YAML text helpers (no YAML library needed; edits are line-based and re-checked) ---
function Get-YamlBlock([string[]]$Lines, [string]$Key) {
  # Returns @{ Start; End } for the top-level block "Key:" (End = last line index belonging to it), or $null.
  $start = -1
  for ($i = 0; $i -lt $Lines.Count; $i++) { if ($Lines[$i] -match "^$([regex]::Escape($Key)):\s*(#.*)?$") { $start = $i; break } }
  if ($start -lt 0) { return $null }
  $end = $start
  for ($j = $start + 1; $j -lt $Lines.Count; $j++) {
    if ($Lines[$j] -match '^\S' -and $Lines[$j] -notmatch '^\s*#') { break }
    if ($Lines[$j].Trim() -ne '') { $end = $j }
  }
  @{ Start = $start; End = $end }
}

function Get-YamlChildKeys([string[]]$Lines, [string]$Key) {
  $b = Get-YamlBlock $Lines $Key; if (-not $b) { return @() }
  $indent = $null; $keys = @()
  for ($i = $b.Start + 1; $i -le $b.End; $i++) {
    if ($Lines[$i] -match '^(\s+)([^\s#-][^:]*):\s*(.*)$') {
      if ($null -eq $indent) { $indent = $Matches[1].Length }
      if ($Matches[1].Length -eq $indent) { $keys += $Matches[2].Trim("'", '"') }
    }
  }
  $keys
}

function Get-TrustedDirs([string[]]$Lines) {
  $b = Get-YamlBlock $Lines 'skills'; if (-not $b) { return @() }
  $dirs = @(); $in = $false
  for ($i = $b.Start + 1; $i -le $b.End; $i++) {
    if ($Lines[$i] -match '^\s+trusted_project_dirs:\s*$') { $in = $true; continue }
    if ($in) {
      if ($Lines[$i] -match "^\s+-\s*['""]?(.+?)['""]?\s*$") { $dirs += $Matches[1] }
      elseif ($Lines[$i].Trim() -ne '') { $in = $false }
    }
  }
  $dirs
}

# Remove mcp_servers.<name> and any trusted_project_dirs entry equal to $Repo. Returns the new lines.
function Remove-VpFromConfigLines([string[]]$Lines, [string]$ServerName, [string]$Repo) {
  $L = New-Object System.Collections.ArrayList; $L.AddRange($Lines)

  $b = Get-YamlBlock ([string[]]$L) 'mcp_servers'
  if ($b) {
    $childIndent = $null; $cs = -1; $ce = -1
    for ($i = $b.Start + 1; $i -le $b.End; $i++) {
      if ($L[$i] -match '^(\s+)([^\s#-][^:]*):') {
        if ($null -eq $childIndent) { $childIndent = $Matches[1].Length }
        if ($Matches[1].Length -eq $childIndent) {
          if ($cs -ge 0 -and $ce -lt 0) { $ce = $i - 1 }
          if ($Matches[2].Trim("'", '"') -eq $ServerName) { $cs = $i }
        }
      }
    }
    if ($cs -ge 0) {
      if ($ce -lt 0) { $ce = $b.End }
      $L.RemoveRange($cs, $ce - $cs + 1)
      $b = Get-YamlBlock ([string[]]$L) 'mcp_servers'
      $left = @(Get-YamlChildKeys ([string[]]$L) 'mcp_servers')
      if ($b -and $left.Count -eq 0) { $L.RemoveRange($b.Start + 1, $b.End - $b.Start); $L[$b.Start] = 'mcp_servers: {}' }
    }
  }

  $b = Get-YamlBlock ([string[]]$L) 'skills'
  if ($b -and $Repo) {
    $norm = { param($p) ($p -replace '/', '\').TrimEnd('\').ToLower() }
    for ($i = $b.End; $i -gt $b.Start; $i--) {
      if ($L[$i] -match "^\s+-\s*['""]?(.+?)['""]?\s*$" -and (& $norm $Matches[1]) -eq (& $norm $Repo)) { $L.RemoveAt($i) }
    }
    $b = Get-YamlBlock ([string[]]$L) 'skills'
    if ($b) {
      for ($i = $b.Start + 1; $i -le $b.End; $i++) {
        if ($L[$i] -match '^(\s+)trusted_project_dirs:\s*$') {
          $nextIsItem = ($i + 1 -le $b.End) -and ($L[$i + 1] -match '^\s+-\s')
          if (-not $nextIsItem) { $L[$i] = $Matches[1] + 'trusted_project_dirs: []' }
        }
      }
    }
  }
  [string[]]$L
}

# ---- text I/O without encoding surprises -----------------------------------------------------
# Windows PowerShell 5.1 reads BOM-less files as ANSI and Set-Content -Encoding UTF8 adds a BOM,
# which would corrupt non-ASCII comments and can break a YAML parser. Use these for config files.
function Read-Lines([string]$Path) { [string[]][IO.File]::ReadAllLines($Path, (New-Object Text.UTF8Encoding($false))) }
function Write-Lines([string]$Path, [string[]]$Lines) { [IO.File]::WriteAllLines($Path, $Lines, (New-Object Text.UTF8Encoding($false))) }

# ---- processes -------------------------------------------------------------------------------
# The given PIDs plus every process descended from them (Windows does not kill children with a parent).
function Get-ProcessTree([int[]]$Roots) {
  $all = @(Get-CimInstance Win32_Process)
  $set = New-Object 'System.Collections.Generic.HashSet[int]'
  foreach ($r in $Roots) { [void]$set.Add($r) }
  do {
    $added = $false
    foreach ($p in $all) {
      if ($set.Contains([int]$p.ParentProcessId) -and -not $set.Contains([int]$p.ProcessId)) { [void]$set.Add([int]$p.ProcessId); $added = $true }
    }
  } while ($added)
  @($set)
}

# ---- registered uninstallers (apps installed with a normal setup program) -------------------------
function Find-Uninstaller([string]$NamePattern) {
  $keys = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
          'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'
  Get-ItemProperty $keys -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -match $NamePattern -and $_.UninstallString } |
    Select-Object DisplayName, DisplayVersion, UninstallString, QuietUninstallString
}

# ---- Hermes processes, by name OR command line ------------------------------------------------
# Hermes's background service can run inside python.exe (the Hermes executable is just an argument), so
# matching process names alone misses it, and it can hold a profile folder open after the window closed.
function Get-HermesProcesses([string]$HermesHome) {
  $all = @(Get-CimInstance Win32_Process)
  $homePrefix = if ($HermesHome) { $HermesHome.TrimEnd('\') + '\' } else { $null }
  $self = New-Object 'System.Collections.Generic.HashSet[int]'
  $id = [int]$PID
  while ($id -gt 0 -and $self.Add($id)) {                       # this script and its ancestors are never "Hermes"
    $p = $all | Where-Object { [int]$_.ProcessId -eq $id } | Select-Object -First 1
    if (-not $p) { break }
    $id = [int]$p.ParentProcessId
  }
  $all | Where-Object {
    -not $self.Contains([int]$_.ProcessId) -and
    $_.Name -notmatch '^(powershell|pwsh|cmd|conhost|WindowsTerminal|explorer|git)\.exe$' -and
    ($_.Name -match '^hermes' -or
     # Hermes's own local-model server, wherever the Hermes folder is (it can hold tens of GB of GPU memory)
     ($_.Name -match '^llama-server' -and (($_.ExecutablePath -match '[\\/]hermes[\\/]') -or ($_.CommandLine -match '[\\/]hermes[\\/]'))) -or
     $_.CommandLine -match 'hermes-agent|hermes[-_]nvidia|hermes_cli|[\\/]hermes\.exe|--profile\s+\S+\s+serve' -or
     # a program whose file lives inside the Hermes home (its bundled python and tools), whatever its command line says
     ($homePrefix -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($homePrefix, [StringComparison]::OrdinalIgnoreCase)))
  } | ForEach-Object {
    [pscustomobject]@{ ProcessId = $_.ProcessId; ParentProcessId = $_.ParentProcessId; Name = $_.Name
                       Started = $_.CreationDate; ExecutablePath = $_.ExecutablePath; CommandLine = $_.CommandLine }
  }
}

# ---- Ollama model removal -----------------------------------------------------------------------
# Newer Ollama servers only accept {"model": ...}; older ones accept {"name": ...}. Try the documented
# field first, fall back, and surface the server's own error text.
function Remove-OllamaModel([string]$Name) {
  $lastErr = ''
  foreach ($field in 'model', 'name') {
    try {
      Invoke-RestMethod -Method Delete -Uri 'http://127.0.0.1:11434/api/delete' -ContentType 'application/json' `
        -Body (@{ $field = $Name } | ConvertTo-Json) -TimeoutSec 60 | Out-Null
      return
    } catch {
      $detail = if ($_.ErrorDetails -and $_.ErrorDetails.Message) { $_.ErrorDetails.Message } else { $_.Exception.Message }
      $lastErr = "field '$field': $detail"
    }
  }
  throw "could not remove model $Name ($lastErr)"
}

# ---- who has these files open? (Windows Restart Manager; no extra tools needed) ------------------
function Initialize-RestartManager {
  if ([System.Management.Automation.PSTypeName]'VpRestartManager'.Type) { return }
  Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class VpRestartManager {
  [StructLayout(LayoutKind.Sequential)]
  struct RM_UNIQUE_PROCESS { public int dwProcessId; public System.Runtime.InteropServices.ComTypes.FILETIME ProcessStartTime; }
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  struct RM_PROCESS_INFO {
    public RM_UNIQUE_PROCESS Process;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)] public string strAppName;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)] public string strServiceShortName;
    public int ApplicationType; public uint AppStatus; public uint TSSessionId;
    [MarshalAs(UnmanagedType.Bool)] public bool bRestartable;
  }
  [DllImport("rstrtmgr.dll", CharSet = CharSet.Unicode)] static extern int RmStartSession(out uint h, int flags, string key);
  [DllImport("rstrtmgr.dll")] static extern int RmEndSession(uint h);
  [DllImport("rstrtmgr.dll", CharSet = CharSet.Unicode)]
  static extern int RmRegisterResources(uint h, uint nFiles, string[] files, uint nApps, RM_UNIQUE_PROCESS[] apps, uint nSvc, string[] svc);
  [DllImport("rstrtmgr.dll")]
  static extern int RmGetList(uint h, out uint needed, ref uint count, [In, Out] RM_PROCESS_INFO[] info, out uint reasons);
  public static List<string> Lockers(string[] files) {
    var result = new List<string>();
    uint h; if (RmStartSession(out h, 0, Guid.NewGuid().ToString()) != 0) return result;
    try {
      if (RmRegisterResources(h, (uint)files.Length, files, 0, null, 0, null) != 0) return result;
      uint needed = 0, count = 0, reasons;
      int rc = RmGetList(h, out needed, ref count, null, out reasons);
      if (rc == 234) {
        var info = new RM_PROCESS_INFO[needed]; count = needed;
        rc = RmGetList(h, out needed, ref count, info, out reasons);
        if (rc == 0) for (int i = 0; i < count; i++) result.Add(info[i].Process.dwProcessId + "|" + info[i].strAppName);
      }
    } finally { RmEndSession(h); }
    return result;
  }
}
'@
}

# Programs that have files under $Folder open, plus programs whose command line mentions the folder.
function Find-FolderHolders([string]$Folder) {
  $found = @{}
  try {
    Initialize-RestartManager
    $files = @(Get-ChildItem $Folder -Recurse -Force -File -ErrorAction SilentlyContinue | Select-Object -First 400 | ForEach-Object { $_.FullName })
    for ($i = 0; $i -lt $files.Count; $i += 100) {
      $batch = [string[]]($files[$i..([Math]::Min($i + 99, $files.Count - 1))])
      foreach ($l in [VpRestartManager]::Lockers($batch)) { $p = $l -split '\|', 2; $found[[int]$p[0]] = "has a file open: $($p[1])" }
    }
  } catch { }
  foreach ($p in @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine -like "*$Folder*" -and [int]$_.ProcessId -ne $PID })) {
    if (-not $found.ContainsKey([int]$p.ProcessId)) { $found[[int]$p.ProcessId] = "command line mentions the folder: $($p.Name)" }
  }
  $found.GetEnumerator() | ForEach-Object { [pscustomobject]@{ ProcessId = $_.Key; Why = $_.Value } }
}
