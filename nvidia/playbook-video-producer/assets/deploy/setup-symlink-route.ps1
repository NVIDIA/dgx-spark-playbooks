<#
.SYNOPSIS
  Wire Video Producer into an existing Hermes profile the "symlink route":
  .agents\skills junction + trusted project dir + one video_producer MCP server.

.DESCRIPTION
  This is an optional alternative to the Video Producer profile (deploy\configure_hermes.py
  --video-profile). It adds Video Producer to the profile you already use. It does NOT
  change your model, reasoning, tool-search or persona settings and does not create a
  second profile. Do not use it together with the Video Producer profile: the profile
  inherits the main config's server list, so the tools would load twice.

  Safe to re-run. Needs no admin rights (a junction, not a true symlink).
  Backs up config.yaml before editing it, and restores it if the edit does not parse.

.PARAMETER Check
  Report what is and is not set up, and change nothing.

.PARAMETER SetOllamaKeepAlive
  Also set OLLAMA_KEEP_ALIVE=24h (user env var) so the local model is not unloaded
  after Ollama's default 5 minutes idle. Restart Ollama afterwards.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\setup-symlink-route.ps1 -Check
  powershell -ExecutionPolicy Bypass -File deploy\setup-symlink-route.ps1
#>
param(
  [switch]$Check,
  [switch]$SetOllamaKeepAlive,
  [string]$HermesHome
)
$ErrorActionPreference = 'Stop'

$Root   = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Home_  = & (Join-Path $PSScriptRoot 'hermes-home.ps1') -HermesHome $HermesHome
$Config = Join-Path $Home_ 'config.yaml'
$Py     = Join-Path $Root '.venv\Scripts\python.exe'
# Same isolated launcher the Video Producer profile uses (clean env, offline model flags, ffmpeg on PATH).
$Server = Join-Path $Root 'deploy\run_mcp.py'
if (-not (Test-Path $Server)) { $Server = Join-Path $Root 'surfaces\mcp_server.py' }
$Skills = Join-Path $Root 'skills'
$Link   = Join-Path $Root '.agents\skills'

function Say($m, $c = 'Gray') { Write-Host $m -ForegroundColor $c }

if (-not (Test-Path $Py))     { throw "Missing $Py - run deploy\install.ps1 -EditingOnly -SymlinkRoute first." }
if (-not (Test-Path $Server)) { throw "Missing $Server - is this a Video Producer checkout?" }
if (-not (Test-Path $Config)) { throw "No Hermes config at $Config - launch Hermes once, or pass -HermesHome." }
$profileDir = Join-Path $Home_ 'profiles\video-producer'
if (Test-Path $profileDir) {
  Say "WARNING: a Video Producer profile exists at $profileDir. Using this route as well can load every tool twice (it inherits this config's servers). Use one route." Yellow
  if ($Check) { return }
  throw "Choose one setup route before continuing: the Video Producer profile already exists at $profileDir."
}

# ---- 0. project settings (.env + data\model_config.json) --------------------
# The MCP server reads these, not the Hermes config. Only written when missing so a
# re-run never overwrites values you have tuned (the installer writes them unconditionally).
$envFile = Join-Path $Root '.env'
$mcFile  = Join-Path $Root 'data\model_config.json'
$hasEnv  = (Test-Path $envFile) -and ((Get-Content $envFile -Raw) -match '(?m)^\s*LLM_MODEL\s*=')
$hasMc   = Test-Path $mcFile
if ($hasEnv -and $hasMc) { Say "settings     : .env and data\model_config.json present" Green }
elseif ($Check) { Say "settings     : MISSING ($(@(if (-not $hasEnv) { '.env LLM_MODEL' }; if (-not $hasMc) { 'data\model_config.json' }) -join ', '))" Yellow }
else {
  & $Py (Join-Path $PSScriptRoot 'configure_hermes.py') --symlink-route
  if ($LASTEXITCODE -ne 0) { throw "configure_hermes.py --symlink-route failed ($LASTEXITCODE)." }
}

# ---- 1. skill files -------------------------------------------------------
$skillCount = @(Get-ChildItem $Skills -Directory -ErrorAction SilentlyContinue).Count
if ($skillCount -eq 0) {
  if ($Check) { Say "skills\      : EMPTY (would run tools\gen_skills.py)" Yellow }
  else { Say "Generating skills..."; & $Py (Join-Path $Root 'tools\gen_skills.py'); $skillCount = @(Get-ChildItem $Skills -Directory).Count }
}
if ($skillCount -gt 0) { Say "skills\      : $skillCount skill folders" Green }

# ---- 2. junction ----------------------------------------------------------
$item = Get-Item $Link -Force -ErrorAction SilentlyContinue
if ($item) {
  $target = @($item.Target)[0]
  if ($item.LinkType -in 'Junction', 'SymbolicLink' -and $target -and ((Resolve-Path $target).Path -eq (Resolve-Path $Skills).Path)) {
    Say ".agents\skills: junction OK -> $target" Green
  } else {
    throw ".agents\skills exists but is not a link to skills\ - review it, then remove it and re-run."
  }
} elseif ($Check) {
  Say ".agents\skills: MISSING" Yellow
} else {
  New-Item -ItemType Directory -Force (Split-Path $Link) | Out-Null
  New-Item -ItemType Junction -Path $Link -Target $Skills | Out-Null
  Say ".agents\skills: junction created -> $Skills" Green
}

# ---- 3. Hermes config.yaml (trust entry + MCP server) ----------------------
$edit = @'
import re, shutil, sys, time
from pathlib import Path
import yaml

config, root, py, server, check = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == '1'
text = config.read_text(encoding='utf-8')
data = yaml.safe_load(text) or {}

def q(s):  # YAML single-quoted scalar
    return "'" + s.replace("'", "''") + "'"

skills = data.get('skills') or {}
trusted = skills.get('trusted_project_dirs') or []
servers = data.get('mcp_servers') or {}
norm = lambda p: str(p).rstrip('\\/').lower()
has_trust = any(norm(p) == norm(root) for p in trusted)
has_server = 'video_producer' in servers
plugin_on = 'video_producer' in ((data.get('plugins') or {}).get('enabled') or [])

print(f"trusted dir  : {'OK' if has_trust else 'MISSING'}")
print(f"mcp server   : {'OK' if has_server else 'MISSING'}")
if has_server and servers['video_producer'].get('enabled') is False:
    print("WARNING: mcp_servers.video_producer is present but enabled: false")
if plugin_on:
    print("WARNING: plugin 'video_producer' is enabled; tools would load twice. "
          "Disable it (plugins.enabled) or use the plugin route instead.")
if check or (has_trust and has_server):
    sys.exit(0)

def insert_after(text, key_re, lines):
    m = re.search(key_re, text, re.M)
    if not m:
        return None
    return text[:m.end()] + '\n' + '\n'.join(lines) + text[m.end():]

new = text
if not new.endswith('\n'):
    new += '\n'

if not has_trust:
    if 'skills' not in data or data['skills'] is None:
        new += f"\nskills:\n  trusted_project_dirs:\n    - {q(root)}\n"
    elif 'trusted_project_dirs' in skills and trusted:
        new = insert_after(new, r'^[ \t]+trusted_project_dirs:[ \t]*$', [f"    - {q(root)}"])
    elif 'trusted_project_dirs' in skills:
        new = None
    else:
        new = insert_after(new, r'^skills:[ \t]*$', ['  trusted_project_dirs:', f"    - {q(root)}"])
    if new is None:
        sys.exit("Could not edit skills.trusted_project_dirs automatically; add it by hand.")

if not has_server:
    isolate = ['-E', '-s', '-u'] if Path(server).name == 'run_mcp.py' else []
    block = ['  video_producer:', f"    command: {q(py)}", '    args:'] + [f"      - {q(a)}" for a in isolate + [server]] + ['    enabled: true']
    if 'mcp_servers' not in data or data['mcp_servers'] is None:
        new += '\nmcp_servers:\n' + '\n'.join(block) + '\n'
    elif isinstance(data['mcp_servers'], dict) and data['mcp_servers']:
        new = insert_after(new, r'^mcp_servers:[ \t]*$', block)
        if new is None:
            sys.exit("Could not edit mcp_servers automatically; add video_producer by hand.")
    else:
        sys.exit("mcp_servers has an unexpected shape; add video_producer by hand.")

backup = config.with_name(f"config.yaml.before-symlink-route-{time.strftime('%Y%m%d-%H%M%S')}")
shutil.copy2(config, backup)
config.write_text(new, encoding='utf-8')
try:
    check_data = yaml.safe_load(config.read_text(encoding='utf-8'))
    ok = ('video_producer' in (check_data.get('mcp_servers') or {})
          and any(norm(p) == norm(root) for p in (check_data.get('skills') or {}).get('trusted_project_dirs') or []))
    assert ok
except Exception as e:
    shutil.copy2(backup, config)
    sys.exit(f"Edit did not validate ({e}); config restored from {backup.name}.")
print(f"config.yaml  : updated (backup: {backup.name})")
'@
$tmp = Join-Path $env:TEMP 'vp_symlink_route_edit.py'
Set-Content -Path $tmp -Value $edit -Encoding UTF8
& $Py $tmp $Config $Root $Py $Server $(if ($Check) { '1' } else { '0' })
if ($LASTEXITCODE -ne 0) { throw "config.yaml step failed (exit $LASTEXITCODE)." }
Remove-Item $tmp -ErrorAction SilentlyContinue

# ---- 4. optional: keep the Ollama model loaded -----------------------------
$ka = [Environment]::GetEnvironmentVariable('OLLAMA_KEEP_ALIVE', 'User')
if ($SetOllamaKeepAlive -and -not $Check) {
  [Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE', '24h', 'User')
  Say "OLLAMA_KEEP_ALIVE=24h set. Quit Ollama from the tray and reopen it to apply." Green
} else {
  Say ("OLLAMA_KEEP_ALIVE: " + $(if ($ka) { $ka } else { 'not set (Ollama default ~5 min; use -SetOllamaKeepAlive)' })) Gray
}

if (-not $Check) {
  Say "`nDone. Fully quit Hermes and relaunch with deploy\run-hermes.ps1 -Desktop," Cyan
  Say "then check that skills appear under / and that where_is_it responds." Cyan
}
