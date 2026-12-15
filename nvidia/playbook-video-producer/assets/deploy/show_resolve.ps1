# show_resolve.ps1 - bring DaVinci Resolve's window to the foreground (un-minimize + focus), reliably.
# Windows blocks a BACKGROUND process (the chat server) from stealing focus, so a plain
# SetForegroundWindow silently fails and the caller's window (the browser) keeps focus. The fix:
# disable the foreground-lock timeout + AttachThreadInput to the current foreground thread, THEN set
# foreground - and VERIFY with GetForegroundWindow so we report OK vs PARTIAL honestly.
$ErrorActionPreference = 'SilentlyContinue'

# Match by PROCESS name (reliable) - the window title changes with context ('Sources', a project name...)
$p = Get-Process | Where-Object { $_.ProcessName -match 'Resolve' -and $_.MainWindowHandle -ne 0 } |
     Sort-Object { $_.MainWindowTitle.Length } -Descending | Select-Object -First 1
if (-not $p) { Write-Output 'NOTFOUND'; exit 1 }

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class VpWin {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern IntPtr SetActiveWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, IntPtr pid);
  [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint a, uint b, bool attach);
  [DllImport("user32.dll")] public static extern bool SystemParametersInfo(uint a, uint b, IntPtr c, uint d);
  [DllImport("user32.dll", EntryPoint = "SystemParametersInfoW")] public static extern bool GetForegroundLockTimeout(uint a, uint b, ref uint c, uint d);
}
"@
$h = $p.MainWindowHandle
[uint32]$savedTimeout = 0
$haveTimeout = [VpWin]::GetForegroundLockTimeout(0x2000, 0, [ref]$savedTimeout, 0)
$attached = $false
try {
  # Only change the timeout if it can be restored; do not persist or broadcast the temporary value.
  if ($haveTimeout) { [VpWin]::SystemParametersInfo(0x2001, 0, [IntPtr]::Zero, 0) | Out-Null }
  if ([VpWin]::IsIconic($h)) { [VpWin]::ShowWindow($h, 9) | Out-Null }     # SW_RESTORE
  [VpWin]::ShowWindow($h, 5) | Out-Null                                    # SW_SHOW

  $fg = [VpWin]::GetForegroundWindow()
  $fgT = [VpWin]::GetWindowThreadProcessId($fg, [IntPtr]::Zero)
  $tgT = [VpWin]::GetWindowThreadProcessId($h, [IntPtr]::Zero)
  if ($fgT -ne $tgT) { $attached = [VpWin]::AttachThreadInput($fgT, $tgT, $true) }
  [VpWin]::BringWindowToTop($h) | Out-Null
  [VpWin]::SetForegroundWindow($h) | Out-Null
  [VpWin]::SetActiveWindow($h) | Out-Null
  (New-Object -ComObject WScript.Shell).AppActivate($p.Id) | Out-Null
} finally {
  try {
    if ($attached) { [VpWin]::AttachThreadInput($fgT, $tgT, $false) | Out-Null }
  } finally {
    if ($haveTimeout) { [VpWin]::SystemParametersInfo(0x2001, 0, [IntPtr]([long]$savedTimeout), 0) | Out-Null }
  }
}

Start-Sleep -Milliseconds 150
if ([VpWin]::GetForegroundWindow() -eq $h) { Write-Output ("OK " + $p.MainWindowTitle) }
else { Write-Output ("PARTIAL " + $p.MainWindowTitle) }
