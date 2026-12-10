# Match the public Windows Hermes data home; explicit selections take precedence.
param([string]$HermesHome)
if ($HermesHome) { return $HermesHome }
if ($env:HERMES_HOME) { return $env:HERMES_HOME }
return (Join-Path $env:LOCALAPPDATA 'hermes')
