#requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('Plan','Inventory','Setup','Fetch','Verify','Unpack','Apps','Bridge','Qwen','Comfy','TestServices','Demo')]
    [string]$Stage = 'Plan',
    [string]$Cache = (Join-Path $env:LOCALAPPDATA 'AecLite\cache'),
    [string[]]$ReuseDirectory = @(),
    [ValidateSet('models','image','comfy','inference','bridge','python','optional-blender','tower-environment','ifc-freecad','ifc-reader','shapely-arm64','shapely-arm64t')]
    [string[]]$Group = @('models','image','comfy','inference','bridge','python'),
    [string]$TargetComputer,
    [string]$PythonExe,
    [string]$FreeCADExe,
    [string]$FreeCADModDirectory,
    [ValidateSet('LearningCenter','Diyara30')][string]$Design = 'LearningCenter',
    [ValidatePattern('^(?:clc|dt30)-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$')][string]$ResumeRun,
    [ValidateRange(8192,131072)][int]$ContextSize = 65536,
    [switch]$ShowBlender,
    [switch]$StreetView,
    [string]$RunReceipt,
    [switch]$DesktopUpdates
)
$ErrorActionPreference = 'Stop'
$Cache = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Cache)
$ReuseDirectory = @($ReuseDirectory | ForEach-Object { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($_) })
$assets = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'assets.json') -Raw | ConvertFrom-Json
if ($Design -eq 'Diyara30' -and -not $PSBoundParameters.ContainsKey('Group')) { $Group += 'tower-environment' }
$selected = @($assets.assets | Where-Object { $_.group -in $Group })

function Assert-Target {
    if (-not $TargetComputer -or $TargetComputer -ne $env:COMPUTERNAME) {
        throw "Run this stage in PowerShell on the destination itself. Supply -TargetComputer with that computer's name. Current host: $env:COMPUTERNAME"
    }
}

function Find-Asset($Asset) {
    $directories = @($Cache) + $ReuseDirectory
    if ($Asset.group -eq 'models') {
        $hub = $env:HF_HUB_CACHE
        if (-not $hub) {
            $hf = if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $env:USERPROFILE '.cache\huggingface' }
            $hub = Join-Path $hf 'hub'
        }
        $patterns = @(
            (Join-Path $hub 'models--unsloth--Qwen3.8-27B-GGUF\snapshots\*'),
            (Join-Path $env:USERPROFILE '.lmstudio\models\*\*Qwen3.8*')
        )
        $directories += @(Get-Item -Path $patterns -ErrorAction SilentlyContinue |
            Where-Object { $_.PSIsContainer } | Select-Object -ExpandProperty FullName)
    }
    foreach ($directory in ($directories | Select-Object -Unique)) {
        $candidate = Join-Path $directory $Asset.file
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $item = Get-Item -LiteralPath $candidate
            # A cached Hugging Face snapshot may point to its underlying blob via a symlink.
            $stream = [IO.File]::OpenRead($item.FullName)
            try { $length = $stream.Length } finally { $stream.Dispose() }
            if (($length -eq $Asset.bytes) -and
                ((Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash -eq $Asset.sha256)) {
                return $item.FullName
            }
            if ($directory -eq $Cache) { throw "Unexpected bytes at $candidate. Move that file aside before retrying." }
        }
    }
}

function Get-Asset($Asset) {
    $verified = Find-Asset $Asset
    if ($verified) { return $verified }
    $destination = Join-Path $Cache $Asset.file
    $lock = [IO.File]::Open("$destination.lock",'OpenOrCreate','ReadWrite','None')
    try {
        $verified = Find-Asset $Asset
        if ($verified) { return $verified }
        $partial = "$destination.partial"
        $present = 0L
        if (Test-Path -LiteralPath $partial) { $present = (Get-Item -LiteralPath $partial).Length }
        if ($present -lt $Asset.bytes) {
            Write-Host "Fetching $($Asset.file) ($($Asset.bytes - $present) bytes remaining)"
            & curl.exe --fail --location --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 --continue-at - --output $partial $Asset.url
            if ($LASTEXITCODE -ne 0) { throw "Transfer interrupted for $($Asset.file) (curl $LASTEXITCODE). Retry Fetch to resume." }
        }
        if ((Get-Item -LiteralPath $partial).Length -ne $Asset.bytes -or
            (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $Asset.sha256) {
            $invalid = "$partial.invalid-$([guid]::NewGuid().ToString('N'))"
            [IO.File]::Move($partial,$invalid)
            throw "Length or SHA-256 mismatch. Retained $invalid. Retry Fetch."
        }
        [IO.File]::Move($partial,$destination)
        return (Get-Item -LiteralPath $destination).FullName
    } finally { $lock.Dispose() }
}

function Find-App([string]$Command,[string[]]$Candidates) {
    $onPath = Get-Command $Command -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($onPath) { return $onPath.Source }
    foreach ($pattern in $Candidates) {
        $found = Get-Item -Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return $null
}

function Find-FreeCAD {
    if ($FreeCADExe) {
        $exe = Get-Item -LiteralPath $FreeCADExe -ErrorAction Stop
        if ($exe.PSIsContainer -or $exe.Name -ne 'FreeCAD.exe') {
            throw 'Supply the full path to FreeCAD.exe from the extracted portable build.'
        }
        return $exe.FullName
    }
    $running = @(Get-Process -Name FreeCAD -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty Path -ErrorAction SilentlyContinue |
        Where-Object { $_ } | Sort-Object -Unique)
    if ($running.Count -gt 1) { throw 'Multiple FreeCAD builds are open. Supply -FreeCADExe to select one.' }
    if ($running.Count -eq 1) { return $running[0] }
    return (Find-App 'FreeCAD.exe' @("$env:ProgramFiles\FreeCAD*\bin\FreeCAD.exe","$env:LOCALAPPDATA\Programs\FreeCAD*\bin\FreeCAD.exe"))
}

function Test-BridgePython([string]$Exe) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
    if ($Exe -like '*\WindowsApps\python.exe') { return $false }
    $identity = & $Exe -I -c "import sys,sysconfig;print('%d.%d %s'%(*sys.version_info[:2],sysconfig.get_platform()))"
    return ($LASTEXITCODE -eq 0 -and $identity -eq '3.13 win-amd64')
}

function Find-BridgePython {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'AecLite\python313\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'),
        (Find-App 'python.exe' @())
    )
    foreach ($candidate in $candidates) {
        if (Test-BridgePython $candidate) { return $candidate }
    }
    return $null
}

function Invoke-WinGet([string[]]$Arguments) {
    & winget.exe @Arguments
    $code = $LASTEXITCODE
    # APPINSTALLER_CLI_ERROR_UPDATE_NOT_APPLICABLE
    if ($code -eq 0 -or ($Arguments[0] -eq 'upgrade' -and $code -eq -1978335189)) { return }
    if ($code -in @(3010,1641)) { throw "An installer requested a reboot. Resume Apps after signing back in." }
    throw "WinGet $($Arguments -join ' ') returned $code. See the vendor or Store diagnostic above."
}

if ($Stage -eq 'Plan') {
    $selected | Select-Object group,file,bytes
    $total = ($selected | Measure-Object bytes -Sum).Sum
    Write-Host ('Selected downloads: {0:N2} GiB before reuse. Cache: {1}' -f ($total/1GB),$Cache)
    return
}

if ($Stage -in @('Inventory','Setup','Unpack','Apps','Bridge','Qwen','Comfy','TestServices','Demo')) {
    Assert-Target
    $architecture = (Get-CimInstance Win32_ComputerSystem).SystemType
    if ($architecture -notmatch 'ARM64') {
        throw "PowerShell is running on $env:COMPUTERNAME ($architecture). Open the Station's RDP session and run $Stage there. This profile requires Windows ARM64."
    }
}
if ($Stage -eq 'TestServices') {
    $bridgePython = Join-Path $env:LOCALAPPDATA 'AecLite\bridge-py313\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $bridgePython -PathType Leaf)) { throw 'Run Bridge before TestServices.' }
    & $bridgePython -E -s -B -u (Join-Path $PSScriptRoot 'check_services.py')
    if ($LASTEXITCODE -ne 0) { throw 'A live model check failed. See the service-specific result above.' }
    return
}
if ($Stage -eq 'Setup') {
    $inventoryOptions = @{ TargetComputer=$TargetComputer; Cache=$Cache }
    if ($FreeCADExe) { $inventoryOptions.FreeCADExe = $FreeCADExe }
    $station = (& $PSCommandPath -Stage Inventory @inventoryOptions) | ConvertFrom-Json
    if (-not ($station.gpus -match '\bGB300\b')) {
        throw "Inventory could not find a GB300 on $TargetComputer. Check nvidia-smi in this session."
    }
    Write-Host "Assembling on $($station.machine) / $($station.architecture). Cache: $Cache"
    foreach ($app in @('freecad','blender','hermes')) {
        if (-not $station.$app) { Write-Warning "Inventory could not locate $app. Check its installed path before rehearsal." }
    }
    $groups = @($Group)
    if ('ifc-reader' -in $groups -or 'optional-blender' -in $groups) { $groups += 'bridge' }
    $bridgeOptions = @{}
    if ('bridge' -in $groups) {
        if ($PythonExe -and -not (Test-BridgePython $PythonExe)) { throw 'Supply CPython 3.13 x64 for -PythonExe.' }
        if (-not $PythonExe) { $PythonExe = Find-BridgePython }
        if ($PythonExe) {
            $bridgeOptions.PythonExe = $PythonExe
            $groups = @($groups | Where-Object { $_ -ne 'python' })
            Write-Host "Reusing bridge Python: $PythonExe"
        } else { $groups += 'python' }
        if ($FreeCADModDirectory) { $bridgeOptions.FreeCADModDirectory = $FreeCADModDirectory }
    }
    $options = @{ TargetComputer=$TargetComputer; Cache=$Cache; ReuseDirectory=$ReuseDirectory; Group=@($groups | Select-Object -Unique) }
    $stages = @('Fetch','Unpack')
    if ('bridge' -in $options.Group) { $stages += 'Bridge' }
    foreach ($step in $stages) {
        Write-Host "Running $step"
        if ($step -eq 'Bridge') { & $PSCommandPath -Stage $step @options @bridgeOptions }
        else { & $PSCommandPath -Stage $step @options }
    }
    Write-Host 'Running Apps'
    & $PSCommandPath -Stage Apps -TargetComputer $TargetComputer -DesktopUpdates:$DesktopUpdates
    Write-Host 'Selected components prepared. Restart FreeCAD when ready and start its MCP RPC server (step 3), then check the local services and Hermes in steps 4 and 5.'
    return
}
if ($Stage -in @('Inventory','Apps')) {
    $calc = Find-App 'soffice.exe' @("$env:ProgramFiles\LibreOffice\program\soffice.exe")
    $edge = Find-App 'msedge.exe' @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe","$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe")
    $photos = Get-AppxPackage -Name Microsoft.Windows.Photos | Select-Object -First 1
}
if ($Stage -eq 'Inventory') {
    $nativeOS = Get-CimInstance Win32_OperatingSystem
    $gpu = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    $gpuRows = if ($gpu) { & $gpu.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader }
    $cad = Find-FreeCAD
    $cadVersion = if ($cad) { (Get-Item -LiteralPath $cad).VersionInfo.ProductVersion }
    [pscustomobject]@{
        machine = $env:COMPUTERNAME; os = $nativeOS.Caption; build = $nativeOS.BuildNumber
        architecture = $architecture
        gpus = @($gpuRows); ramGiB = [math]::Round($nativeOS.TotalVisibleMemorySize / 1MB,1)
        freecad = $cad; freecadVersion = $cadVersion
        blender = Find-App 'blender.exe' @("$env:ProgramFiles\Blender Foundation\Blender*\blender.exe")
        hermes = Find-App 'hermes' @(); llama = Find-App 'llama-server.exe' @()
        calc = $calc; edge = $edge; photosVersion = $photos.Version
        winget = Find-App 'winget.exe' @(); cache = $Cache
    } | ConvertTo-Json -Depth 3
    return
}
if ($Stage -eq 'Apps') {
    if (-not $calc) { Invoke-WinGet @('install','--exact','--id','TheDocumentFoundation.LibreOffice','--source','winget','--architecture','arm64') }
    if ($DesktopUpdates) {
        $edgeAction = if ($edge) { 'upgrade' } else { 'install' }
        $photosAction = if ($photos) { 'upgrade' } else { 'install' }
        Invoke-WinGet @($edgeAction,'--exact','--id','Microsoft.Edge','--source','winget')
        Invoke-WinGet @($photosAction,'--exact','--id','9WZDNCRFJBH4','--source','msstore')
    }
    return
}
if ($Stage -in @('Fetch','Verify')) {
    if ($Stage -eq 'Fetch') { [IO.Directory]::CreateDirectory($Cache) | Out-Null }
    foreach ($asset in $selected) {
        $file = if ($Stage -eq 'Fetch') { Get-Asset $asset } else { Find-Asset $asset }
        if (-not $file) { throw "Missing verified file: $($asset.file)" }
        [pscustomobject]@{ id=$asset.id; bytes=$asset.bytes; sha256=$asset.sha256; path=$file }
    }
    return
}


if ($Stage -eq 'Unpack') {
    $runtime = Join-Path $env:LOCALAPPDATA 'AecLite\runtime'
    [IO.Directory]::CreateDirectory($runtime) | Out-Null
    foreach ($asset in ($selected | Where-Object { $_.file -match '\.(7z|zip)$' })) {
        $archive = Find-Asset $asset
        if (-not $archive) { throw "Fetch the missing archive first: $($asset.file)" }
        $folder = Join-Path $runtime ($asset.file + '-' + $asset.sha256.Substring(0,12))
        $marker = Join-Path $folder '.archive-sha256'
        if (-not ((Test-Path -LiteralPath $marker) -and (Get-Content -LiteralPath $marker -Raw).Trim() -eq $asset.sha256)) {
            if (Test-Path -LiteralPath $folder) { throw "Existing incomplete or different runtime: $folder" }
            $temp = Join-Path $runtime ('unpacking-' + [guid]::NewGuid().ToString('N'))
            [IO.Directory]::CreateDirectory($temp) | Out-Null
            $sevenZip = Find-App '7z.exe' @("$env:ProgramFiles\7-Zip\7z.exe")
            if ($asset.file.EndsWith('.7z') -and $sevenZip) { & $sevenZip x $archive "-o$temp" -y | Out-Host }
            else { & tar.exe -xf $archive -C $temp }
            if ($LASTEXITCODE -ne 0) { throw "Extraction failed in $temp. For 7z archives install 7-Zip and retry." }
            [IO.File]::WriteAllText((Join-Path $temp '.archive-sha256'),$asset.sha256)
            [IO.Directory]::Move($temp,$folder)
        }
        [pscustomobject]@{ archive=$asset.file; folder=$folder }
    }
    return
}


function Get-RuntimeFile($Asset, [string]$Name, [string]$Suffix) {
    $root = Join-Path $env:LOCALAPPDATA ('AecLite\runtime\' + $Asset.file + '-' + $Asset.sha256.Substring(0,12))
    $marker = Join-Path $root '.archive-sha256'
    if (-not (Test-Path -LiteralPath $marker) -or (Get-Content -LiteralPath $marker -Raw).Trim() -ne $Asset.sha256) {
        throw "Unpack $($Asset.file) before starting the service."
    }
    $matchesFound = @(Get-ChildItem -LiteralPath $root -Filter $Name -File -Recurse | Where-Object { $_.FullName.EndsWith($Suffix,[StringComparison]::OrdinalIgnoreCase) })
    if ($matchesFound.Count -ne 1) { throw "Expected one $Suffix in $root, found $($matchesFound.Count)." }
    return $matchesFound[0].FullName
}

if ($Stage -eq 'Demo') {
    $cad = Find-FreeCAD
    if (-not $cad) { throw 'Start the qualified FreeCAD build and its MCP RPC server on the Station.' }
    $reader = Join-Path (Split-Path -Parent $cad) 'python.exe'
    $bridge = Join-Path $env:LOCALAPPDATA 'AecLite\bridge-py313\Scripts\python.exe'
    if ($Design -eq 'Diyara30' -or $ResumeRun -like 'dt30-*') {
        $blender = Join-Path $env:ProgramFiles 'Blender Foundation\Blender 5.3\blender.exe'
    } else {
        $blender = Find-App 'blender.exe' @("$env:ProgramFiles\Blender Foundation\Blender*\blender.exe")
    }
    $calc = Find-App 'soffice.com' @("$env:ProgramFiles\LibreOffice\program\soffice.com","$env:ProgramFiles\LibreOffice\program\soffice.exe")
    $hermes = Find-App 'hermes.exe' @("$env:LOCALAPPDATA\hermes\bin\hermes.exe")
    $edge = Find-App 'msedge.exe' @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe","$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe")
    $imagePython = Get-RuntimeFile ($assets.assets | Where-Object group -eq 'comfy') 'python.exe' '\python_embeded\python.exe'
    $required = @{IFCReader=$reader; Bridge=$bridge; Blender=$blender; Calc=$calc; Hermes=$hermes; Edge=$edge}
    foreach ($name in $required.Keys) {
        if (-not $required[$name] -or -not (Test-Path -LiteralPath $required[$name] -PathType Leaf)) {
            throw "Demo cannot locate $name on this Station. Check Inventory and Setup."
        }
    }
    $resumeArgs = @()
    if ($ResumeRun) { $resumeArgs = @('--resume-run', $ResumeRun) }
    if ($Design -eq 'Diyara30' -or $ResumeRun -like 'dt30-*') {
        [void][IO.Directory]::CreateDirectory($Cache)
        $panorama = Get-Asset ($assets.assets | Where-Object id -eq 'diyara-dusk')
        $resumeArgs += @('--environment', $panorama)
        if ($ShowBlender) { $resumeArgs += '--show-blender' }
        if ($StreetView) { $resumeArgs += '--street-view' }
    } elseif ($ShowBlender) { throw 'Use -ShowBlender with -Design Diyara30.' }
    if ($RunReceipt) { $resumeArgs += @('--run-receipt', $RunReceipt) }
    & $bridge -E -s -B -u (Join-Path $PSScriptRoot 'run_proposal.py') @resumeArgs --design $Design --target $TargetComputer --hermes $hermes --blender $blender --reader $reader --calc $calc --image-python $imagePython --edge $edge
    if ($LASTEXITCODE -ne 0) { throw 'Proposal run stopped. See status.json in the printed run directory.' }
    return
}

function Get-AecListeningEndpoint([int]$Port) {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object { $_.Port -eq $Port }
}

if ($Stage -in @('Qwen','Comfy')) {
    $gpuLines = @(& nvidia-smi.exe --query-gpu=name,uuid --format=csv,noheader)
    if ($LASTEXITCODE -ne 0) { throw 'GPU inventory failed.' }
    $foundGpu = @($gpuLines | Where-Object { $_ -match '\bGB300\b' })
    if ($foundGpu.Count -ne 1) { throw 'Expected exactly one GB300 compute GPU.' }
    $port = if ($Stage -eq 'Qwen') {8080} else {8188}
    $listeners = @(Get-AecListeningEndpoint $port)
    if ($listeners.Count) {
        throw "$Stage could not start. Windows reports an active TCP listener at $($listeners -join ', '). Check its owner."
    }
    $oldGpu = $env:CUDA_VISIBLE_DEVICES
    $oldPath = $env:PATH
    try {
        $env:CUDA_VISIBLE_DEVICES = ($foundGpu[0] -split ',')[-1].Trim()
        if ($Stage -eq 'Qwen') {
            $runtimeAsset = $assets.assets | Where-Object { $_.file -like 'llama-*.zip' }
            $cudaAsset = $assets.assets | Where-Object { $_.file -like 'cudart-*.zip' }
            $server = Get-RuntimeFile $runtimeAsset 'llama-server.exe' '\llama-server.exe'
            $dll = Get-RuntimeFile $cudaAsset 'cublas64_13.dll' '\cublas64_13.dll'
            $env:PATH = (Split-Path -Parent $dll) + ';' + $env:PATH
            $weights = Find-Asset ($assets.assets | Where-Object { $_.file -like 'Qwen*.gguf' })
            $projector = Find-Asset ($assets.assets | Where-Object { $_.file -eq 'mmproj-F16.gguf' })
            if (-not ($weights -and $projector)) { throw 'Supply the verified weights and projector using Cache or ReuseDirectory.' }
            & $server -m $weights --mmproj $projector --alias aec-qwen --host 127.0.0.1 --port $port --ctx-size $ContextSize --parallel 1 --n-gpu-layers 999 --jinja
        } else {
            $portable = $assets.assets | Where-Object group -eq 'comfy'
            $python = Get-RuntimeFile $portable 'python.exe' '\python_embeded\python.exe'
            $main = Get-RuntimeFile $portable 'main.py' '\ComfyUI\main.py'
            $weights = Find-Asset ($assets.assets | Where-Object group -eq 'image')
            if (-not $weights) { throw 'Fetch the image checkpoint or supply its parent with ReuseDirectory.' }
            $yaml = Join-Path $env:LOCALAPPDATA 'AecLite\checkpoints.yaml'
            $modelDir = (Split-Path -Parent $weights).Replace('\','/')
            [IO.File]::WriteAllText($yaml,("aec_lite:" + [Environment]::NewLine + "  checkpoints: '" + $modelDir.Replace("'","''") + "'" + [Environment]::NewLine))
            Write-Host "Blender beauty/mask input directory: $(Join-Path (Split-Path -Parent $main) 'input')"
            & $python -s $main --listen 127.0.0.1 --port $port --disable-dynamic-vram --disable-all-custom-nodes --extra-model-paths-config $yaml
        }
        if ($LASTEXITCODE -ne 0) { throw "$Stage exited with code $LASTEXITCODE." }
    } finally { $env:CUDA_VISIBLE_DEVICES = $oldGpu; $env:PATH = $oldPath }
    return
}

# Use the active FreeCAD user module folder when the profile is unambiguous.
if (-not $FreeCADModDirectory) {
    $freecadUser = Join-Path $env:APPDATA 'FreeCAD'
    $legacy = Join-Path $freecadUser 'Mod'
    $possible = @(Get-Item -Path $legacy,(Join-Path $freecadUser 'v*\Mod') -ErrorAction SilentlyContinue |
        Where-Object { $_.PSIsContainer })
    if ($possible.Count -gt 1) { throw "Several FreeCAD user profiles exist. Rerun with -FreeCADModDirectory set to the active profile's Mod folder." }
    $FreeCADModDirectory = if ($possible.Count -eq 1) { $possible[0].FullName } else { $legacy }
}

# Install connector clients in their own environment.
[string[]]$archives = foreach ($asset in $assets.assets) {
    if ($asset.group -eq 'bridge' -or ($asset.group -in @('optional-blender','ifc-reader') -and $asset.group -in $Group)) {
        $file = Find-Asset $asset
        if (-not $file) { throw "Fetch $($asset.group) first: $($asset.file)" }
        $file
    }
}
if ($PythonExe -and -not (Test-BridgePython $PythonExe)) { throw 'Supply CPython 3.13 x64 for -PythonExe.' }
if (-not $PythonExe) { $PythonExe = Find-BridgePython }
if (-not $PythonExe) {
    $privatePython = Join-Path $env:LOCALAPPDATA 'AecLite\python313'
    $PythonExe = Join-Path $privatePython 'python.exe'
    $installer = Find-Asset ($assets.assets | Where-Object group -eq 'python')
    if (-not $installer) { throw 'Fetch group python, or supply -PythonExe with a CPython 3.13 x64 executable.' }
    $sig = Get-AuthenticodeSignature -LiteralPath $installer
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        throw 'Python installer signature or publisher mismatch.'
    }
    if (Test-Path -LiteralPath $privatePython) { throw "Inspect the existing incomplete Python installation in $privatePython." }
    $options = '/passive InstallAllUsers=0 Include_launcher=0 PrependPath=0 AssociateFiles=0 Shortcuts=0 Include_test=0 TargetDir="' + $privatePython + '"'
    $process = Start-Process -FilePath $installer -ArgumentList $options -Wait -PassThru -WindowStyle Hidden
    if ($process.ExitCode -ne 0 -or -not (Test-BridgePython $PythonExe)) { throw "Local Python installation requires attention (code $($process.ExitCode)). You can provide -PythonExe." }
}
$venv = Join-Path $env:LOCALAPPDATA 'AecLite\bridge-py313'
$venvPython = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    if (Test-Path -LiteralPath $venv) { throw "Incomplete environment exists at $venv. Inspect it before rebuilding." }
    & $PythonExe -I -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Bridge environment creation failed.' }
}
if (-not (Test-BridgePython $venvPython)) { throw 'Existing bridge environment has the wrong interpreter.' }
# pip reinstalls a local ZIP even when its exact version is already installed.
# Leave a live stdio executable in place when its source digest matches the manifest.
$connector = $assets.assets | Where-Object id -eq 'freecad-mcp'
$metadata = @(Get-ChildItem -Path (Join-Path $venv 'Lib\site-packages\freecad_mcp-*.dist-info\direct_url.json') -File -ErrorAction SilentlyContinue)
if ($metadata.Count -eq 1 -and (Test-Path -LiteralPath (Join-Path $venv 'Scripts\freecad-mcp.exe') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $venv 'Lib\site-packages\freecad_mcp\__init__.py') -PathType Leaf)) {
    $origin = Get-Content -LiteralPath $metadata[0].FullName -Raw | ConvertFrom-Json
    if ($origin.archive_info.hashes.sha256 -eq $connector.sha256) {
        $archives = @($archives | Where-Object { [IO.Path]::GetFileName($_) -ne $connector.file })
        Write-Host 'Reusing the installed FreeCAD MCP connector with matching source SHA-256.'
    }
}
& $venvPython -I -m pip install --index-url https://pypi.org/simple --disable-pip-version-check 'mcp==1.30.0' @archives
if ($LASTEXITCODE -ne 0) { throw 'Connector installation failed.' }
& $venvPython -I -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Connector dependency check failed.' }
$resolved = & $venvPython -I -m pip list --format=freeze --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw 'Could not record installed connector versions.' }
$resolved | Set-Content -LiteralPath (Join-Path $venv 'installed-versions.txt') -Encoding UTF8
$connector = $assets.assets | Where-Object id -eq 'freecad-mcp'
$initGui = Get-RuntimeFile $connector 'InitGui.py' '\addon\FreeCADMCP\InitGui.py'
$sourceAddon = Split-Path -Parent $initGui
$addon = Join-Path $FreeCADModDirectory 'FreeCADMCP'
if (Test-Path -LiteralPath $addon) {
    Write-Host "Existing FreeCAD add-on retained at $addon. Compare its version with $sourceAddon before rehearsal."
} else {
    [IO.Directory]::CreateDirectory($FreeCADModDirectory) | Out-Null
    $stagedAddon = Join-Path $FreeCADModDirectory ('aec-lite-addon-' + [guid]::NewGuid().ToString('N'))
    Copy-Item -LiteralPath $sourceAddon -Destination $stagedAddon -Recurse -ErrorAction Stop
    [IO.Directory]::Move($stagedAddon,$addon)
    Write-Host "Installed $addon. Restart FreeCAD and start the RPC server in the MCP Addon workbench."
}
Write-Host "Hermes stdio commands: $venv\Scripts\freecad-mcp.exe and $venvPython with $PSScriptRoot\comfy_mcp.py"
