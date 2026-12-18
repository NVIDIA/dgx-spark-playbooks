# MSFT_NetTCPConnection uses numeric TCP states: 2 is LISTEN and 5 is ESTABLISHED.
function Read-ColdPorts([int[]]$OwnerIds,[int[]]$ExtraPorts) {
    $terms = @('LocalPort=8080','LocalPort=8188','LocalPort=9875')
    foreach ($port in @(8080,8188,9875) + @($ExtraPorts | Where-Object { $_ -notin 8080,8188,9875 })) {
        $terms += "(RemoteAddress='127.0.0.1' AND RemotePort=" + [int]$port + ')'
    }
    foreach ($port in $ExtraPorts | Where-Object { $_ -notin 8080,8188,9875 }) { $terms += 'LocalPort=' + [int]$port }
    foreach ($idValue in $OwnerIds) { $terms += 'OwningProcess=' + [int]$idValue }
    Get-CimInstance -Namespace root/StandardCimv2 -ClassName MSFT_NetTCPConnection -Filter ($terms -join ' OR ') -ErrorAction Stop |
        ForEach-Object {
            $rawState = $_.CimInstanceProperties['State'].Value
            if ($null -eq $rawState) { throw 'The TCP provider returned an unreadable state.' }
            [pscustomobject]@{ State=[int]$rawState; LocalPort=[int]$_.LocalPort
                LocalAddress=[string]$_.LocalAddress; OwningProcess=[int]$_.OwningProcess
                RemoteAddress=[string]$_.RemoteAddress; RemotePort=[int]$_.RemotePort }
        }
}

function Read-ColdSystemListeners([int[]]$Ports = @(8080,8188,9875)) {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object { $_.Port -in $Ports } |
        ForEach-Object { [pscustomobject]@{ LocalPort=$_.Port; LocalAddress=$_.Address.ToString() } }
}

function Read-ColdSystemConnections([int[]]$Ports) {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpConnections() |
        Where-Object { $_.LocalEndPoint.Port -in $Ports -or
            ([Net.IPAddress]::IsLoopback($_.RemoteEndPoint.Address) -and $_.RemoteEndPoint.Port -in $Ports) } |
        ForEach-Object { [pscustomobject]@{ State=[int]$_.State; LocalPort=$_.LocalEndPoint.Port
            LocalAddress=$_.LocalEndPoint.Address.ToString(); RemotePort=$_.RemoteEndPoint.Port
            RemoteAddress=$_.RemoteEndPoint.Address.ToString() } }
}

function Test-ColdPortRefused([int]$Port) {
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect([Net.IPAddress]::Loopback,$Port,$null,$null)
        try {
            if (-not $pending.AsyncWaitHandle.WaitOne(4000)) { return $false }
            $client.EndConnect($pending)
            return $false
        } finally { $pending.AsyncWaitHandle.Close() }
    } catch [Net.Sockets.SocketException] {
        return $_.Exception.GetBaseException().SocketErrorCode -eq [Net.Sockets.SocketError]::ConnectionRefused
    } finally { $client.Close() }
}

function Get-ColdNetwork([int[]]$OwnerIds,[int[]]$ServicePorts,[int[]]$ObservedPorts) {
    $tcp = @(Read-ColdPorts $OwnerIds $ObservedPorts)
    $tracked = @(@(8080,8188,9875) + @($ObservedPorts | Where-Object { $_ }) +
        @($tcp | Where-Object { $_.OwningProcess -in $OwnerIds } | ForEach-Object { $_.LocalPort }) | Sort-Object -Unique)
    if (@($tracked | Where-Object { $_ -notin 8080,8188,9875 }).Count) {
        # Include all owners on an auxiliary port, even if a candidate still has a stale row there.
        $tcp = @(Read-ColdPorts $OwnerIds $tracked)
        if (@($tcp | Where-Object { $_.OwningProcess -in $OwnerIds -and $_.LocalPort -notin $tracked }).Count) {
            throw 'The service opened another TCP port during the check. Retry after its work finishes.'
        }
    }
    $listeners = @(Read-ColdSystemListeners $tracked)
    $peers = @(Read-ColdSystemConnections $tracked)
    $refused = @(foreach ($port in $ServicePorts | Sort-Object -Unique) {
        if ($port -notin $listeners.LocalPort -and (Test-ColdPortRefused $port)) { $port }
    })
    [pscustomobject]@{ Ports=$tcp; SystemListeners=$listeners; SystemConnections=$peers; RefusedPorts=$refused }
}

function Read-ColdState {
    $sessionId = (Get-Process -Id $PID).SessionId
    $visible = @{}
    Get-Process | Where-Object { $_.SessionId -eq $sessionId -and $_.MainWindowHandle -ne 0 } |
        ForEach-Object { $visible[$_.Id] = $true }
    $processes = @(Get-CimInstance Win32_Process -ErrorAction Stop |
        Where-Object { $_.SessionId -eq $sessionId } |
        Select-Object ProcessId,ParentProcessId,SessionId,Name,ExecutablePath,CommandLine,CreationDate,@{n='Visible';e={$visible.ContainsKey([int]$_.ProcessId)}})
    $runtime = Join-Path $env:LOCALAPPDATA 'AecLite\runtime'
    $candidates = @($processes | Where-Object { Get-ColdServiceKind $_ $runtime })
    $servicePorts = @(foreach ($candidate in $candidates) {
        if ((Get-ColdServiceKind $candidate $runtime) -eq 'Qwen') { 8080 } else { 8188 }
    })
    $network = Get-ColdNetwork @($candidates | ForEach-Object { $_.ProcessId }) $servicePorts
    [pscustomobject]@{ Processes=$processes; Session=$sessionId; Ports=$network.Ports
        SystemListeners=$network.SystemListeners; SystemConnections=$network.SystemConnections
        RefusedPorts=$network.RefusedPorts; SampleUtc=[DateTime]::UtcNow.ToString('o') }
}

function Test-ColdArg([string]$Line, [string]$Value) {
    # Windows quotes full arguments containing spaces. Require token boundaries.
    return $Line -match ('(?:^|\s)"?' + [regex]::Escape($Value) + '"?(?=\s|$)')
}

function Get-ColdServiceKind($Row, [string]$Runtime) {
    if (-not $Row.ExecutablePath -or -not $Row.CommandLine) { return }
    $exe = [IO.Path]::GetFullPath($Row.ExecutablePath)
    if (-not $exe.StartsWith($Runtime + '\', [StringComparison]::OrdinalIgnoreCase)) { return }
    $relative = $exe.Substring($Runtime.Length + 1)
    if ($relative -match '^llama-[^\\]+\.zip-[0-9a-f]{12}\\(?:[^\\]+\\)*llama-server\.exe$' -and
        $Row.CommandLine -match '(?:^|\s)--alias\s+"?aec-qwen"?(?=\s|$)' -and
        $Row.CommandLine -match '(?:^|\s)--host\s+"?127\.0\.0\.1"?(?=\s|$)' -and
        $Row.CommandLine -match '(?:^|\s)--port\s+"?8080"?(?=\s|$)' -and
        $Row.CommandLine -match '(?:^|\s)--mmproj\s' -and (Test-ColdArg $Row.CommandLine '--jinja')) { return 'Qwen' }
    if ($relative -match '^ComfyUI_windows_portable_nvidia\.7z-[0-9a-f]{12}\\ComfyUI_windows_portable\\python_embeded\\python\.exe$' -and
        $Row.CommandLine -match '(?:^|\s)--listen\s+"?127\.0\.0\.1"?(?=\s|$)' -and
        $Row.CommandLine -match '(?:^|\s)--port\s+"?8188"?(?=\s|$)') {
        $main = Join-Path (Split-Path (Split-Path $exe -Parent) -Parent) 'ComfyUI\main.py'
        $config = Join-Path (Split-Path $Runtime -Parent) 'checkpoints.yaml'
        if ((Test-ColdArg $Row.CommandLine $main) -and (Test-ColdArg $Row.CommandLine $config) -and
            (Test-ColdArg $Row.CommandLine '--extra-model-paths-config') -and (Test-ColdArg $Row.CommandLine '--disable-all-custom-nodes')) { return 'ComfyUI' }
    }
}

function Get-ColdBlockers($State, [string]$Runtime, [string]$Kit) {
    $active = @{}
    foreach ($row in $State.Processes) {
        $active[[int]$row.ProcessId] = $row
        $name = $row.Name
        if ($name -in 'FreeCAD.exe','blender.exe','soffice.exe','soffice.bin' -or
            ($row.Visible -and $name -in 'msedge.exe','Photos.exe','Microsoft.Photos.exe','Hermes.exe')) {
            "Save your work and close $name (PID $($row.ProcessId))."
        } elseif ($name -in 'python.exe','pythonw.exe','hermes.exe' -and $row.CommandLine -and
                  ($row.CommandLine -match '(?i)[\\/]assets[\\/]presenter\.py"?(?:\s|$)' -or
                   (Test-ColdArg $row.CommandLine 'aec-present'))) {
            "Type exit in the previous AEC presenter (PID $($row.ProcessId)). Keep this PowerShell open."
        } elseif ($name -eq 'msedge.exe' -and $row.CommandLine -match '(?i)--user-data-dir=.*[\\/](?:AEC-Playbook[\\/]workspace|AecLite)[\\/](?:presentation-edge|runs[\\/]show-[^\\/ "]+[\\/]edge-profile)(?:["\s]|$)') {
            "Close the dedicated Edge presentation profile (PID $($row.ProcessId))."
        }

    }
    $reserved = @(8080,8188,9875)
    $expected = @{8080='Qwen';8188='ComfyUI'}
    $listeners = @($State.Ports | Where-Object { $_.State -eq 2 -and $_.LocalPort -in $reserved })
    foreach ($entry in $State.Ports | Where-Object { $_.State -notin 1,2,11,12 -and $_.LocalPort -in $reserved }) {
        $owner = $active[[int]$entry.OwningProcess]
        if (-not $owner -or -not $expected.ContainsKey([int]$entry.LocalPort) -or
            (Get-ColdServiceKind $owner $Runtime) -ne $expected[[int]$entry.LocalPort]) {
            "Inspect port $($entry.LocalPort) (PID $($entry.OwningProcess)). Another process owns a reserved endpoint."
        }
    }
    foreach ($endpoint in $State.SystemListeners | Where-Object { $_.LocalPort -in $reserved }) {
        $matching = @($listeners | Where-Object { $_.LocalPort -eq $endpoint.LocalPort -and $_.LocalAddress -eq $endpoint.LocalAddress })
        if ($matching.Count -eq 0 -and $endpoint.LocalAddress -eq '127.0.0.1' -and $expected.ContainsKey([int]$endpoint.LocalPort)) {
            $matching = @($State.Ports | Where-Object { $_.LocalPort -eq $endpoint.LocalPort -and
                $_.LocalAddress -eq $endpoint.LocalAddress -and $_.RemotePort -eq 0 -and $active.ContainsKey([int]$_.OwningProcess) -and
                (Get-ColdServiceKind $active[[int]$_.OwningProcess] $Runtime) -eq $expected[[int]$endpoint.LocalPort] })
        }
        if ($matching.Count -eq 0) {
            "Windows reports a listener on $($endpoint.LocalAddress) port $($endpoint.LocalPort) without a TCP owner in the same inventory. Inspect that endpoint before retrying."
        }
    }
    foreach ($listener in $State.Ports | Where-Object { $_.State -eq 2 -and $_.LocalPort -notin $reserved }) {
        $owner = $active[[int]$listener.OwningProcess]
        if ($owner -and (Get-ColdServiceKind $owner $Runtime) -and -not (Test-ColdLoopback $listener.LocalAddress)) {
            "Inspect the non-loopback listener on port $($listener.LocalPort) (PID $($listener.OwningProcess)). Close its clients before retrying."
        }
    }
    foreach ($listener in $listeners) {
        $owner = $active[[int]$listener.OwningProcess]
        $kind = if ($owner) { Get-ColdServiceKind $owner $Runtime }
        if ($listener.LocalAddress -ne '127.0.0.1' -or -not $expected.ContainsKey([int]$listener.LocalPort) -or $kind -ne $expected[[int]$listener.LocalPort]) {
            "Inspect the listener on port $($listener.LocalPort) (PID $($listener.OwningProcess)). Close its owning application before retrying."
        } elseif (Test-ColdActiveClient $State.Ports $listener.OwningProcess) {
            "$kind has an active connection. Finish its requests and close its clients, then retry."
        }
    }
}

function Get-ColdObservation($State, [string]$Runtime) {
    $services = @(foreach ($row in $State.Processes) {
        $kind = Get-ColdServiceKind $row $Runtime
        if (-not $kind) { continue }
        $port = if ($kind -eq 'Qwen') { 8080 } else { 8188 }
        $owned = @($State.Ports | Where-Object { $_.OwningProcess -eq $row.ProcessId })
        $listener = @($owned | Where-Object { $_.State -eq 2 -and $_.LocalAddress -eq '127.0.0.1' -and $_.LocalPort -eq $port })
        $created = $row.CreationDate
        if ($created -is [datetime]) { $created = $created.ToUniversalTime().ToString('o') }
        [pscustomobject]@{ kind=$kind; pid=[int]$row.ProcessId; created=$created; parent=$row.ParentProcessId
            port=$port; owns_listener=($listener.Count -gt 0); tcp_rows=$owned.Count
            local_ports=@($owned | ForEach-Object { $_.LocalPort } | Sort-Object -Unique) }
    })
    $sampleUtc = if ($State.SampleUtc) { $State.SampleUtc } else { [DateTime]::UtcNow.ToString('o') }
    [pscustomobject]@{ utc=$sampleUtc; services=$services
        tcp=@($State.Ports | Select-Object State,LocalPort,LocalAddress,OwningProcess,RemotePort,RemoteAddress)
        os_listeners=@($State.SystemListeners | Select-Object LocalPort,LocalAddress)
        os_connections=@($State.SystemConnections | Select-Object State,LocalPort,LocalAddress,RemotePort,RemoteAddress)
        refused_ports=@($State.RefusedPorts | Where-Object { $_ }) }
}

function Test-ColdLoopback([string]$Address) {
    $parsed = $null
    return [Net.IPAddress]::TryParse($Address,[ref]$parsed) -and [Net.IPAddress]::IsLoopback($parsed)
}

function Test-ColdSelfPeer($Peer,$Owned) {
    if (-not (Test-ColdLoopback $Peer.LocalAddress) -or -not (Test-ColdLoopback $Peer.RemoteAddress) -or
        $Peer.LocalPort -eq $Peer.RemotePort -or $Peer.LocalPort -in 8080,8188,9875 -or $Peer.RemotePort -in 8080,8188,9875) { return $false }
    $one = @($Owned | Where-Object { $_.LocalPort -eq $Peer.LocalPort -and $_.RemotePort -eq $Peer.RemotePort -and
        $_.LocalAddress -eq $Peer.LocalAddress -and $_.RemoteAddress -eq $Peer.RemoteAddress })
    $other = @($Owned | Where-Object { $_.LocalPort -eq $Peer.RemotePort -and $_.RemotePort -eq $Peer.LocalPort -and
        $_.LocalAddress -eq $Peer.RemoteAddress -and $_.RemoteAddress -eq $Peer.LocalAddress })
    return ($one.Count -eq 1 -and $other.Count -eq 1)
}

function Test-ColdActiveClient($Ports, [int]$OwnerId) {
    $owned = @($Ports | Where-Object { $_.OwningProcess -eq $OwnerId })
    $established = @($owned | Where-Object { $_.State -eq 5 })
    foreach ($peer in $owned | Where-Object { $_.State -in 3,4,5,6,7,8,9,10 }) {
        if ($peer.State -ne 5 -or -not (Test-ColdSelfPeer $peer $established)) { return $true }
    }
    return $false
}

function Test-ColdUnbound($State,$Row,[int]$Port) {
    # "Unbound" is the receipt mode for a confirmed offline API; private auxiliary sockets may survive.
    if ($null -eq $State.SystemListeners -or $null -eq $State.Ports -or $null -eq $State.SystemConnections -or
        $Port -notin $State.RefusedPorts) { return $false }
    $owned = @($State.Ports | Where-Object { $_.OwningProcess -eq $Row.ProcessId })
    $localPorts = @(@($Port) + @($owned | ForEach-Object { $_.LocalPort }) | Sort-Object -Unique)
    if (@($State.Ports | Where-Object { $_.LocalPort -in $localPorts -and $_.OwningProcess -ne $Row.ProcessId }).Count) { return $false }
    foreach ($listener in $State.SystemListeners | Where-Object { $_.LocalPort -in $localPorts }) {
        if ($listener.LocalPort -in 8080,8188,9875 -or -not (Test-ColdLoopback $listener.LocalAddress)) { return $false }
        if (-not @($owned | Where-Object { $_.LocalAddress -eq $listener.LocalAddress -and
            $_.LocalPort -eq $listener.LocalPort -and $_.State -eq 2 }).Count) { return $false }
    }
    foreach ($peer in $State.SystemConnections | Where-Object { $_.State -notin 1,11,12 -and
        ($_.LocalPort -in $localPorts -or ((Test-ColdLoopback $_.RemoteAddress) -and $_.RemotePort -in $localPorts)) }) {
        if ($peer.State -ne 5 -or -not (Test-ColdSelfPeer $peer $owned) -or
            -not (Test-ColdSelfPeer $peer @($State.SystemConnections | Where-Object { $_.State -eq 5 }))) { return $false }
    }
    foreach ($endpoint in $owned) {
        if ($endpoint.LocalPort -in 8080,8188,9875 -and $endpoint.LocalPort -ne $Port) { return $false }
        if ($endpoint.State -eq 0 -and $endpoint.RemotePort -gt 0 -and
            -not (Test-ColdSelfPeer $endpoint $owned)) { return $false }
        if ($endpoint.State -eq 2) {
            if ($endpoint.LocalPort -eq $Port -or -not (Test-ColdLoopback $endpoint.LocalAddress)) { return $false }
        } elseif ($endpoint.State -notin 0,1,11,12) {
            if ($endpoint.State -ne 5 -or -not (Test-ColdSelfPeer $endpoint $owned)) { return $false }
            if (-not @($State.SystemConnections | Where-Object { $_.State -eq 5 -and
                $_.LocalPort -eq $endpoint.LocalPort -and $_.RemotePort -eq $endpoint.RemotePort -and
                $_.LocalAddress -eq $endpoint.LocalAddress -and $_.RemoteAddress -eq $endpoint.RemoteAddress }).Count) { return $false }
        } elseif (-not (Test-ColdLoopback $endpoint.LocalAddress) -and $endpoint.LocalAddress -notin '0.0.0.0','::') { return $false }
    }
    return $true
}

function Test-ColdApiOwner($State,$Row,[int]$Port) {
    $atPort = @($State.Ports | Where-Object { $_.LocalPort -eq $Port })
    if (-not @($atPort | Where-Object { $_.LocalAddress -eq '127.0.0.1' -and $_.RemotePort -eq 0 -and $_.OwningProcess -eq $Row.ProcessId }).Count -or
        @($atPort | Where-Object { $_.OwningProcess -ne $Row.ProcessId -and $_.OwningProcess -ne 0 }).Count) { return $false }
    $owned = @($State.Ports | Where-Object { $_.OwningProcess -eq $Row.ProcessId })
    foreach ($endpoint in $owned) {
        if ($endpoint.RemotePort -le 0) { continue }
        if (-not (Test-ColdLoopback $endpoint.RemoteAddress)) { return $false }
        $foreign = @($State.Ports | Where-Object { $_.LocalPort -eq $endpoint.RemotePort -and
            $_.RemotePort -eq $endpoint.LocalPort -and $_.LocalAddress -eq $endpoint.RemoteAddress -and
            $_.RemoteAddress -eq $endpoint.LocalAddress -and $_.OwningProcess -notin 0,$PID,$Row.ProcessId })
        if ($foreign.Count) { return $false }
    }
    $ports = @($owned | ForEach-Object { $_.LocalPort })
    return -not @($State.SystemListeners | Where-Object { $_.LocalPort -in $ports -and -not (Test-ColdLoopback $_.LocalAddress) }).Count
}

function Open-ColdApiProof([int]$Port) {
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect([Net.IPAddress]::Loopback,$Port,$null,$null)
        try {
            if (-not $pending.AsyncWaitHandle.WaitOne(4000)) { throw "Port $Port timed out." }
            $client.EndConnect($pending)
        } finally { $pending.AsyncWaitHandle.Close() }
        return $client
    } catch { $client.Close(); throw }
}

function Assert-ColdApiProof([int]$Port,[int]$ClientPort,[int]$OwnerId) {
    $rows = @(Read-ColdPorts @($OwnerId) | Where-Object { $_.LocalPort -eq $Port })
    $exact = @($rows | Where-Object { $_.LocalAddress -eq '127.0.0.1' -and $_.RemoteAddress -eq '127.0.0.1' -and $_.RemotePort -eq $ClientPort })
    if ($exact.Count -ne 1 -or $exact[0].OwningProcess -ne $OwnerId -or
        @($rows | Where-Object { $_.OwningProcess -notin 0,$OwnerId }).Count) {
        throw "Windows could not bind the live connection on port $Port to PID $OwnerId."
    }
}

function Read-ColdApiJson([int]$Port,[string]$Path) {
    $request = [Net.HttpWebRequest]::Create("http://127.0.0.1:$Port$Path")
    $request.Proxy = $null
    $request.AllowAutoRedirect = $false
    $request.KeepAlive = $false
    $request.Timeout = 5000
    $request.ReadWriteTimeout = 5000
    $response = $request.GetResponse()
    try {
        if ([int]$response.StatusCode -ne 200) { throw "HTTP $([int]$response.StatusCode) from $Path." }
        $reader = [IO.StreamReader]::new($response.GetResponseStream())
        try {
            # Preserve JSON array shape in both Windows PowerShell and newer PowerShell.
            try {
                $wrapper = ConvertFrom-Json -InputObject ('{"response":' + $reader.ReadToEnd() + '}') -ErrorAction Stop
            } catch { throw "The application returned unreadable JSON from $Path." }
            return ,$wrapper.response
        } finally { $reader.Dispose() }
    } finally { $response.Dispose() }
}

function Get-ColdApiStatus([string]$Kind,[int]$Port,[int]$OwnerId) {
    $client = Open-ColdApiProof $Port
    try {
        $clientPort = $client.Client.LocalEndPoint.Port
        Assert-ColdApiProof $Port $clientPort $OwnerId
        $result = [ordered]@{kind=$Kind;pid=$OwnerId;port=$Port;client_port=$clientPort;utc=[DateTime]::UtcNow.ToString('o')}
        if ($Kind -eq 'Qwen') {
            $models = Read-ColdApiJson $Port '/v1/models'
            if ($models.data -isnot [array] -or @($models.data).Count -ne 1 -or $models.data[0].id -cne 'aec-qwen') { throw 'The expected aec-qwen model is unavailable.' }
            $slots = Read-ColdApiJson $Port '/slots'
            if ($slots -isnot [array] -or $slots.Count -eq 0 -or @($slots | Where-Object { $_.is_processing -isnot [bool] }).Count) { throw 'Qwen returned unreadable slot status.' }
            if (@($slots | Where-Object { $_.is_processing }).Count) { throw 'Qwen is processing a request. Wait for it to finish.' }
            $result.slots=$slots.Count
        } else {
            $queue = Read-ColdApiJson $Port '/queue'
            if ($queue.queue_running -isnot [array] -or $queue.queue_pending -isnot [array]) { throw 'ComfyUI returned unreadable queue status.' }
            if ($queue.queue_running.Count -or $queue.queue_pending.Count) { throw 'ComfyUI has running or pending work. Wait for its queue to finish.' }
            $result.running=0
            $result.pending=0
        }
        Assert-ColdApiProof $Port $clientPort $OwnerId
        $result.idle=$true
        return [pscustomobject]$result
    } finally { $client.Close() }
}

function Confirm-ColdUnbound($Services) {
    $names = ($Services | ForEach-Object { "$($_.kind) (PID $($_.pid))" }) -join ', '
    if (-not [Environment]::UserInteractive -or [Console]::IsInputRedirected) { return $false }
    try {
        foreach ($item in $Services) {
            $status = if ($item.mode -eq 'api') { 'live API verified idle' } else { 'API offline; queue unavailable' }
            Write-Host "$($item.kind) (PID $($item.pid)) - $status"
        }
        $answer = Read-Host "At this prompt type STOP to end only $names for this cold start, or press Enter to keep them running"
        return $answer -ceq 'STOP'
    } catch { return $false }
}

function Assert-ColdServiceInstall($Row, [string]$Kind, [string]$Runtime, [string]$Kit, [switch]$Unbound) {
    $manifest = Get-Content -LiteralPath (Join-Path $Kit 'support\assets.json') -Raw | ConvertFrom-Json
    $asset = if ($Kind -eq 'Qwen') { $manifest.assets | Where-Object { $_.file -like 'llama-*.zip' } }
        else { $manifest.assets | Where-Object { $_.group -eq 'comfy' } }
    if (@($asset).Count -ne 1) { throw "Cannot establish the pinned $Kind release." }
    if ($Unbound -and $Kind -eq 'Qwen') {
        foreach ($pair in @(@('-m','Qwen*.gguf'),@('--mmproj','mmproj-F16.gguf'))) {
            $weight = @($manifest.assets | Where-Object { $_.group -eq 'models' -and $_.file -like $pair[1] })
            $pattern = '(?i)(?:^|\s)' + $pair[0] + '\s+(?:"(?<file>[^"]+)"|(?<file>[^\s"]+))(?=\s|$)'
            $argsFound = [regex]::Matches($Row.CommandLine,$pattern)
            if ($argsFound.Count -ne 1 -or $weight.Count -ne 1 -or
                -not [IO.Path]::IsPathRooted($argsFound[0].Groups['file'].Value) -or
                [IO.Path]::GetFileName($argsFound[0].Groups['file'].Value) -ne $weight[0].file) {
                throw "Unbound Qwen PID $($Row.ProcessId) does not match the kit's $($pair[0]) model. Inspect its owner before closing it."
            }
        }
        if ($Row.CommandLine -notmatch '(?:^|\s)--parallel\s+1(?=\s|$)' -or
            $Row.CommandLine -notmatch '(?:^|\s)--n-gpu-layers\s+999(?=\s|$)') {
            throw "Unbound Qwen PID $($Row.ProcessId) differs from the kit launch arguments."
        }
    } elseif ($Unbound -and (-not (Test-ColdArg $Row.CommandLine '-s') -or -not (Test-ColdArg $Row.CommandLine '--disable-dynamic-vram'))) {
        throw "Unbound ComfyUI PID $($Row.ProcessId) differs from the kit launch arguments."
    }
    $dir = Join-Path $Runtime ($asset.file + '-' + $asset.sha256.Substring(0,12))
    $marker = Join-Path $dir '.archive-sha256'
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf) -or
        (Get-Content -LiteralPath $marker -Raw).Trim() -ne $asset.sha256) {
        throw "Cannot verify the $Kind runtime marker. Inspect PID $($Row.ProcessId) and stop it manually if appropriate."
    }
    $name = if ($Kind -eq 'Qwen') { 'llama-server.exe' } else { 'python.exe' }
    $suffix = if ($Kind -eq 'Qwen') { '\llama-server.exe' } else { '\python_embeded\python.exe' }
    $exe = @(Get-ChildItem -LiteralPath $dir -Filter $name -File -Recurse |
        Where-Object { $_.FullName.EndsWith($suffix,[StringComparison]::OrdinalIgnoreCase) })
    if ($exe.Count -ne 1 -or $exe[0].FullName -ne $Row.ExecutablePath) {
        throw "The $Kind listener is outside the pinned installation. Inspect PID $($Row.ProcessId) and close the owning service."
    }
}

function Stop-ColdService($Row, [string]$Kind, [string]$Runtime, [switch]$Unbound, [string]$Kit, [int[]]$ObservedPorts, [switch]$ApiVerified) {
    # Retain a handle before the identity recheck so PID recycling cannot target a different process.
    $process = Get-Process -Id $Row.ProcessId -ErrorAction Stop
    try {
        $null = $process.Handle
        $current = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$Row.ProcessId) -ErrorAction Stop
        if (-not $current -or $current.CreationDate -ne $Row.CreationDate -or $current.ExecutablePath -ne $Row.ExecutablePath -or
            $current.CommandLine -cne $Row.CommandLine -or
            (Get-ColdServiceKind $current $Runtime) -ne $Kind -or $current.SessionId -ne (Get-Process -Id $PID).SessionId) {
            throw "$Kind process ownership changed. Retry the cold rehearsal."
        }
        $port = if ($Kind -eq 'Qwen') { 8080 } else { 8188 }
        if ($Unbound -or $ApiVerified) { Assert-ColdServiceInstall $current $Kind $Runtime $Kit -Unbound }
        if ($Kind -eq 'ComfyUI' -and -not $Unbound -and -not $ApiVerified) {
            $queue = Invoke-RestMethod 'http://127.0.0.1:8188/queue' -TimeoutSec 5 -DisableKeepAlive
            if ($null -eq $queue.queue_running -or $null -eq $queue.queue_pending -or
                @($queue.queue_running).Count -or @($queue.queue_pending).Count) {
                throw 'Wait for the ComfyUI queue to finish, then retry.'
            }
        }
        if ($ApiVerified) {
            $fresh = Get-ColdNetwork @([int]$Row.ProcessId) @() $ObservedPorts
            if (-not (Test-ColdApiOwner $fresh $Row $port)) { throw "$Kind port ownership changed after confirmation." }
            $null = Get-ColdApiStatus $Kind $port $Row.ProcessId
        } elseif ($Unbound) {
            $fresh = Get-ColdNetwork @([int]$Row.ProcessId) @($port) $ObservedPorts
            $nowPorts = @($fresh.Ports | Where-Object { $_.OwningProcess -eq $Row.ProcessId } | ForEach-Object { $_.LocalPort } | Sort-Object -Unique)
            if (-not (Test-ColdUnbound $fresh $Row $port) -or
                ($PSBoundParameters.ContainsKey('ObservedPorts') -and ($ObservedPorts -join ',') -ne ($nowPorts -join ','))) {
                throw "$Kind TCP ownership changed after confirmation. Retry the cold rehearsal."
            }
        } else {
            $connections = @(Read-ColdPorts @([int]$Row.ProcessId))
            $atPort = @($connections | Where-Object { $_.State -eq 2 -and $_.LocalPort -eq $port })
            if ($atPort.Count -ne 1 -or $atPort[0].OwningProcess -ne $Row.ProcessId -or $atPort[0].LocalAddress -ne '127.0.0.1') {
                throw "$Kind listener ownership changed. Retry the cold rehearsal."
            }
            if (Test-ColdActiveClient $connections $Row.ProcessId) { throw "$Kind still has an active client. Close it and retry." }
        }
        $process.Kill()
        if (-not $process.WaitForExit(10000)) { throw "$Kind did not exit." }
    } finally { $process.Dispose() }
}

function Initialize-ColdStation([string]$Kit) {
    $runtime = Join-Path $env:LOCALAPPDATA 'AecLite\runtime'
    $folder = Join-Path $env:LOCALAPPDATA 'AEC-Playbook\cold-starts'
    [void][IO.Directory]::CreateDirectory($folder)
    $path = Join-Path $folder (([guid]::NewGuid().ToString('N')) + '.json')
    $receipt = [ordered]@{ version=3; observations=@(); app_checks=@(); unbound_decision='not_requested'; unbound_pids=@(); checked_utc=[DateTime]::UtcNow.ToString('o'); machine=$env:COMPUTERNAME
        state='checking'; ports=@(8080,8188,9875); stopped=@(); blockers=@() }
    try {
        $unbound = @()
        for ($sample=0; $sample -lt 2; $sample++) {
            $state = Read-ColdState
            $receipt.session = $state.Session
            $observation = Get-ColdObservation $state $runtime
            $receipt.observations += $observation
            $receipt.blockers = @(Get-ColdBlockers $state $runtime $Kit)
            if ($receipt.blockers.Count) { throw ($receipt.blockers -join [Environment]::NewLine) }
            $missing = @($observation.services | Where-Object { -not $_.owns_listener })
            if (-not $missing.Count) { break }
            if ($sample -eq 0) {
                $first = $state
                Start-Sleep -Seconds 3
                continue
            }
            foreach ($service in $missing) {
                $row = $state.Processes | Where-Object { $_.ProcessId -eq $service.pid }
                $prior = $first.Processes | Where-Object { $_.ProcessId -eq $service.pid }
                $priorPorts = @($first.Ports | Where-Object { $_.OwningProcess -eq $service.pid } | ForEach-Object { $_.LocalPort } | Sort-Object -Unique)
                $stable = $prior -and $null -ne $row.CreationDate -and $prior.CreationDate -eq $row.CreationDate -and
                    $prior.SessionId -eq $row.SessionId -and $prior.ExecutablePath -eq $row.ExecutablePath -and $prior.CommandLine -ceq $row.CommandLine
                if ($stable -and ($priorPorts -join ',') -eq ($service.local_ports -join ',') -and
                    (Test-ColdUnbound $first $prior $service.port) -and (Test-ColdUnbound $state $row $service.port)) {
                    $mode = 'unbound'
                } elseif ($stable -and $service.port -notin $first.RefusedPorts -and $service.port -notin $state.RefusedPorts -and
                    (Test-ColdApiOwner $first $prior $service.port) -and (Test-ColdApiOwner $state $row $service.port)) {
                    Assert-ColdServiceInstall $row $service.kind $runtime $Kit -Unbound
                    $receipt.app_checks += Get-ColdApiStatus $service.kind $service.port $service.pid
                    $mode = 'api'
                } else {
                    $receipt.blockers += "Cannot establish that $($service.kind) (PID $($service.pid)) owns its expected listener or is safely unbound. Review $path."
                    continue
                }
                $service | Add-Member -NotePropertyName mode -NotePropertyValue $mode
                $unbound += $service
            }
            if ($receipt.blockers.Count) { throw ($receipt.blockers -join [Environment]::NewLine) }
        }
        foreach ($row in $state.Processes) {
            $kind = Get-ColdServiceKind $row $runtime
            if ($kind) { Assert-ColdServiceInstall $row $kind $runtime $Kit -Unbound:($row.ProcessId -in @($unbound | ForEach-Object { $_.pid })) }
        }
        if ($unbound.Count) {
            $receipt.unbound_pids = @($unbound | ForEach-Object { $_.pid })
            if (-not (Confirm-ColdUnbound $unbound)) {
                $receipt.unbound_decision = 'declined'
                throw "Cold rehearsal needs operator confirmation to stop the listed demo services. Review $path and rerun interactively when ready."
            }
            $receipt.unbound_decision = 'approved'
            $receipt.consent_utc = [DateTime]::UtcNow.ToString('o')
            foreach ($service in $unbound | Where-Object { $_.mode -eq 'api' }) {
                $receipt.app_checks += Get-ColdApiStatus $service.kind $service.port $service.pid
            }
        }
        foreach ($row in $state.Processes) {
            $kind = Get-ColdServiceKind $row $runtime
            if ($kind) {
                $service = $unbound | Where-Object { $_.pid -eq $row.ProcessId }
                $mode = if ($service) { $service.mode } else { 'listening' }
                $options = @{}
                if ($service) { $options.ObservedPorts = @($service.local_ports) }
                if ($mode -eq 'api') { $options.ApiVerified = $true }
                Stop-ColdService $row $kind $runtime -Unbound:($mode -eq 'unbound') -Kit $Kit @options
                $receipt.stopped += [ordered]@{ name=$kind; pid=[int]$row.ProcessId; mode=$mode }
                Write-Host "Stopped the verified Station $kind service ($mode)."
            }
        }
        $final = Read-ColdState
        $last = Get-ColdObservation $final $runtime
        $receipt.observations += $last
        $receipt.blockers = @(Get-ColdBlockers $final $runtime $Kit)
        $remaining = @($final.Ports | Where-Object { $_.State -eq 2 -and $_.LocalPort -in $receipt.ports })
        if ($receipt.blockers.Count -or $remaining.Count -or $last.services.Count -or @($final.SystemListeners).Count) { throw 'The Station changed during the cold check. Retry once the apps and services have closed.' }
        $receipt.state = 'cold'
    } catch {
        $receipt.state = 'blocked'
        $receipt.detail = $_.Exception.Message
        Write-Host 'If the services cannot be verified, save your work and restart Windows. Then open the installed kit and run .\Start-Station.ps1 for the normal first-use launch.'
        throw
    } finally {
        $receipt.finished_utc = [DateTime]::UtcNow.ToString('o')
        [IO.File]::WriteAllText($path,($receipt | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
        Write-Host "Cold-start receipt: $path"
    }
    return $path
}
