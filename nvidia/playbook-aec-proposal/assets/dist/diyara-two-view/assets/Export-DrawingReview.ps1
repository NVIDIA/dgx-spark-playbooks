[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RunDirectory,
    [switch]$OpenInPhotos
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$storageFile = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$storageFolder = [Windows.Storage.StorageFolder,Windows.Storage,ContentType=WindowsRuntime]
$pdfDocument = [Windows.Data.Pdf.PdfDocument,Windows.Data.Pdf,ContentType=WindowsRuntime]
$renderOptions = [Windows.Data.Pdf.PdfPageRenderOptions,Windows.Data.Pdf,ContentType=WindowsRuntime]
$encoder = [Windows.Graphics.Imaging.BitmapEncoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$memoryStream = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$operation = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$action = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
function Await-Result($Async, [type]$ResultType) {
    $task = $operation.MakeGenericMethod($ResultType).Invoke($null, @($Async))
    return $task.GetAwaiter().GetResult()
}

$run = (Resolve-Path -LiteralPath $RunDirectory).ProviderPath
$gallery = Join-Path $run 'drawing-review'
$codes = @('DW-01','DW-02','DW-03','DW-04','DW-05','DW-06','DW-07','A-104')
$cad = Get-Content -LiteralPath (Join-Path $run 'cad-result.json') -Raw | ConvertFrom-Json
if ($null -ne $cad.drawing_codes) {
    if (($cad.drawing_codes -join ',') -notin @('DW-01,DW-02,DW-03','DW-01,DW-02,DW-03,DW-04',($codes -join ','))) {
        throw 'Unrecognized issued drawing set.'
    }
    $codes = $cad.drawing_codes
}
if ($OpenInPhotos) {
    # Target the Photos package explicitly.
    # File activation carries the sibling query that Photos uses for Left / Right navigation.
    $launcher = [Windows.System.Launcher,Windows.System,ContentType=WindowsRuntime]
    $optionsType = [Windows.System.LauncherOptions,Windows.System,ContentType=WindowsRuntime]
    $folder = Await-Result ($storageFolder::GetFolderFromPathAsync($gallery)) $storageFolder
    $first = Await-Result ($folder.GetFileAsync('01 - DW-01.png')) $storageFile
    $options = [Activator]::CreateInstance($optionsType)
    $options.NeighboringFilesQuery = $folder.CreateFileQuery()
    $options.TargetApplicationPackageFamilyName = 'Microsoft.Windows.Photos_8wekyb3d8bbwe'
    $ok = Await-Result ($launcher::LaunchFileAsync($first,$options)) ([bool])
    if (-not $ok) { throw 'Windows could not activate Microsoft Photos for the drawing folder.' }
    return
}

[IO.Directory]::CreateDirectory($gallery) | Out-Null
for ($i = 0; $i -lt $codes.Count; $i++) {
    $code = $codes[$i]
    $file = if ($code -eq 'A-104') { Join-Path $run 'A-104.pdf' } else { Join-Path $run "drawings_live_01\$code.pdf" }
    $source = Await-Result ($storageFile::GetFileFromPathAsync($file)) $storageFile
    $pdf = Await-Result ($pdfDocument::LoadFromFileAsync($source)) $pdfDocument
    if ($pdf.PageCount -ne 1) { throw "Expected one issued page for $code." }
    $page = $pdf.GetPage(0)
    $stream = [Activator]::CreateInstance($memoryStream)
    try {
        $options = [Activator]::CreateInstance($renderOptions)
        $options.DestinationWidth = 2400
        $options.BitmapEncoderId = $encoder::PngEncoderId
        $task = $action.Invoke($null, @($page.RenderToStreamAsync($stream,$options)))
        $task.GetAwaiter().GetResult() | Out-Null
        $stream.Seek(0)
        $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
        $name = '{0:D2} - {1}.png' -f ($i+1), $code
        $dest = Join-Path $gallery $name
        $sink = [IO.File]::Create($dest)
        try { $reader.CopyTo($sink) } finally { $sink.Dispose(); $reader.Dispose() }
    } finally { $stream.Dispose(); $page.Dispose() }
}
