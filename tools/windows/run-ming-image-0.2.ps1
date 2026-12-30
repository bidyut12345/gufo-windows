# Serve Ming-Image-0.2-Design on Windows together with the Image Studio WebUI.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-ming-image-0.2.ps1
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-ming-image-0.2.ps1 -NoWebUi
param(
  [string]$ModelLocation = "C:\AI\gufo-image-models-ming-02",
  [string]$ModelName = "Ming-Image-0.2-Design",
  [string]$BindHost = "127.0.0.1",
  [string]$WebHost = "0.0.0.0",
  [int]$Port = 8080,
  [int]$BackendPort = 8081,
  [int]$MaxRequestBytes = 33554432,
  [string]$SeedVr2Dir = "",
  [string]$UpscaleCacheDir = "",
  [string]$DefaultUpscaler = "quality",
  [switch]$NoWebUi,
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lan.ps1")

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$candidates = @(
  (Join-Path $repoRoot "build\windows-release\gufo.exe"),
  (Join-Path $repoRoot "build\release\gufo.exe")
)
$gufoExe = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $gufoExe) {
  $cmd = Get-Command gufo.exe -ErrorAction SilentlyContinue
  if ($cmd) { $gufoExe = $cmd.Source }
}
if (-not $gufoExe) {
  throw "gufo.exe not found in build\windows-release, build\release, or PATH."
}

$modelCandidates = @(
  $ModelLocation,
  (Join-Path $ModelLocation "ming-image-0.2-design"),
  (Join-Path $ModelLocation "models\ming-image-0.2-design"),
  (Join-Path $ModelLocation $ModelName)
)
$modelDir = $modelCandidates | Where-Object {
  $_ -and (Test-Path (Join-Path $_ "transformer\config.json"))
} | Select-Object -First 1
if (-not $modelDir) {
  throw "Ming-Image-0.2-Design model (with transformer\config.json) not found under '$ModelLocation'."
}

function Get-FreePort {
  param([int]$StartPort, [int[]]$Exclude = @())
  $p = $StartPort
  while ($p -lt 65535) {
    if ($Exclude -notcontains $p) {
      $inUse = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
      if (-not $inUse) {
        try {
          $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $p)
          $listener.Start()
          $listener.Stop()
          return $p
        } catch {}
      }
    }
    $p++
  }
  throw "No free port found starting from $StartPort"
}

$Port = Get-FreePort -StartPort $Port
$gufoPort = if ($NoWebUi) { $Port } else { Get-FreePort -StartPort $BackendPort -Exclude @($Port) }
$gufoArgs = @(
  "serve",
  "--host", $BindHost,
  "--port", "$gufoPort",
  "--max-request-bytes", "$MaxRequestBytes",
  "--no-webui",
  "image",
  "--model", $modelDir,
  "--served-model-name", $ModelName
)

$loraSearchRoots = @(
  (Join-Path $modelDir "lora"),
  (Join-Path $modelDir "loras")
)
$seenLoras = @{}
foreach ($loraRoot in $loraSearchRoots) {
  if (-not (Test-Path $loraRoot)) { continue }
  foreach ($loraFile in Get-ChildItem -Path $loraRoot -Recurse -Filter "*.safetensors" -File | Sort-Object FullName) {
    $loraName = ($loraFile.BaseName -replace '[^A-Za-z0-9_.-]', '_')
    if ($seenLoras.ContainsKey($loraName)) { continue }
    $seenLoras[$loraName] = $true
    $gufoArgs += @("--lora", "${loraName}=$($loraFile.FullName)")
  }
}

Write-Host "Starting Gufo Ming-Image-0.2-Design server: $gufoExe $($gufoArgs -join ' ')"
$gufoProc = Start-Process -FilePath $gufoExe -ArgumentList $gufoArgs -NoNewWindow -PassThru

$webProc = $null
try {
  if (-not $NoWebUi) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
      throw "python not found in PATH; pass -NoWebUi or install Python 3."
    }
    $webuiScript = Join-Path $PSScriptRoot "image-webui.py"
    $webArgs = @(
      $webuiScript,
      "--host", $WebHost,
      "--port", "$Port",
      "--backend", "http://${BindHost}:${gufoPort}",
      "--model", $ModelName,
      "--gufo-exe", $gufoExe,
      "--default-upscaler", $DefaultUpscaler,
      "--parent-pid", "$($gufoProc.Id)"
    )
    if ($SeedVr2Dir) {
      $webArgs += @("--seedvr2-dir", $SeedVr2Dir)
    }
    if ($UpscaleCacheDir) {
      $webArgs += @("--upscale-cache-dir", $UpscaleCacheDir)
    }
    $webProc = Start-Process -FilePath $pythonCmd.Source -ArgumentList $webArgs -NoNewWindow -PassThru
    $webUrl = "http://127.0.0.1:${Port}/"
    Show-WebUiUrls -WebHost $WebHost -Port $Port -Label "Ming-Image-0.2 WebUI"
    if (-not $NoBrowser) {
      Start-Process $webUrl | Out-Null
    }
  }

  Wait-Process -Id $gufoProc.Id
} finally {
  if ($webProc -and -not $webProc.HasExited) {
    Stop-Process -Id $webProc.Id -Force -ErrorAction SilentlyContinue
  }
  if ($gufoProc -and -not $gufoProc.HasExited) {
    Stop-Process -Id $gufoProc.Id -Force -ErrorAction SilentlyContinue
  }
}
