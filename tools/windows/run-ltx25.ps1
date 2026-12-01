# Serve LTX-2.5 text-to-video on Windows together with the Video Studio WebUI.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-ltx25.ps1
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-ltx25.ps1 -NoWebUi
param(
  [string]$ModelDir = "D:\gufo-ltx25-int8",
  [string]$JobsRoot = "",
  [string]$ModelName = "ltx-2.5",
  [string]$BindHost = "127.0.0.1",
  [string]$WebHost = "0.0.0.0",
  [int]$Port = 8080,
  [int]$BackendPort = 8081,
  [int64]$Ttl = 3153600000,
  [int]$MaxRequestBytes = 268435456,
  [string]$VisionBackend = "",
  [string]$VisionModel = "",
  [string]$VlmModel = "",
  [string]$VlmMmproj = "",
  [switch]$AutoVlm,
  [switch]$NoWebUi,
  [switch]$NoBrowser,
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$ExtraArgs = @()
)

if (-not $JobsRoot) {
  $JobsRoot = Join-Path $ModelDir "video-jobs"
}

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
if (-not (Test-Path $ModelDir)) {
  throw "LTX-2.5 model directory not found at '$ModelDir'."
}
$hasComponent = (Test-Path (Join-Path $ModelDir "diffusion_models")) -or
                (Test-Path (Join-Path $ModelDir "transformer")) -or
                (@(Get-ChildItem -Path $ModelDir -Filter *.safetensors -ErrorAction SilentlyContinue).Count -gt 0) -or
                (@(Get-ChildItem -Path $ModelDir -Filter *.gguf -ErrorAction SilentlyContinue).Count -gt 0)
if (-not $hasComponent) {
  throw "LTX-2.5 model components not found under '$ModelDir'."
}

New-Item -ItemType Directory -Force -Path $JobsRoot | Out-Null

# Ensure ffmpeg.exe is on PATH for MP4 muxing.
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  $ffCandidates = @(
    (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\ffmpeg.exe")
  ) + @(Get-ChildItem -Path (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\Gyan.FFmpeg*") -Recurse -Filter "ffmpeg.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
  $ffExe = $ffCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
  if ($ffExe) {
    $env:PATH = "$(Split-Path $ffExe);$env:PATH"
  } else {
    Write-Warning "ffmpeg.exe not found in PATH; MP4 H.264 output requires ffmpeg unless built into libavcodec."
  }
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
  "video",
  "--model", $ModelDir,
  "--served-model-name", $ModelName,
  "--root", $JobsRoot,
  "--ttl", "$Ttl"
)
$loraSearchRoots = @(
  (Join-Path (Split-Path $JobsRoot -Parent) "loras"),
  (Join-Path $ModelDir "loras"),
  (Join-Path (Split-Path $ModelDir -Parent) "loras")
) | Select-Object -Unique
$seenLoras = @{}
foreach ($loraRoot in $loraSearchRoots) {
  if (-not (Test-Path $loraRoot)) { continue }
  foreach ($loraFile in Get-ChildItem -Path $loraRoot -Recurse -Filter *.safetensors -ErrorAction SilentlyContinue) {
    $loraName = ($loraFile.BaseName -replace '[^A-Za-z0-9_.-]', '_')
    if ($seenLoras.ContainsKey($loraName)) { continue }
    $seenLoras[$loraName] = $true
    $gufoArgs += @("--lora", "`"${loraName}=$($loraFile.FullName)`"")
  }
}
if ($ExtraArgs -and $ExtraArgs.Count -gt 0) {
  $gufoArgs += $ExtraArgs
}

Write-Host "Starting LTX-2.5 INT8-ConvRot video server: $gufoExe $($gufoArgs -join ' ')"
$gufoProc = Start-Process -FilePath $gufoExe -ArgumentList $gufoArgs -NoNewWindow -PassThru

$webProc = $null
try {
  if (-not $NoWebUi) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
      throw "python not found in PATH; pass -NoWebUi or install Python 3."
    }
    $webuiScript = Join-Path $PSScriptRoot "video-webui.py"
    $webArgs = @(
      $webuiScript,
      "--host", $WebHost,
      "--port", "$Port",
      "--backend", "http://${BindHost}:${gufoPort}",
      "--model", $ModelName,
      "--save-dir", (Join-Path $JobsRoot "saved"),
      "--gufo-exe", $gufoExe,
      "--parent-pid", "$($gufoProc.Id)"
    )
    if ($VisionBackend) {
      $webArgs += @("--vision-backend", $VisionBackend)
    }
    if ($VisionModel) {
      $webArgs += @("--vision-model", $VisionModel)
    }
    if ($VlmModel) {
      $webArgs += @("--vlm-model", $VlmModel)
      if ($VlmMmproj) {
        $webArgs += @("--vlm-mmproj", $VlmMmproj)
      }
    }
    $webProc = Start-Process -FilePath $pythonCmd.Source -ArgumentList $webArgs -NoNewWindow -PassThru
    $webUrl = "http://127.0.0.1:${Port}/"
    Show-WebUiUrls -WebHost $WebHost -Port $Port -Label "Video WebUI (LTX-2.5)"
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
