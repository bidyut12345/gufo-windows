# Serve DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) on Windows with streamed experts,
# DSpark speculative decoding, and vision (mmproj).
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-deepseek.ps1
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-deepseek.ps1 -Install
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-deepseek.ps1 -Think off
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-deepseek.ps1 -HostAddr 0.0.0.0
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-deepseek.ps1 -DryRun
param(
  [string]$StoreDir = "I:\gufo-deepseek-v41",
  [string]$Model = "",
  [string]$DsparkModel = "",
  [string]$Mmproj = "",
  [int]$Context = 32768,
  [int]$Sessions = 1,
  [ValidateSet("on", "off", "auto")]
  [string]$Think = "on",
  [string]$ReasoningEffort = "",
  [string]$HostAddr = "127.0.0.1",
  [int]$Port = 8080,
  [string]$ServedName = "deepseek-v4.1-flash",
  [int64]$ExpertCacheBytes = 0,
  [string]$CacheDisk = "",
  [string]$LogLevel = "info",
  [switch]$Dspark,
  [switch]$NoVision,
  [switch]$NoLogProgress,
  [switch]$Install,
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$gufoExe = @(
  (Join-Path $repoRoot "build\windows-release\gufo.exe"),
  (Join-Path $repoRoot "build\release\gufo.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $gufoExe) {
  $cmd = Get-Command gufo.exe -ErrorAction SilentlyContinue
  if ($cmd) { $gufoExe = $cmd.Source }
}
if (-not $gufoExe) {
  throw "gufo.exe not found in build\windows-release, build\release, or PATH."
}

$env:GUFO_MODELS_DIR = $StoreDir

if ($Install -and -not $DryRun) {
  & $gufoExe model install deepseek41 --connections 16
  if ($LASTEXITCODE -ne 0) {
    throw "gufo model install deepseek41 failed with exit code $LASTEXITCODE."
  }
}

$modelDir = Join-Path $StoreDir "deepseek41"

if (-not $Model) {
  $Model = Join-Path $modelDir "UD-IQ2_XXS\DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
}
if (-not (Test-Path $Model)) {
  throw "Target GGUF model not found: '$Model'. Finish installing with 'run-deepseek.cmd -Install' (or 'gufo model install deepseek41' with GUFO_MODELS_DIR='$StoreDir')."
}

if ($Dspark -and -not $DsparkModel) {
  $DsparkModel = Join-Path $modelDir "DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf"
}
if ($Dspark -and (-not $DsparkModel -or -not (Test-Path $DsparkModel))) {
  throw "DSpark draft GGUF not found: '$DsparkModel'."
}

if (-not $NoVision -and -not $Mmproj) {
  $Mmproj = Join-Path $modelDir "mmproj-BF16.gguf"
}
if (-not $NoVision -and (-not $Mmproj -or -not (Test-Path $Mmproj))) {
  throw "Vision mmproj GGUF not found: '$Mmproj' (pass -NoVision to run without it)."
}

if ($CacheDisk -and -not $DryRun) {
  New-Item -ItemType Directory -Force -Path $CacheDisk | Out-Null
}

$gufoArgs = @(
  "serve",
  "--host", $HostAddr,
  "--port", "$Port",
  "--sessions", "$Sessions",
  "--max-request-bytes", "33554432",
  "llm",
  "--model", $Model,
  "--served-model-name", $ServedName,
  "--context", "$Context",
  "--max-output-bytes", "8388608",
  "--think", $Think,
  "--stream-experts"
)

if ($ReasoningEffort) {
  $gufoArgs += @("--reasoning-effort", $ReasoningEffort)
}
if ($ExpertCacheBytes -gt 0) {
  $gufoArgs += @("--expert-cache-bytes", "$ExpertCacheBytes")
}
if ($Dspark) {
  $gufoArgs += @("--speculative", "dspark", "--dspark-model", $DsparkModel)
}
if (-not $NoVision) {
  $gufoArgs += @("--mmproj", $Mmproj)
}
if ($CacheDisk) {
  $gufoArgs += @("--cache-disk", $CacheDisk)
}
if (-not $NoLogProgress) {
  $gufoArgs += "--log-progress"
}
if ($LogLevel) {
  $gufoArgs += @("--log-level", $LogLevel)
}

$shown = ($gufoArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " "
Write-Host "Starting DeepSeek V4.1 Flash server ($Context context, $Sessions session):" -ForegroundColor Cyan
Write-Host "`"$gufoExe`" $shown" -ForegroundColor DarkGray
if ($DryRun) { return }

Write-Host "Web Chat:   http://${HostAddr}:${Port}/" -ForegroundColor Cyan
Write-Host "OpenAI API: http://${HostAddr}:${Port}/v1  model `"$ServedName`"" -ForegroundColor Green
& $gufoExe @gufoArgs
