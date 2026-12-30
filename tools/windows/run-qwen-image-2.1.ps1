# Serve Qwen-Image-2.1 (base 40-step checkpoint) on Windows together with the
# Image Studio WebUI for generation and editing.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-qwen-image-2.1.ps1
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-qwen-image-2.1.ps1 -NoWebUi
param(
  [string]$ModelLocation = "C:\AI\gufo-image-models",
  [string]$ModelName = "qwen-image-2.1",
  [string]$BindHost = "127.0.0.1",
  [string]$WebHost = "0.0.0.0",
  [int]$Port = 8080,
  [int]$BackendPort = 8081,
  [int]$MaxRequestBytes = 33554432,
  [string]$SeedVr2Dir = "",
  [string]$UpscaleCacheDir = "",
  [string]$DefaultUpscaler = "quality",
  [switch]$NoTeaCache,
  [Nullable[double]]$TeaCacheThreshold = $null,
  [switch]$NoWebUi,
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "run-qwen-image-turbo.ps1") `
  -ModelLocation $ModelLocation `
  -ModelName $ModelName `
  -BindHost $BindHost `
  -WebHost $WebHost `
  -Port $Port `
  -BackendPort $BackendPort `
  -MaxRequestBytes $MaxRequestBytes `
  -SeedVr2Dir $SeedVr2Dir `
  -UpscaleCacheDir $UpscaleCacheDir `
  -DefaultUpscaler $DefaultUpscaler `
  -NoTeaCache:$NoTeaCache `
  -TeaCacheThreshold $TeaCacheThreshold `
  -NoWebUi:$NoWebUi `
  -NoBrowser:$NoBrowser

