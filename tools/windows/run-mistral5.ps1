# Serve Mistral 5 / Unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL on Windows with MTP and vision.
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1 -Think off
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1 -NoMtp
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1 -NoVision
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1 -Lora path\to\adapter.gguf[:scale]
#   powershell -ExecutionPolicy Bypass -File tools\windows\run-mistral5.ps1 -HostAddr 0.0.0.0
param(
  [string]$ModelDir = "C:\AI\gufo-model-nemochok-95b-unsloth",
  [string]$Model = "",
  [string]$MtpModel = "",
  [string]$Mmproj = "",
  [string]$Lora = "",
  [int]$Context = 262144,
  [int]$Sessions = 1,
  [ValidateSet("on", "off")]
  [string]$Think = "on",
  [string]$HostAddr = "127.0.0.1",
  [int]$Port = 8080,
  [string]$ServedName = "GUFO-MODEL",
  [double]$Temperature = 1.0,
  [double]$TopP = 1.0,
  [int]$TopK = 0,
  [double]$MinP = 0.005,
  [double]$RepeatPenalty = 1.0,
  [int]$RepeatLastN = 64,
  [double]$FrequencyPenalty = 0.0,
  [double]$PresencePenalty = 0.0,
  [switch]$NoMtp,
  [switch]$NoVision,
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

if (-not (Test-Path $ModelDir)) {
  throw "Model directory not found: $ModelDir"
}

if (-not $Model) {
  $preferred = Join-Path $ModelDir "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
  if (Test-Path $preferred) {
    $Model = $preferred
  } else {
    $found = Get-ChildItem -LiteralPath $ModelDir -Filter "*.gguf" -File |
      Where-Object { $_.Name -notmatch "(?i)(^mmproj-|^mtp-|-mtp-|0000[2-9]-of-|openuncensored|lora)" } |
      Select-Object -First 1
    if ($found) { $Model = $found.FullName }
  }
}
if (-not $Model -or -not (Test-Path $Model)) {
  throw "Target GGUF model not found in '$ModelDir'."
}

if (-not $NoMtp -and -not $MtpModel) {
  $preferredMtp = Join-Path $ModelDir "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
  if (Test-Path $preferredMtp) {
    $MtpModel = $preferredMtp
  } else {
    $foundMtp = Get-ChildItem -LiteralPath $ModelDir -Filter "*.gguf" -File |
      Where-Object { $_.Name -match "(?i)(^mtp-|-mtp-)" } |
      Select-Object -First 1
    if ($foundMtp) { $MtpModel = $foundMtp.FullName }
  }
}
if (-not $NoMtp -and (-not $MtpModel -or -not (Test-Path $MtpModel))) {
  throw "MTP draft GGUF not found in '$ModelDir' (pass -NoMtp to run without it)."
}

if (-not $NoVision -and -not $Mmproj) {
  $preferredMmproj = Join-Path $ModelDir "mmproj-BF16.gguf"
  if (Test-Path $preferredMmproj) {
    $Mmproj = $preferredMmproj
  } else {
    $foundMmproj = Get-ChildItem -LiteralPath $ModelDir -Filter "*.gguf" -File |
      Where-Object { $_.Name -match "(?i)mmproj" } |
      Select-Object -First 1
    if ($foundMmproj) { $Mmproj = $foundMmproj.FullName }
  }
}
if (-not $NoVision -and (-not $Mmproj -or -not (Test-Path $Mmproj))) {
  throw "Vision mmproj GGUF not found in '$ModelDir' (pass -NoVision to run without it)."
}

$invariant = [System.Globalization.CultureInfo]::InvariantCulture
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
  "--temperature", $Temperature.ToString($invariant),
  "--top-p", $TopP.ToString($invariant),
  "--top-k", "$TopK",
  "--min-p", $MinP.ToString($invariant),
  "--repeat-penalty", $RepeatPenalty.ToString($invariant),
  "--repeat-last-n", "$RepeatLastN",
  "--frequency-penalty", $FrequencyPenalty.ToString($invariant),
  "--presence-penalty", $PresencePenalty.ToString($invariant)
)
if (-not $NoVision) {
  $gufoArgs += @("--mmproj", $Mmproj)
}
if (-not $NoMtp) {
  $gufoArgs += @("--speculative", "mtp", "--mtp-model", $MtpModel)
}
if ($Lora) {
  $loraPath = $Lora
  $lastSlash = [Math]::Max($Lora.LastIndexOf('\'), $Lora.LastIndexOf('/'))
  $searchStart = [Math]::Max(2, $lastSlash + 1)
  if ($searchStart -lt $Lora.Length) {
    $colon = $Lora.IndexOf(':', $searchStart)
    if ($colon -ge $searchStart) {
      $loraPath = $Lora.Substring(0, $colon)
    }
  }
  if (-not (Test-Path $loraPath)) {
    throw "LoRA adapter GGUF not found: $loraPath"
  }
  $gufoArgs += @("--lora", $Lora)
}

$mtpDesc = if ($NoMtp) { "MTP off" } else { "MTP on" }
$visDesc = if ($NoVision) { "Vision off" } else { "Vision on" }
$loraDesc = if ($Lora) { ", LoRA on" } else { "" }
$shown = ($gufoArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " "
Write-Host "Starting Mistral 5 / Unsloth NemoChonk-Nano server ($Context context, $Sessions session, $mtpDesc, $visDesc$loraDesc):" -ForegroundColor Cyan
Write-Host "`"$gufoExe`" $shown" -ForegroundColor DarkGray
if ($DryRun) { return }

Write-Host "Web Chat:   http://${HostAddr}:${Port}/" -ForegroundColor Cyan
Write-Host "OpenAI API: http://${HostAddr}:${Port}/v1  model `"$ServedName`"" -ForegroundColor Green
& $gufoExe @gufoArgs
