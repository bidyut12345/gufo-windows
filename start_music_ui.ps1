param(
    [string]$ModelDir = "C:\AI\gufo-acemusic-v1-Models",
    [int]$Port = 8080,
    [switch]$NoBrowser
)

$binDir = Join-Path $PSScriptRoot "build\windows-release"
if (Test-Path "C:\TheRock\build\bin") {
    $env:PATH = "$binDir;C:\TheRock\build\bin;$env:PATH"
} else {
    $env:PATH = "$binDir;$env:PATH"
}

$uiUrl = "http://127.0.0.1:$Port/"
Write-Host "Starting Gufo Music Server and Web UI at $uiUrl"
if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($url)
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 300
            try {
                $r = Invoke-WebRequest -UseBasicParsing -Uri "${url}health" -TimeoutSec 1
                if ($r.StatusCode -eq 200) {
                    Start-Process $url
                    break
                }
            } catch {}
        }
    } -ArgumentList $uiUrl | Out-Null
}
& "$binDir\gufo.exe" serve tts --model "$ModelDir" --port $Port
