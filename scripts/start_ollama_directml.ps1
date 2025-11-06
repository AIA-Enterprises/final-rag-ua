#requires -version 7.0
<#
.SYNOPSIS
    Launch Ollama on Windows with DirectML (AMD/NVIDIA/Intel) acceleration.

.DESCRIPTION
    Stops the dockerised Ollama service (if running) and starts the native
    Windows Ollama daemon bound to 0.0.0.0 so that the existing Open WebUI
    container can connect via http://host.docker.internal:11434.

    The script assumes the official Windows installer for Ollama has been
    executed (https://ollama.com/download/windows). GPU execution is requested
    via DirectML which supports Radeon 8060s-class adapters.

.EXAMPLE
    pwsh ./scripts/start_ollama_directml.ps1

    Starts the Ollama daemon with DirectML enabled, using the repository
    `data/ollama/models` directory for model storage.

.NOTES
    - Requires administrative rights the first time Ollama binds to 0.0.0.0.
    - Ensure Docker Desktop is running so Open WebUI can reach the host.
#>

param (
    [int]$Port = 11434,
    [string]$Host = "0.0.0.0",
    [string]$ModelsRelativePath = "data/ollama/models"
)

function Stop-DockerOllama {
    try {
        $composeCmd = Get-Command docker -ErrorAction Stop
    } catch {
        Write-Verbose "Docker CLI not available; skipping container shutdown."
        return
    }

    $composeArgs = @("compose", "ps", "--services", "--filter", "status=running")
    $services = (& $composeCmd @composeArgs 2>$null)
    if ($LASTEXITCODE -ne 0) {
        Write-Verbose "Unable to query docker compose status; skipping stop."
        return
    }

    if ($services -match "^ollama$") {
        Write-Host "Stopping dockerised Ollama service..." -ForegroundColor Yellow
        & $composeCmd compose stop ollama | Out-Null
    }
}

function Get-OllamaExecutable {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaCmd) {
        throw "Ollama CLI not found. Install the Windows build from https://ollama.com/download/windows"
    }
    return $ollamaCmd.Source
}

Write-Host "Preparing native Ollama (DirectML) service..." -ForegroundColor Cyan

$repoRoot = (Resolve-Path "$PSScriptRoot/..").Path
$modelsPath = Join-Path $repoRoot $ModelsRelativePath
if (-not (Test-Path $modelsPath)) {
    New-Item -ItemType Directory -Path $modelsPath -Force | Out-Null
}

Stop-DockerOllama
$ollamaExe = Get-OllamaExecutable

$env:OLLAMA_HOST = "$Host`:$Port"
$env:OLLAMA_MODELS = $modelsPath
$env:OLLAMA_ORIGINS = "*"
$env:OLLAMA_GPU_DRIVER = "directml"

Write-Host ("Host binding : {0}" -f $env:OLLAMA_HOST)
Write-Host ("Models dir  : {0}" -f $env:OLLAMA_MODELS)
Write-Host ("GPU driver  : {0}" -f $env:OLLAMA_GPU_DRIVER)
Write-Host ""
Write-Host "Launching Ollama... (Ctrl+C to stop)" -ForegroundColor Green

Start-Process -FilePath $ollamaExe -ArgumentList "serve" -Wait -NoNewWindow
