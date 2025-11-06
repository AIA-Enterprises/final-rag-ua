param(
    [int]$Epochs = 300,
    [string]$LogPath = 'logs\dml_gpu_usage_typeperf.csv',
    [string]$StdoutPath = 'logs\dml_training_stdout.log',
    [string]$StderrPath = 'logs\dml_training_stderr.log'
)

$ErrorActionPreference = 'Stop'

$cwd = (Resolve-Path '.').Path
$logFullPath = Join-Path $cwd $LogPath
$logDir = Split-Path $logFullPath

if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}
if (Test-Path $logFullPath) { Remove-Item $logFullPath }

$stdoutFullPath = Join-Path $cwd $StdoutPath
$stderrFullPath = Join-Path $cwd $StderrPath

if (Test-Path $stdoutFullPath) { Remove-Item $stdoutFullPath }
if (Test-Path $stderrFullPath) { Remove-Item $stderrFullPath }

$env:PYSUICIDE_TRAINING__DEVICE = 'dml'
$env:PYSUICIDE_TRAINING__EPOCHS = $Epochs.ToString()

$pythonPath = Join-Path $cwd '.venv-win\Scripts\python.exe'

$trainProc = Start-Process -FilePath $pythonPath -ArgumentList '-m','models.pytorch_suicide.cli','train' -WorkingDirectory $cwd -PassThru -NoNewWindow -RedirectStandardOutput $stdoutFullPath -RedirectStandardError $stderrFullPath

$pidFile = Join-Path $cwd 'logs\dml_training_pid.txt'
Set-Content -Path $pidFile -Value $trainProc.Id
Start-Sleep -Seconds 3

$typeperfStdout = Join-Path $cwd 'logs\dml_typeperf_stdout.log'
$typeperfStderr = Join-Path $cwd 'logs\dml_typeperf_stderr.log'
if (Test-Path $typeperfStdout) { Remove-Item $typeperfStdout }
if (Test-Path $typeperfStderr) { Remove-Item $typeperfStderr }

$typeperfArgs = @(
    "\GPU Engine(*)\Utilization Percentage",
    "\GPU Adapter Memory(*)\Dedicated Usage",
    '-si','1',
    '-f','CSV',
    '-o',$logFullPath,
    '-y'
)
$typePerfProc = Start-Process -FilePath 'typeperf.exe' -ArgumentList $typeperfArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput $typeperfStdout -RedirectStandardError $typeperfStderr

try {
    Wait-Process -Id $trainProc.Id
} finally {
    if ($typePerfProc -and -not $typePerfProc.HasExited) {
        Stop-Process -Id $typePerfProc.Id -ErrorAction SilentlyContinue
        try { Wait-Process -Id $typePerfProc.Id -Timeout 5 } catch {}
        if (-not $typePerfProc.HasExited) {
            Stop-Process -Id $typePerfProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

exit $trainProc.ExitCode
