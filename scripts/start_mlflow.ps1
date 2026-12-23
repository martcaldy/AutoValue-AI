$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path `
    -Parent `
    $PSScriptRoot

Set-Location -LiteralPath $ProjectRoot

$Python = Join-Path `
    $ProjectRoot `
    "artifacts\venv-mlflow\Scripts\python.exe"

$Database = Join-Path `
    $ProjectRoot `
    "artifacts\mlflow\database\autovalue.db"

$Storage = Join-Path `
    $ProjectRoot `
    "artifacts\mlflow\storage"

$Port = 5055

if (-not (Test-Path -LiteralPath $Python)) {

    throw "MLflow Python environment was not found."
}

$ExistingProcess = Get-NetTCPConnection `
    -LocalPort $Port `
    -State Listen `
    -ErrorAction SilentlyContinue

if ($ExistingProcess) {

    throw "Port $Port is already in use."
}

New-Item `
    -ItemType Directory `
    -Path (Split-Path -Parent $Database) `
    -Force |
    Out-Null

New-Item `
    -ItemType Directory `
    -Path $Storage `
    -Force |
    Out-Null

$DatabasePath = $Database.Replace("\", "/")

$DatabaseURI = "sqlite:///$DatabasePath"

$StorageURI = (
    [System.Uri]::new($Storage)
).AbsoluteUri

$env:PYTHONUTF8 = "1"

$env:PYTHONIOENCODING = "utf-8"

$env:MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING = "false"

Write-Host ""

Write-Host "=========================================" `
    -ForegroundColor Cyan

Write-Host "AUTOVALUE AI - MLFLOW SERVER" `
    -ForegroundColor Cyan

Write-Host "=========================================" `
    -ForegroundColor Cyan

Write-Host ""

Write-Host "Tracking URI: http://127.0.0.1:$Port"

Write-Host "Database: $Database"

Write-Host "Storage: $Storage"

Write-Host ""

Write-Host "Press CTRL+C to stop the server." `
    -ForegroundColor Yellow

Write-Host ""

& $Python -X utf8 -m mlflow server `
    --host 127.0.0.1 `
    --port $Port `
    --backend-store-uri $DatabaseURI `
    --serve-artifacts `
    --artifacts-destination $StorageURI

if ($LASTEXITCODE -ne 0) {

    throw "MLflow server exited with code $LASTEXITCODE"
}