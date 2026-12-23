$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = '.\artifacts\venv-mlflow\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Missing venv-mlflow' }
$token = '.\artifacts\worker\token'
if (-not (Test-Path -LiteralPath $token)) {
    & $python -c "from pathlib import Path; import secrets; p=Path('artifacts/worker/token'); p.parent.mkdir(exist_ok=True,parents=True); p.open('x',encoding='ascii').write(secrets.token_hex(32))"
    if ($LASTEXITCODE -ne 0) {throw 'Cannot create worker credential'}
}
Get-Content -LiteralPath $token -Raw | docker compose -f compose.airflow.yaml exec -T airflow python -c "import os,re,sys,pathlib; os.umask(0o077); value=sys.stdin.read().strip(); assert re.fullmatch('[0-9a-f]{64}',value); p=pathlib.Path('/opt/airflow/.autovalue-token'); p.write_text(value); p.chmod(0o600)"
if ($LASTEXITCODE -ne 0) { throw 'Start AutoValue Airflow first' }
$env:POLARS_MAX_THREADS='3'
$env:OMP_NUM_THREADS='1'
& $python -X utf8 -u -m src.ml_worker
if ($LASTEXITCODE -ne 0) { throw 'Worker stopped unexpectedly' }
