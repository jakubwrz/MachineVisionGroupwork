param(
    [string]$Source = 'eval_apples/demo/orchard',
    [ValidateSet('orchard','patch')][string]$Mode = 'orchard',
    [string]$Device = '0',
    [string]$Output = 'predictions'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$bundled = Join-Path $env:USERPROFILE '.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path $venv) { $python = $venv }
elseif (Test-Path $bundled) { $python = $bundled }
else { $python = 'python' }
& $python -m apple_counter.predict $Source --mode $Mode --device $Device --out $Output
if ($LASTEXITCODE -ne 0) { throw 'Prediction failed. Check README environment instructions.' }
Write-Host "Done. Results: $(Join-Path $PSScriptRoot $Output)"
