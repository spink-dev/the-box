# powershell -ExecutionPolicy Bypass -File .\run.ps1 <step> [options]
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Tools = Join-Path $PSScriptRoot 'tools'
$Tmp = Join-Path $PSScriptRoot 'cache\tmp'
New-Item -ItemType Directory -Force $Tools, $Tmp | Out-Null
$env:TEMP = $Tmp
$env:TMP = $Tmp
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python'
$env:KIT_UV = Join-Path $Tools 'uv.exe'
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Git is required: https://git-scm.com/download/win' }
if (-not (Test-Path $env:KIT_UV)) {
    $zip = Join-Path $Tmp 'uv.zip'
    Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip -UseBasicParsing
    Expand-Archive $zip $Tools -Force
}
& $env:KIT_UV run --no-project --python 3.12 (Join-Path $PSScriptRoot 'box.py') @args
exit $LASTEXITCODE
