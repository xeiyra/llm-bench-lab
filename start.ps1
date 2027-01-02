# Start llm-bench-lab on Windows and open it in the browser. Stop it with Ctrl+C.
# start.ps1 --help shows the options (src/lbl/launch.py, shared with start.sh).
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    [Console]::Error.WriteLine('Not installed yet. Run install.ps1 first.')
    exit 1
}
& $python -m lbl.launch @args
exit $LASTEXITCODE
