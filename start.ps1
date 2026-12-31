# Start llm-bench-lab on Windows and open it in the browser. Stop it with Ctrl+C.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Stop-Start([string]$Message) {
    [Console]::Error.WriteLine($Message)
    exit 1
}

$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { Stop-Start 'Not installed yet. Run install.ps1 first.' }
$where = & $python -I -c 'from lbl.config import load_config; c = load_config(); print(c.bind_host, c.bind_port)'
if ($LASTEXITCODE -ne 0) { Stop-Start 'config.toml cannot be read; see the message above.' }
$address, $port = $where -split ' '
$url = if ($address -eq '0.0.0.0') { "http://127.0.0.1:$port" } else { "http://${address}:$port" }

# 'app': this app answers there. 'none': nothing does. 'other': another program does.
$look = {
    param($url)
    try {
        $page = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5
        if ($page.Content -match 'llm-bench-lab') { 'app' } else { 'other' }
    } catch {
        if ($_.Exception.Response) { 'other' } else { 'none' }
    }
}

switch (& $look $url) {
    'app' { Write-Host "Already running: $url"; Start-Process $url; exit 0 }
    'other' { Stop-Start "Another program uses port $port. Set bind_port in config.toml to another number." }
}

# Open the page once the app answers. The job ends with this script.
$opener = Start-Job -ArgumentList $url, $look.ToString() -ScriptBlock {
    param($url, $look)
    $look = [scriptblock]::Create($look)
    while ((& $look $url) -ne 'app') { Start-Sleep -Seconds 1 }
    Start-Process $url
}
Write-Host "Starting. The page is $url (the first start takes a little longer). Stop with Ctrl+C."
try {
    & $python -m uvicorn lbl.main:app --host $address --port $port
    exit $LASTEXITCODE
} finally {
    Remove-Job -Job $opener -Force -ErrorAction SilentlyContinue
}
