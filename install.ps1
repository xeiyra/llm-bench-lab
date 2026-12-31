# Set up llm-bench-lab in this folder on Windows: get the Python packages, ask
# where llama.cpp and the models are, and write config.toml.
param(
    [string]$Llama = $env:LBL_ENGINES_DIR,
    [string]$Models = $env:LBL_MODEL_ROOTS,
    [string]$LlamaSwap = $env:LBL_LLAMASWAP_CONFIG
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Stop-Install([string]$Message) {
    [Console]::Error.WriteLine($Message)
    exit 1
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Stop-Install "uv is not installed. It gets Python and the packages this app needs.
Install it with:  winget install astral-sh.uv
then open a new terminal and run install.ps1 again."
}

Write-Host 'Getting the Python packages...'
uv sync --no-dev --frozen
if ($LASTEXITCODE -ne 0) { Stop-Install 'uv could not install the packages; see its messages above.' }

# Keep settings that are already there unless the person says otherwise.
if ((Test-Path -LiteralPath 'config.toml') -and -not ($Llama -and $Models)) {
    if ((Read-Host 'config.toml already exists. Replace it? [y/N]') -notmatch '^(y|yes)$') {
        Write-Host 'Kept your config.toml; nothing in it was changed. Edit it to change settings.'
        exit 0
    }
} elseif (Test-Path -LiteralPath 'config.toml') {
    Write-Host 'Kept your config.toml; nothing in it was changed. Edit it to change settings.'
    exit 0
}

# Windows PowerShell drops empty arguments, and a closing \ would eat the quote.
$given = @()
if ($Llama) { $given += '--llama', $Llama.TrimEnd('\') }
if ($Models) { $given += '--models', $Models.TrimEnd('\') }
if ($LlamaSwap) { $given += '--swap', $LlamaSwap }
& .\.venv\Scripts\python.exe -I -m lbl.install_checks ask @given
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host 'Done. Start the app with start.ps1 (see README.md).'
