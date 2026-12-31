# Remove what installing and running llm-bench-lab put into this folder on
# Windows. Nothing outside this folder is ever deleted.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Stop-Uninstall([string]$Message) {
    [Console]::Error.WriteLine($Message)
    exit 1
}

function Read-Yes([string]$Question) { (Read-Host "$Question [y/N]") -match '^(y|yes)$' }

# Deletes one entry of this folder. A link is removed itself, never followed.
function Remove-Entry([string]$Name) {
    $item = Get-Item -LiteralPath (Join-Path $PSScriptRoot $Name) -Force -ErrorAction SilentlyContinue
    if (-not $item) { return }
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        Write-Host "$Name is a link: removing the link only."
        $item.Delete()
    } elseif ($item.PSIsContainer) {
        # rmdir removes links inside the folder without following them.
        cmd /c rmdir /s /q "$($item.FullName)"
        if (Test-Path -LiteralPath $item.FullName) { Stop-Uninstall "$Name could not be removed completely. Is a program still using it?" }
    } else {
        $item.Delete()
    }
}

if (-not ((Test-Path pyproject.toml) -and (Select-String -Path pyproject.toml -Pattern '^name = "llm-bench-lab"$' -Quiet))) {
    Stop-Uninstall 'This is not the llm-bench-lab folder. Nothing was removed.'
}

if (Test-Path data\app.pid) {
    $id = (Get-Content data\app.pid -TotalCount 1) -as [int]
    $running = if ($id) { Get-CimInstance Win32_Process -Filter "ProcessId = $id" }
    if ($running -and $running.CommandLine -match 'lbl\.main') {
        Stop-Uninstall "The app is still running (process $id). Stop it with Ctrl+C first."
    }
}

$results = 'data'
if ((Test-Path .venv\Scripts\python.exe) -and (Test-Path config.toml)) {
    $found = & .\.venv\Scripts\python.exe -I -c 'from lbl.config import load_config; print(load_config().data_dir)'
    if ($LASTEXITCODE -eq 0 -and $found) { $results = $found }
}

Write-Host "This removes the installed packages (.venv) and your settings (config.toml) from $PSScriptRoot."
if (-not (Read-Yes 'Remove them?')) { Write-Host 'Nothing was removed.'; exit 0 }

$deleteResults = $false
if (Test-Path data) {
    Write-Host 'The data folder holds your measurement results. Deleted results cannot be brought back.'
    $deleteResults = Read-Yes 'Also delete the results?'
}

Remove-Entry .venv
Remove-Entry config.toml
if ($deleteResults) { Remove-Entry data }

Write-Host 'Removed.'
if ($results -ne 'data') {
    Write-Host "Your results are in $results (data_dir in config.toml). That folder was not touched."
} elseif (Test-Path data) {
    Write-Host 'Your results are still in the data folder.'
}
Write-Host "To remove the app itself, delete the folder $PSScriptRoot."
