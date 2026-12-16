# Opt-in, per-user Windows recovery for one existing V6 trial.
[CmdletBinding()]
param(
    [ValidateSet('Install', 'Status', 'Resume', 'Remove')]
    [string]$Action = 'Status',
    [string]$TrialDir = $env:NZ_PILOT_DIR
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $TrialDir) { $TrialDir = Join-Path $repo 'data\interim\trial-v6' }
if (-not [IO.Path]::IsPathRooted($TrialDir)) { throw "Specify an absolute trial path." }
$root = [IO.Path]::GetFullPath($TrialDir).TrimEnd('\')
$python = Join-Path $repo '.venv\Scripts\python.exe'
$worker = Join-Path $repo '.venv\Scripts\pythonw.exe'
$startup = [Environment]::GetFolderPath('Startup')
if (-not $startup) { throw 'No current-user Startup directory.' }
$link = Join-Path $startup 'NZ Electricity V6 trial.lnk'
$exists = Test-Path -LiteralPath $link
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
$prefix = '-m src.v6.watchdog --root "' + $root + '" --plan-sha256 '
if ($exists -and ($shortcut.TargetPath -ne $worker -or $shortcut.WorkingDirectory -ne $repo -or
        -not $shortcut.Arguments.StartsWith($prefix))) {
    throw 'A different shortcut or trial already uses this name. No changes made.'
}
if ($Action -eq 'Remove') {
    if ($exists) { Remove-Item -LiteralPath $link }
    Write-Output 'Login recovery removed. Use trial stop to pause a running worker.'
    return
}

function Invoke-Trial([string]$Verb) {
    Push-Location -LiteralPath $repo
    try {
        & $python -m src.v6.trial $Verb --root $root
        if ($LASTEXITCODE -ne 0) { throw "Trial $Verb failed." }
    } finally {
        Pop-Location
    }
}
$report = Invoke-Trial 'status' | Out-String | ConvertFrom-Json
if ($Action -eq 'Status') {
    Write-Output "Login shortcut installed: $exists"
    $report | ConvertTo-Json -Depth 8
    return
}
if ($report.phase -notin @('field','follow_up')) { throw 'Need an existing, unexpired V6 trial.' }
if (-not (Test-Path -LiteralPath $worker -PathType Leaf)) { throw 'Missing venv pythonw.exe.' }
$hash = (Get-FileHash -LiteralPath (Join-Path $root 'plan.json') -Algorithm SHA256).Hash.ToLowerInvariant()
$workerArgs = $prefix + $hash
if ($Action -eq 'Resume') {
    if (-not $exists -or $shortcut.Arguments -cne $workerArgs) { throw 'No matching installed plan.' }
    Invoke-Trial 'arm'
} else {
    if ($exists) { throw 'Already installed. Use Status, Resume or Remove.' }
    $shortcut.TargetPath = $worker
    $shortcut.Arguments = $workerArgs
    $shortcut.WorkingDirectory = $repo
    $shortcut.Description = 'Resume the local NZ electricity trial at login until its fixed end date.'
    $shortcut.Save()
    Write-Output "Installed for this user only: $link"
    if ($report.stop_requested) { Write-Output 'Trial still paused.'; return }
}
Start-Process -FilePath $worker -ArgumentList $workerArgs -WorkingDirectory $repo -WindowStyle Hidden
