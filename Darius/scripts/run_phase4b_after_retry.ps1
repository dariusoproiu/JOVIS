param(
    [Parameter(Mandatory = $true)]
    [string]$Project,

    [Parameter(Mandatory = $true)]
    [int]$RetryProcessId
)

$ErrorActionPreference = 'Continue'
$phase4 = Join-Path $Project 'data\phase4'
$statePath = Join-Path $Project 'phase4b_overnight_state.json'
$watcherLog = Join-Path $phase4 'phase4b_overnight_watcher.log'

function Write-State {
    param(
        [string]$Stage,
        [hashtable]$Details = @{}
    )
    $state = [ordered]@{
        schema = 'jovis-phase4b-overnight/1'
        updated_at = (Get-Date).ToString('o')
        stage = $Stage
        retry_process_id = $RetryProcessId
        details = $Details
    }
    $state | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statePath -Encoding UTF8
    "$(Get-Date -Format o) stage=$Stage details=$($Details | ConvertTo-Json -Compress)" |
        Add-Content -LiteralPath $watcherLog -Encoding UTF8
}

function Run-WslStage {
    param(
        [string]$Name,
        [string[]]$Arguments
    )
    $stdout = Join-Path $phase4 "phase4b_${Name}_stdout.log"
    $stderr = Join-Path $phase4 "phase4b_${Name}_stderr.log"
    $process = Start-Process `
        -FilePath 'wsl.exe' `
        -ArgumentList $Arguments `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -Wait `
        -PassThru
    return [ordered]@{
        exit_code = $process.ExitCode
        stdout = $stdout
        stderr = $stderr
    }
}

Write-State -Stage 'waiting_for_retry'
try {
    Wait-Process -Id $RetryProcessId -ErrorAction Stop
}
catch {
    # A missing PID means it already exited between launcher and watcher start.
    if (Get-Process -Id $RetryProcessId -ErrorAction SilentlyContinue) {
        Write-State -Stage 'watcher_error' -Details @{ error = $_.Exception.Message }
        exit 1
    }
}

Write-State -Stage 'recovering_missing_products'
$recoveryArguments = @(
    '-d', 'JOVIS-Ubuntu', '-u', 'jovis', '--',
    '/opt/miniforge3/envs/jovis/bin/python',
    '/mnt/d/Work/Development/ROSPIN/JOVIS/scripts/run_phase4b_missing_products.py',
    '--project', '/mnt/d/Work/Development/ROSPIN/JOVIS',
    '--workers', '4', '--execute'
)
$recovery = Run-WslStage -Name 'recovery' -Arguments $recoveryArguments
Write-State -Stage 'running_registration_audit' -Details @{ recovery = $recovery }

$auditArguments = @(
    '-d', 'JOVIS-Ubuntu', '-u', 'jovis', '--',
    '/opt/miniforge3/envs/jovis/bin/python',
    '/mnt/d/Work/Development/ROSPIN/JOVIS/scripts/audit_phase4b_registration.py',
    '--project', '/mnt/d/Work/Development/ROSPIN/JOVIS',
    '--maximum-samples', '50000',
    '--inspection-per-class', '12'
)
$audit = Run-WslStage -Name 'audit' -Arguments $auditArguments

$finalStage = if ($recovery.exit_code -eq 0 -and $audit.exit_code -eq 0) {
    'automatic_stages_complete'
}
else {
    'automatic_stages_complete_with_errors'
}
Write-State -Stage $finalStage -Details @{
    recovery = $recovery
    audit = $audit
}
exit ([int]($recovery.exit_code -ne 0 -or $audit.exit_code -ne 0))
