param(
    [ValidateSet('all', 'nonfinite', 'checkpoint', 'search', 'pruner')][string]$Demo = 'all',
    [ValidateSet('car', 'donkeycar')][string]$VehicleDataset = 'car',
    [string]$VehicleData,
    [string]$OutputRoot,
    [string]$CarData,
    [ValidateSet('cpu', 'cuda')][string]$Device = 'cuda',
    [ValidateRange(0, 2147483647)][int]$DeviceId = 0
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$defaultCarData = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$defaultDonkeyData = 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
if (!$VehicleData) {
    $VehicleData = if ($VehicleDataset -eq 'car') { $defaultCarData } else { $defaultDonkeyData }
}
if (!$CarData) {
    $CarData = if ($VehicleDataset -eq 'car') { $VehicleData } else { $defaultCarData }
}
$vehiclePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VehicleData)
$deviceArgs = @('--device', $Device, '--device-id', $DeviceId)
if (!$OutputRoot) {
    $OutputRoot = Join-Path $repo 'artifacts/agent_midterm'
}
$outputRootPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
$runName = "run-$(Get-Date -Format 'yyyyMMdd-HHmmss')-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
$run = Join-Path $outputRootPath $runName
Write-Host "Demo output $run"

if ($Demo -in 'all', 'nonfinite', 'checkpoint') {
    $trainingDemo = Join-Path $repo 'demos/demo_agent_critic_recovery.py'
    python -X utf8 -B -u $trainingDemo --scenario $Demo --dataset $VehicleDataset --data-dir $vehiclePath --max-samples 48 --output (Join-Path $run 'critic') @deviceArgs
    if ($LASTEXITCODE -ne 0) { throw "Critic demo failed (exit $LASTEXITCODE). Output $run" }
}

if ($Demo -in 'all', 'search') {
    $searchDemo = Join-Path $repo 'demos/demo_agent_car_expert_search.py'
    python -X utf8 -B -u $searchDemo --dataset $VehicleDataset --data-dir $vehiclePath --plot --output (Join-Path $run 'search') @deviceArgs
    if ($LASTEXITCODE -ne 0) { throw "Expert search demo failed (exit $LASTEXITCODE). Output $run" }
}

if ($Demo -in 'all', 'pruner') {
    $prunerDemo = Join-Path $repo 'demos/demo_agent_car_pruner.py'
    $carPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CarData)
    python -X utf8 -B -u $prunerDemo --data-dir $carPath --output (Join-Path $run 'pruner') @deviceArgs
    if ($LASTEXITCODE -ne 0) { throw "Car pruning demo failed (exit $LASTEXITCODE). Output $run" }
}

Write-Host "Demo verification passed. Output $run"
