<# Reproduce the Lake checkpoint analysis in the currently active Python environment. #>
param(
    [Parameter(Mandatory)][string]$DataDir,
    [ValidateSet('Lake', 'Curves', 'Centers', 'Cameras', 'Heatmaps', 'Translation', 'Native')]
    [string]$Study = 'Lake',
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda',
    [string]$ModelsDir = (Join-Path $PSScriptRoot '../artifacts/automl-car-scheduled'),
    [string]$Output = (Join-Path $PSScriptRoot '../artifacts/resnet_reference_diagnosis'),
    [string]$CaptureSegments,
    [string]$ReferenceDir
)

$ErrorActionPreference = 'Stop'
function Invoke-StudyPython([string]$Script, [string[]]$Options) {
    & python -X utf8 (Join-Path $PSScriptRoot $Script) @Options
    if ($LASTEXITCODE -ne 0) { throw "$Script failed with exit code $LASTEXITCODE" }
}

$modelArgs = @('--models-dir', $ModelsDir, '--data-dir', $DataDir)
if ($Study -eq 'Native') {
    if (-not $ReferenceDir) { throw 'Pass -ReferenceDir pointing to the car-behavioral-cloning-paddle checkout.' }
    $weightsDir = Join-Path $ReferenceDir 'pretrained_models'
    $options = @('--data-dir', $DataDir, '--reference-dir', $ReferenceDir,
                 '--split-report', (Join-Path $ModelsDir 'paddle-lake-track-run-20261207-232438-645672/results/report.json'),
                 '--output', (Join-Path $Output 'learning/native_paddle'), '--device', 'cpu')
    foreach ($file in 'model_paddle_test1.pdparams', 'model_paddle_test2.pdparams', 'model_keras.pdparams') {
        $options += @('--checkpoint', (Join-Path $weightsDir $file))
    }
    Invoke-StudyPython 'replay_paddle_reference.py' $options
    return
}
if ($Study -in 'Lake', 'Curves') {
    Invoke-StudyPython 'analyze_car_refit_curves.py' ($modelArgs + @('--output', (Join-Path $Output 'learning')))
}
if ($Study -in 'Lake', 'Centers') {
    Invoke-StudyPython 'diagnose_car_steering_errors.py' ($modelArgs + @('--device', $Device,
        '--batch-size', '16', '--output', (Join-Path $Output 'predictions')))
}
if ($Study -in 'Lake', 'Cameras') {
    if (-not $CaptureSegments) {
        $CaptureSegments = Join-Path (Split-Path (Resolve-Path $DataDir) -Parent) 'lake_track_8000_braking20_20261206/lake_track_8000_braking20_20261206/capture_segments.csv'
    }
    if (-not (Test-Path -LiteralPath $CaptureSegments -PathType Leaf)) { throw 'Pass -CaptureSegments pointing to the Lake capture_segments.csv.' }
    $cameraDir = Join-Path $Output 'cameras'
    Invoke-StudyPython 'diagnose_car_camera_recovery.py' ($modelArgs + @('--device', $Device,
        '--batch-rows', '6', '--output', $cameraDir))
    Invoke-StudyPython 'analyze_car_recovery_scenes.py' @('--views', (Join-Path $cameraDir 'views.csv'),
        '--capture-segments', $CaptureSegments, '--output', $cameraDir)
}
if ($Study -in 'Lake', 'Heatmaps') {
    Invoke-StudyPython 'diagnose_car_spatial_evidence.py' ($modelArgs + @('--device', 'cpu',
        '--output', (Join-Path $Output 'heatmaps')))
}
if ($Study -in 'Lake', 'Translation') {
    Invoke-StudyPython 'diagnose_car_translation.py' ($modelArgs + @('--device', $Device,
        '--stride', '10', '--output', (Join-Path $Output 'heatmaps/translation')))
}
