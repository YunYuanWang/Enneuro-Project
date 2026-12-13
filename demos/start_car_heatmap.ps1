<# Launch the Lake driving model and its live Grad-CAM in the Udacity simulator. #>
param(
    [ValidateSet('ResNet18', 'ResNet34', 'Paddle')][string]$Model = 'ResNet18',
    [string]$SimulatorDir = 'D:\Undergraduate\WZH\EnNeuro\simulator-windows-64',
    [ValidateSet('overlay', 'full')][string]$View = 'overlay',
    [ValidateSet('auto', 'left', 'right')][string]$Direction = 'auto',
    [ValidateScript({ [double]::IsFinite($_) -and $_ -gt 0 })][double]$Fps = 4,
    [ValidateSet('cuda', 'cpu')][string]$DriveDevice = 'cuda',
    [ValidateSet('cuda', 'cpu')][string]$HeatmapDevice = 'cpu'
)

$ErrorActionPreference = 'Stop'
$runs = @{
    ResNet18 = 'resnet18/run-20261208-131051-106505'
    ResNet34 = 'resnet34/run-20261208-114144-210711'
    Paddle = 'paddle-lake-track-run-20261207-232438-645672'
}
$repo = Split-Path -Parent $PSScriptRoot
$checkpoint = Join-Path $repo "artifacts/automl-car-scheduled/$($runs[$Model])/results/best_model.npz"
$exe = Join-Path $SimulatorDir 'Default Windows desktop 64-bit.exe'
foreach ($file in $checkpoint, $exe) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "找不到文件 $file" }
}

if ($DriveDevice -eq 'cuda' -or $HeatmapDevice -eq 'cuda') {
    $cuda126 = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
    if (Test-Path -LiteralPath $cuda126) {
        $env:CUDA_PATH = $cuda126
        $env:PATH = (Join-Path $cuda126 'bin') + ';' + $env:PATH
    }
    if (-not $env:CUPY_CACHE_DIR) { $env:CUPY_CACHE_DIR = Join-Path $env:TEMP 'eneuro-cupy-live-preview' }
}
$simulator = Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($exe)) -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -eq (Resolve-Path -LiteralPath $exe).Path }
if (-not $simulator) {
    Start-Process -FilePath $exe -WorkingDirectory $SimulatorDir -ArgumentList '-screen-fullscreen', '0' -WindowStyle Normal
}
Write-Host "请选择湖区赛道和 Autonomous Mode。将模拟器保持在前台，Ctrl+C 可停止驾驶服务。"
$rate = $Fps.ToString([Globalization.CultureInfo]::InvariantCulture)
python -X utf8 -u (Join-Path $PSScriptRoot 'drive_car_simulator.py') $checkpoint --device $DriveDevice --heatmap --heatmap-device $HeatmapDevice --heatmap-view $View --heatmap-direction $Direction --heatmap-fps $rate
exit $LASTEXITCODE
