# run_training.ps1 — Local GPU training runner for MELD emotion recognition
$ErrorActionPreference = "Stop"
$root = "c:\Users\sammy\Desktop\data projects\deepfake-detector\meld-emotion"
$venvPy = "$root\.venv\Scripts\python.exe"

Write-Host ""
Write-Host "MELD Emotion Recognition — Local Training Runner" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path $venvPy)) {
    Write-Host "[ERROR] venv not found. Install deps first!" -ForegroundColor Red
    exit 1
}

Write-Host "Checking GPU..." -ForegroundColor Yellow
& $venvPy -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"

Write-Host "Starting training..." -ForegroundColor Yellow
$log = "$root\outputs\training_log.txt"
& $venvPy "$root\scripts\train.py" 2>&1 | Tee-Object -FilePath $log -Append

Write-Host "Evaluating on test set..." -ForegroundColor Yellow
& $venvPy "$root\scripts\evaluate.py" 2>&1 | Tee-Object -FilePath $log -Append
Write-Host "Done! Check outputs/ for results." -ForegroundColor Green
