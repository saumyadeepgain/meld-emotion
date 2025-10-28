# setup.ps1 — One-command environment setup for MELD Emotion Recognition
# Run from the meld-emotion/ directory:
#   powershell -ExecutionPolicy Bypass -File setup.ps1

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  MELD Multimodal Emotion Recognition — Environment Setup"   -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ─── Step 1: Create virtual environment ────────────────────────────────────
if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/4] Virtual environment already exists." -ForegroundColor Green
}

# ─── Step 2: Activate venv ─────────────────────────────────────────────────
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
.\.venv\Scripts\Activate.ps1

# ─── Step 3: Install PyTorch with CUDA 12.1 ────────────────────────────────
Write-Host "[3/4] Installing PyTorch (CUDA 12.1)..." -ForegroundColor Yellow
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 `
    --index-url https://download.pytorch.org/whl/cu121 --quiet

# ─── Step 4: Install remaining requirements ─────────────────────────────────
Write-Host "[4/4] Installing remaining dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt --quiet

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  Setup complete! Next steps:"                                -ForegroundColor Green
Write-Host ""
Write-Host "  1. Download dataset:"                                       -ForegroundColor White
Write-Host "     python scripts/download_data.py"                        -ForegroundColor Cyan
Write-Host ""
Write-Host "  2. Extract features (takes ~1-2 hours):"                   -ForegroundColor White
Write-Host "     python scripts/extract_features.py"                     -ForegroundColor Cyan
Write-Host ""
Write-Host "  3. Train the model:"                                        -ForegroundColor White
Write-Host "     python scripts/train.py"                                 -ForegroundColor Cyan
Write-Host ""
Write-Host "  4. Evaluate on test set:"                                   -ForegroundColor White
Write-Host "     python scripts/evaluate.py"                              -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Green
