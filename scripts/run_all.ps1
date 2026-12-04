# Full pipeline (Windows PowerShell). Usage: .\scripts\run_all.ps1 [-Limit 50]
# -Limit = images per subset for a quick run; omit for the full 9,000-image test set.
param([int]$Limit = 0)
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")

$Models = @("tesseract", "easyocr", "paddleocr", "doctr", "got-ocr2", "florence2-base", "smolvlm-500m", "qwen2.5-vl-3b")
$LimitArgs = @()
if ($Limit -gt 0) { $LimitArgs = @("--limit", $Limit) }

python scripts/dataset_stats.py
foreach ($m in $Models) {
    python scripts/run_eval.py --model $m @LimitArgs
    if ($LASTEXITCODE -ne 0) { Write-Warning "$m failed, continuing" }
}
python scripts/compute_metrics.py
python scripts/aggregate_results.py
foreach ($m in $Models) { python scripts/qualitative.py --model $m --k 2 }
