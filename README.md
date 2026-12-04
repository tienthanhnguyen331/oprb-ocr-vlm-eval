# Evaluating Lightweight VLM and OCR Models on Occluded Document Images

This project benchmarks lightweight **OCR engines** and **Vision-Language Models (VLMs)** on the
**OPRB** (Occluded Pages Restoration Benchmark) test set: 9,000 pages, of which 6,000 have
occlusions on text regions and 3,000 on non-text regions. Every model uses its **pretrained
weights only**. Training or fine-tuning on OPRB is not allowed.

Metrics: **CER, WER, token Precision/Recall/F1, inference time per page** (plus parameter count and
peak GPU memory for the efficiency analysis).


## Project structure

```
├── Assignment.txt
├── configs/
│   ├── default.yaml          # data paths, eval options, text normalisation
│   └── models.yaml           # model zoo (>= 5 lightweight models)
├── data/                     # OPRB dataset goes here (not committed), see data/README.md
├── src/
│   ├── dataset.py            # OPRB loader + DocBank-style GT parser
│   ├── metrics.py            # CER / WER / P / R / F1 (+ micro / macro aggregation)
│   ├── evaluator.py          # timed, resumable inference -> predictions.jsonl
│   ├── utils.py
│   └── models/
│       ├── base.py           # BaseRecognizer interface, reading-order helper, prompt
│       ├── tesseract_ocr.py  easyocr_model.py  paddleocr_model.py  doctr_model.py   (OCR)
│       └── got_ocr2.py  florence2.py  hf_vlm.py (Qwen2/2.5-VL, SmolVLM, ...)       (VLM)
├── scripts/
│   ├── dataset_stats.py      # report section 2
│   ├── run_eval.py           # inference
│   ├── compute_metrics.py    # scoring (overall / per subset / per occlusion type)
│   ├── aggregate_results.py  # tables (csv/md/LaTeX) + figures
│   ├── qualitative.py        # best/worst examples with word diffs
│   └── run_all.sh | run_all.ps1
├── notebooks/quickstart.ipynb
├── report/main.tex, references.bib   # 4-page report template (5 required sections)
├── tests/test_metrics.py
└── outputs/                  # generated: predictions/ metrics/ results/ figures/ qualitative/ stats/
```

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
pip install paddlepaddle-gpu      # or: paddlepaddle (CPU). Only needed for PaddleOCR
```

* **Tesseract binary:** Windows: [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki), then set
  `tesseract_cmd` in `configs/models.yaml`. Ubuntu/Colab: `apt-get install -y tesseract-ocr`.
* Put the dataset in `data/OPRB/test/{text,nontext}/{img,gt}` (see [data/README.md](data/README.md)).
* Sanity check: `pytest -q`

## Models

| Key | Family | Model | ~Size |
|---|---|---|---|
| `tesseract` | OCR | Tesseract 5 (LSTM) | small |
| `easyocr` | OCR | EasyOCR (CRAFT + CRNN) | ~20M+ |
| `paddleocr` | OCR | PP-OCR (det + rec) | ~10M |
| `doctr` | OCR | docTR db_resnet50 + crnn_vgg16_bn | ~40M |
| `got-ocr2` | VLM (OCR-2.0) | stepfun-ai/GOT-OCR-2.0-hf | 580M |
| `florence2-base` | VLM | microsoft/Florence-2-base | 230M |
| `smolvlm-500m` | VLM | HuggingFaceTB/SmolVLM-500M-Instruct | 500M |
| `qwen2-vl-2b` | VLM | Qwen/Qwen2-VL-2B-Instruct | 2.2B |
| `qwen2.5-vl-3b` | VLM | Qwen/Qwen2.5-VL-3B-Instruct | 3.8B |

Sizes are approximate. The exact count is measured at runtime and saved in `meta.json`.
To add a model, subclass `BaseRecognizer`, register it in `src/models/__init__.py` and add it to `models.yaml`.

## Workflow

```bash
# 0. Dataset statistics (report section 2)
python scripts/dataset_stats.py

# 1. Smoke test: 10 pages per subset
python scripts/run_eval.py --model tesseract --limit 10

# 2. Full inference (resumable: rerun after a crash or timeout to continue)
python scripts/run_eval.py --model got-ocr2 --model qwen2.5-vl-3b

# 3. Scoring -> outputs/metrics/<model>/{per_sample.csv, summary.json}
python scripts/compute_metrics.py

# 4. Tables + figures -> outputs/results/, outputs/figures/
python scripts/aggregate_results.py

# 5. Qualitative examples -> outputs/qualitative/<model>/README.md
python scripts/qualitative.py --model qwen2.5-vl-3b --k 3
python scripts/qualitative.py --compare text/<id> nontext/<id>
```

Or run everything with `bash scripts/run_all.sh [LIMIT]` / `.\scripts\run_all.ps1 -Limit 50`.

> [!TIP]
> 9,000 pages times several VLMs takes a long time. Smaller runs use `--limit N` (a stratified,
> seeded sample of N pages per subset). If you do this, report the sample size in the report.

## Evaluation protocol

* **Reference text:** GT tokens joined by spaces in file order. DocBank placeholders (`##LTFigure##`, ...) are removed.
* **Normalisation** (both sides): NFKC, collapse whitespace. Lowercasing and punctuation removal can be enabled in `default.yaml`.
* **CER / WER:** Levenshtein distance divided by reference length. Corpus-level (micro) is the main score; page-average (macro) is also saved.
* **Precision / Recall / F1:** multiset (bag-of-words) token matching, so the score does **not** depend on reading order.
* **Inference time:** wall-clock time of `predict()` per page, after `warmup` pages, with CUDA synchronised. Image loading is excluded.
* **Occluded-token recall** (optional): computed when `annots/` files are present. Tokens in `gt` but not in `annots` count as occluded.
* Results are broken down **by subset** (text vs non-text occlusion) and **by occlusion type** if `occlusion_type_regex` is set.

> [!WARNING]
> DocBank pages are often two-column. Box-based OCR (EasyOCR, PaddleOCR) and some VLMs may read
> across columns, which raises CER/WER even when every word is recognised. Use F1 together with
> CER/WER when you compare models, and mention this in the report.

## Report mapping (`report/main.tex`, < 4 A4 pages)

| Section | Source |
|---|---|
| 2. Dataset Statistics | `outputs/stats/dataset_stats.md`, `tokens_per_page.png` |
| 4.1 Quantitative results | `outputs/results/results_overall.tex` |
| 4.2 Text vs non-text | `outputs/results/results_by_subset.tex`, `figures/cer_wer_by_subset.png` |
| 4.3 Robustness | `results_by_occlusion.csv`, per-sample CSVs |
| 4.4 Qualitative | `outputs/qualitative/*/README.md` |
| 4.5 Efficiency | `figures/accuracy_vs_time.png`, `meta.json` (params, GPU memory) |
