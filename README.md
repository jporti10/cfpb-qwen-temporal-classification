# CFPB Qwen Temporal Classification

CS 7050 — Data Warehousing and Data Mining, Fall 2026  
Jose Portillo

This project compares TF-IDF logistic regression, prompted Qwen3-1.7B, and LoRA fine-tuning for classifying consumer complaint narratives by financial product. It uses chronological partitions to evaluate classification under temporal distribution shift and DuckDB for ETL and OLAP.

## Source files

| File | Purpose |
|---|---|
| `prepare.py`, `duplicates.py`, `integrity.py` | Data acquisition, cleaning, temporal splitting, and integrity checks |
| `olap.sql`, `run_olap.py` | DuckDB analytical queries and exports |
| `baseline.py`, `qwen.py`, `metrics.py`, `compare.py` | Training, inference, scoring, and comparison |
| `selftest.py` | Unit checks and synthetic CPU integration test |
| `analysis/` | Statistical analysis, dataset verification, and plotting |
| `requirements-*.txt`, `model_revision.txt` | Recorded dependencies and pinned Qwen model revision |

## Environment

The experiments used Python 3.11.5. Create an isolated environment and install the CPU dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python selftest.py --integration
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The requirements files document observed package versions. Install compatible builds for the target platform when reproducing the experiments.

## Data processing and CPU baseline

```bash
python -u prepare.py --download
python run_olap.py
python -u baseline.py
```

The input is the [CFPB complaint narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). The ETL processes the six two-month archives for 2025. Alternatively, download them manually into `data/raw/` and run `python -u prepare.py`.

The training period is January–June 2025, validation is July–August, and testing is September–December. The models receive only the complaint narrative as input.

## GPU experiments

Install a compatible CUDA-enabled PyTorch build and the GPU requirements. The recorded runs used an RTX 3090 with BF16 precision.

```bash
python -m pip install -r requirements-gpu.txt
REV=$(cat model_revision.txt)
python -u qwen.py eval --local --revision "$REV" --name prompted --batch-size 32
python -u qwen.py train --local --revision "$REV" --name lora_2k --train-n 2000 --batch-size 8 --grad-accum 2
python -u qwen.py eval --local --revision "$REV" --name lora_2k --adapter models/lora_2k/adapter --batch-size 32
python -u qwen.py train --local --revision "$REV" --name lora_10k --train-n 10000 --batch-size 8 --grad-accum 2
python -u qwen.py eval --local --revision "$REV" --name lora_10k --adapter models/lora_10k/adapter --batch-size 32
```

For NRP course execution, obtain the instructor-provided receipt helper and use the authorized NetID with `--netid` in place of `--local`. The local mode is intended for independent experiments.

## Held-out evaluation

Freeze model and hyperparameter choices before evaluating the test partition.

```bash
python -u qwen.py eval --local --revision "$REV" --name prompted --split test --batch-size 32
python -u qwen.py eval --local --revision "$REV" --name lora_2k --split test --adapter models/lora_2k/adapter --batch-size 32
python -u qwen.py eval --local --revision "$REV" --name lora_10k --split test --adapter models/lora_10k/adapter --batch-size 32
python -u baseline.py --final
python -u compare.py
python analysis/analyze.py . --out analysis_generated
```

The analysis calculates accuracy, macro-F1, per-class scores, monthly performance and paired statistics. Raw data, generated outputs, model weights, course receipts and the original archived evidence are kept outside version control. The optional scripts `analysis/verify_dataset.py`, `analysis/verify_results.py`, and `analysis/plot_report.py` require the separately retained archive under `published_results/`.
