# Fine-tuning (Phase 2)

## Runs

One row per run, filled from its `run_record.json`.

| Run | Date | Base model | Data | Key settings | Val WER | Checkpoint location |
|---|---|---|---|---|---|---|
| whisper-small-id-v1 | 2026-12-07 (ended 08:17 UTC) | openai/whisper-small | prepared v1: 15,232 clips, 25.38 h | `configs/whisper-small.json`: lr 1e-5, batch 16, warmup 500, 4000 steps (4001 ran), seed 42, Tesla T4 | 12.57% WER, 4.17% CER on all of valid (CV dev 12.33%, FLEURS validation 13.44%) | Drive `models/whisper-small-id-v1/` (best: `checkpoints/whisper-small-id-v1/checkpoint-4001`) |

Details and caveats: `docs/decisions.md`, "Phase 2 training run".

## Layout

| Path | What |
|---|---|
| `notebooks/01_setup.ipynb` | Downloads and dataset checks (Phase 1) |
| `notebooks/02a_prepare.ipynb` | Builds train/valid data on Drive (code from `prepare.py`) |
| `notebooks/02b_train.ipynb` | Fine-tunes whisper-small, resumable (code from `train.py`, `normalize.py`, config) |
| `scripts/prepare.py` | Data preparation |
| `scripts/train.py` | Fine-tuning, evaluation, run record |
| `scripts/build_notebooks.py` | Copies scripts and configs into the notebooks |
| `scripts/test_*.py` | Tests, run locally |
| `configs/whisper-small.json` | Training settings |
| `requirements.txt` | Pinned packages |

Notebook names start with their phase number (01 = Phase 1; 02a, 02b = Phase 2, run in that order).

Edit the `.py`, then rebuild the notebooks. Never edit a generated cell. A rebuild keeps the outputs of cells whose code did not change.

```
.venv/bin/python model/train/scripts/build_notebooks.py
BEE_TINY_MODEL=<whisper-tiny folder> .venv/bin/python -m pytest eval/scripts model/train/scripts -q
```

Without `BEE_TINY_MODEL` the tests that need a real Whisper model are skipped. With it, a smoke run trains whisper-tiny for 2 steps on this laptop, saves, and resumes (pipeline check only).

## Storage

- Git: code and configs only.
- Drive `MyDrive/BeeRemember/`: `datasets/` (incl. `prepared/`), `models/`, `checkpoints/`, `.env`.

## Run on Colab Pro from VS Code

1. Open the notebook, "Select Kernel" → Colab → new server.
2. Run the cells top to bottom. If Drive does not mount, run "Colab: Mount Google Drive to Server...".
