# BeeRemember

Real-time, on-device transcription of Indonesian interviews and focus group discussions (FGDs), built for university students doing thesis, research, or student press interviews.

## Repository layout

| Folder | What goes there |
|---|---|
| `docs/` | Concept summary, phase plan, decision log |
| `data/` | Rules for datasets and recordings. Audio and personal data are never committed |
| `model/` | Fine-tuning (`train/`) and ggml export and quantization (`export/`) |
| `eval/` | WER, CER, and latency scripts, result templates, and results tables |
| `notebooks/` | Colab notebooks for all phases, generated from the tested scripts |
| `tools/` | `build_notebooks.py`, which writes the notebooks from the scripts |
| `app/` | The Flutter app |
| `user-testing/` | Test protocol, questionnaire, anonymized results |
| `report/` | Technical report sections and AI declaration |
