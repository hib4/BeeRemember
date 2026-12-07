# Model

- `train/`: data preparation and fine-tuning of `openai/whisper-small` (fallback `openai/whisper-base`). Phase 2.
- `export/`: conversion of the fine-tuned checkpoint to ggml and quantization for whisper.cpp. Phase 3.

Model weights and checkpoints are gitignored. Store them on Google Drive (`MyDrive/BeeRemember/models/` and `checkpoints/`), and write where they are in `docs/decisions.md`.
