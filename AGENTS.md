# Agent instructions for BeeRemember

Read this file and `docs/phases.md` before doing anything. These rules apply to every task in this repository.

## Project in one paragraph

BeeRemember is a Flutter app for iPhone (iOS) that transcribes Indonesian interviews in real time, fully on the phone. The ASR engine is whisper.cpp running a Whisper model fine-tuned for Indonesian (whisper-small, with whisper-base as fallback). It is a university final project (COMP6822001, BINUS), so correctness, honesty, and traceable evidence matter more than features.

## Hard rules

1. **Local ASR only.** All speech recognition runs on the device (the phone), or, for training and evaluation, on our own copy of the model on a laptop or our own Colab runtime. Never call an external speech-to-text API or service (Google, Azure, AWS, OpenAI, AssemblyAI, or any other). Do not add a network dependency to the transcription path.
2. **Never invent numbers.** Do not write, estimate, or "fill in" WER, CER, latency, RTF, memory, battery, or user-testing results. Every number must come from a run that actually happened, with the command, config, and date recorded. If something was not run, write "not run" and say why.
3. **No fake users.** Never generate user responses, feedback, interview transcripts, or questionnaire answers. User-testing data comes only from real people.
4. **Verify before claiming.** Do not say something works until you ran it and saw it work. Show the command and the output. If you could not run it (no device, no GPU, missing file), say so plainly.
5. **Check current docs.** APIs and versions change. Before using a library, package, or tool (whisper.cpp, whisper_cpp_flutter_plus, Hugging Face transformers and datasets, Flutter), check its current documentation and pin the version you used.
6. **Small steps.** Do one task at a time, make it work, then stop. Do not run `git commit` (or push); leave changes uncommitted for the user to review and commit. Do not bundle unrelated changes.
7. **Protect personal data.** Never commit audio, raw recordings, real transcripts of interviews, names of participants, or consent forms. See `data/README.md`.

## Technology choices (decided)

- Model work: Python, Hugging Face `transformers` and `datasets`, base model `openai/whisper-small` (fallback `openai/whisper-base`).
- Training compute: Colab Pro, run from VS Code with the Google Colab extension, with checkpoints saved so runs can resume. All datasets, prepared data, checkpoints and run logs are stored on Google Drive `MyDrive/BeeRemember/`, never in git.
- On-device inference: whisper.cpp, model converted to ggml and quantized.
- App: Flutter, iPhone (iOS) first (no Android phone available; see `docs/decisions.md`, 2026-12-08), `whisper_cpp_flutter_plus` package (fallback: whisper.cpp through Dart FFI).
- Speaker labels: manual buttons. No automatic diarization.

Change any of these only after recording the reason in `docs/decisions.md`.

## Working method

- Know which phase you are in. Do not start work from a later phase until the current phase's exit criteria are met, unless the user says so.
- Keep scripts reproducible: fixed random seeds, configs in files, outputs written to `eval/results/` with the date.
- Keep the evaluation test set separate from training data. Never train on it.
- Use the same text normalization rules (`eval/normalization.md`) for every WER and CER number.
- When stuck or when a result looks wrong, say so and propose the next check instead of guessing.
- Write plain, short code and docs. Explain non-obvious code in a comment, because the student must be able to explain it.

## Where things go

- Decisions and their reasons: `docs/decisions.md`
- Phase plan and exit criteria: `docs/phases.md`
- Colab notebooks, all phases: `notebooks/`, named by phase (`01_setup`, `02a_prepare`, `02b_train`, `03_export`, ...). Scripts never go there; notebooks never go next to scripts
- Training code and configs: `model/train/` (Python scripts in `model/train/scripts/`, configs in `model/train/configs/`)
- Export and quantization: `model/export/` (scripts in `model/export/scripts/`)
- Evaluation scripts: `eval/scripts/`; results: `eval/results/`
- Flutter app: `app/`
- Report drafts: `report/`
