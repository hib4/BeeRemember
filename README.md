# BeeRemember

Real-time, on-device transcription of Indonesian interviews and focus group discussions (FGDs), built for university students doing thesis, research, or student press interviews.

Final project for COMP6822001 Speech Recognition (BINUS, odd term 2026/2027).

## Goal

- An iPhone app (Flutter; Android was the plan until 2026-12-08, see `docs/decisions.md`) that shows partial and final transcripts **while people are speaking**.
- Speech recognition runs **locally on the phone** with whisper.cpp. No external speech-to-text API, ever.
- A Whisper model fine-tuned for Indonesian, compared against a baseline with WER, CER, and latency.
- User testing with at least 5 real target users.
- A technical report (8 sections) and an AI declaration.

## Scope

In scope: Indonesian ASR model fine-tuning and evaluation, ggml export and quantization, Flutter app with live transcript, manual speaker buttons, timestamps, review and export, user testing, report.

Out of scope: automatic speaker diarization, cloud processing, iOS (unless time allows), the optional local LLM summary (only after everything else is done).

## Repository layout

| Folder | What goes there |
|---|---|
| `docs/` | Concept summary, phase plan, decision log |
| `data/` | Rules for datasets and recordings. Audio and personal data are never committed |
| `model/` | Fine-tuning (`train/`) and ggml export and quantization (`export/`) |
| `eval/` | WER, CER, and latency scripts, and results tables |
| `app/` | The Flutter app (created in Phase 6) |
| `user-testing/` | Test protocol, questionnaire, anonymized results |
| `report/` | Technical report sections and AI declaration |

## How to use this repo with an AI agent

1. Open the repo in your agent (Claude Code, Codex, Cursor, or similar). It reads `AGENTS.md` (Claude Code reads `CLAUDE.md`, which imports it).
2. Work **one phase at a time** from `docs/phases.md`. Start a prompt with: "We are in Phase N. Read AGENTS.md and docs/phases.md, then do task X."
3. Ask the agent to stop at each phase's exit criteria and show you the evidence (output, logs, files).
4. After every working step: run it yourself and commit.
5. Record decisions in `docs/decisions.md` so a new agent session can pick up where the last one stopped.

## Status

Phase: 6 in progress (Flutter app on iPhone; its first step does the Phase 5 checks, Phase 5 skipped 2026-12-08). Step 1 (engine check app in `app/`) ran on the iPhone 17 on 2026-12-09, see `eval/results/2026-12-09_iphone_engine.md` (q5_0 clip RTF 0.025–0.026 warm; live stream of a saved reading: first text 2.3 s, 23.3% WER, the same as one pass over the recording); go/no-go waits for Hiba. Phase 4 done 2026-12-08: all 18 runs, the CPU check and the error patterns, see `eval/results/2026-12-08_indocsc_v1.md` (fine-tuned q5_0: 40.0% WER clean, 46.6% at 10 dB, 66.6% at 0 dB; words never seen in training are the largest error pattern). Phase 3 done 2026-12-07 (ggml f16, q8_0 and q5_0 load in whisper.cpp v1.9.6; q5_0 is 167 MiB). Phase 2 done 2026-12-07 (whisper-small-id-v1, 12.57% WER on validation). Phase 1 done 2026-12-06. Update this line as phases finish.

Compute and storage: all model work runs on Colab Pro from VS Code (Google Colab extension). All datasets, prepared data, checkpoints and run logs live on Google Drive `MyDrive/BeeRemember/`, never in git. See `model/train/README.md`.

- Done: FLEURS, whisper-small, whisper-base and cahya/whisper-small-id downloaded with licenses recorded; Common Voice 27.0 Indonesian uploaded, checked and its license recorded; normalization rules frozen; ASR-IndoCSC chosen as the evaluation test set, uploaded and checked.
- Open questions carried forward: see `docs/decisions.md`.
