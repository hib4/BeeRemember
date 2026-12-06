# Concept summary

Full concept document: https://claude.ai/artifact/86GpdvQPJ5tTr98Ag5LNdR (BeeRemember, App Concept, English). This file is the short version for agents.

## Problem and user

- **Target user:** undergraduate BINUS students who run Indonesian-language interviews or small FGDs for a thesis, research assignment, or student press story. Reachable on campus, so 5+ real test users is realistic.
- **Problem:** manual transcription takes several times the recording length; note-taking splits the interviewer's attention; research interviews are covered by informed consent, so uploading audio to cloud services is undesirable; existing tools handle Indonesian, names, and English loanwords poorly.
- **Solution:** a phone app that transcribes the interview live and offline, with speaker labels and timestamps, then lets the student review and export the transcript.

## Usage scenarios

- One-on-one interview in a classroom, library, or café, phone on the table.
- Small FGD: 1 moderator, 2 to 5 participants. The moderator taps the active speaker's button.

## Features

| Tier | Feature |
|---|---|
| Core | Live transcript: partial text (gray), then final text (black) |
| Core | Session setup: title, interviewer, 1 to 5 interviewees, colors, consent tick |
| Core | Active-speaker buttons; tapping finalizes the sentence in progress |
| Core | Timestamp per final sentence |
| Core | Status: listening or processing, latency, active speaker |
| Core | Local storage, works offline once models are on the phone |
| Supporting | Glossary of names and terms passed as Whisper's initial prompt |
| Supporting | Bookmarks during the interview |
| Supporting | Review screen: edit text, fix labels, search, filter |
| Supporting | Export to .txt and .docx |
| Supporting | Session statistics, delete-session button |
| Optional | Local summary with a small LLM (only after everything else) |

## ASR pipeline (target design)

Microphone (16 kHz mono PCM) → level normalization → Silero VAD → rolling buffer → whisper.cpp inference (quantized fine-tuned model, glossary as initial prompt) → stabilizer (words confirmed across updates become final, LocalAgreement-2 style) → speaker and timestamp tagging → UI and local database.

Window size and update interval must be chosen from measurements on the real phone. Note: `whisper_cpp_flutter_plus` 0.5.1 defaults to 2 s updates over a 30 s window; the concept assumed 1 s over 5 s. Set them explicitly and measure.

## Evaluation plan (summary)

- Baseline: one-on-one, quiet room, phone about 50 cm away.
- Conditions: background noise; code-mixing and technical terms (with and without glossary); FGD with 3 to 4 speakers; model comparison (base vs. fine-tuned small vs. optionally cahya/whisper-small-id).
- Metrics: WER (required), CER, time to first partial, finalization delay, RTF, peak RAM, heat and battery over 30 minutes.
- Error analysis by pattern: names, foreign terms, overlapping speech, fast speech, noise.

## Known limitations

Manual speaker switching, overlapping speech cannot be separated, phone speed varies by device, small models are weaker on spontaneous Indonesian.
