# Decision log

One entry per decision, newest at the bottom. Agents: read this before changing any technology choice, and add an entry when you make one.

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| 2026-12-05 | Flutter | Chosen for the app | Hiba |
| 2026-12-05 | Android first, iOS only if time allows | One platform is enough for the brief within one term | Proposed, Hiba to confirm |
| 2026-12-05 | whisper.cpp for on-device ASR | Runs locally on phones, supports quantized Whisper models | Concept doc |
| 2026-12-05 | Fine-tune openai/whisper-small on Indonesian, whisper-base as fallback | Small Whisper models are weak on Indonesian without fine-tuning | Hiba |
| 2026-12-05 | Manual speaker buttons, no diarization | Diarization is too heavy for the phone and the timeline | Proposed, Hiba to confirm |

## Open questions

- Can Common Voice Indonesian be downloaded from Mozilla Data Collective? License?
- TITML-IDN license, if used as fallback.
- Does the lecturer accept a fine-tuned third-party model as a "local model"?
- Test phone: brand, RAM, chipset.
- Where to recruit 5+ target users.
