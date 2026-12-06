# Data: consent and privacy rules

Everything in this folder except this README is gitignored. Keep it that way.

## Rules

1. **Never commit audio, recordings, or personal data.** That includes interview audio, real transcripts, participant names, contact details, consent forms, and questionnaire sheets with names. Keep them on your own drive or a private cloud folder you control.
2. **Written consent first.** Everyone recorded for the evaluation set or in user testing signs a consent form before recording. The form says what is recorded, what it is used for (this course project), where it is stored, and that it is deleted after grading.
3. **Use anonymous IDs.** Refer to speakers and testers as S1, S2 and U1, U2. Keep the ID-to-name key separate from the data, and never in this repo.
4. **Public datasets:** follow each dataset's license and terms. Record the source, version, and license in `docs/decisions.md`. Do not redistribute them here.
5. **Keep the test set separate.** Your own interview recordings are for evaluation only. Never use them for training.
6. **Delete on request.** If a participant withdraws, delete their audio and transcripts and rerun any affected numbers.

## Suggested local layout (not committed)

```
data/
  public/            # downloaded datasets (Common Voice, FLEURS, ...)
  interviews/
    audio/           # S01_quiet.wav, S02_noisy.wav, ... 16 kHz mono WAV
    references/      # S01_quiet.txt, ... hand-written reference transcripts
    manifest.csv     # id, condition, duration_s, speakers, notes
```
