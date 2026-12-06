# Evaluation (Phases 4 and 5)

Answers two questions from the brief: how accurate is the system (WER, CER), and how responsive is it (latency, RTF).

## Layout

```
eval/
  normalization.md          # frozen text normalization rules, used for every number
  requirements.txt          # pinned packages for the eval scripts
  scripts/
    normalize.py            # normalize(text): the rules of normalization.md in code
    test_normalize.py       # hand-written examples per rule (pytest)
    wer.py                  # WER and CER over a manifest (placeholder)
  results/
    RESULTS_TEMPLATE.md     # copy per run: YYYY-MM-DD_<model>_<condition>.md
    latency_template.csv    # one row per measured clip or session
```

Audio and reference transcripts live in `data/interviews/` (gitignored). Results files may include short anonymized error examples only if the speaker consented and no personal information is shown.

## Rules

- Same test set, same normalization, same script for every model and condition.
- Record the command, model file, config, hardware, and date with every result.
- Before trusting `wer.py`, check it against a WER you computed by hand on a tiny example.
- A run that was not done is reported as "not run", never estimated.
