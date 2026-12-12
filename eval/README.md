# Evaluation (Phases 4 and 5)

Answers two questions from the brief: how accurate is the system (WER, CER), and how responsive is it (latency, RTF).

## Layout

```
eval/
  normalization.md          # frozen text normalization rules, used for every number
  requirements.txt          # pinned packages for the eval scripts
  configs/indocsc_v1.json   # Phase 4 models, conditions, CPU-check size
  scripts/
    normalize.py            # normalize(text): the rules of normalization.md in code
    wer.py                  # score(refs, hyps): WER, CER, S/D/I over normalized text (jiwer)
    indocsc.py              # ASR-IndoCSC zip -> segment manifest + record (Drive only)
    noise.py                # DEMAND cafeteria noise: download, check, mix at a fixed SNR
    evaluate.py             # every model x condition on the test set; one record per run (Drive)
    results.py              # run records -> eval/results/ CSV and tables (numbers only)
    errors.py               # error table per run (Drive only) + error-pattern counts
    test_*.py               # tests (pytest); test_wer.py checks a hand-computed example
  templates/
    RESULTS_TEMPLATE.md     # copy per run into results/: YYYY-MM-DD_<model>_<condition>.md
    latency_template.csv    # latency columns: one row per measured clip or session (the app writes the same)
  results/                  # real results only
    YYYY-MM-DD_indocsc_v1.csv/.md   # Phase 4: one CSV and one report per evaluation batch (all runs)
    YYYY-MM-DD_iphone_engine.csv/.md   # Phase 6 step 1: engine check on the iPhone
```

The Phase 4 notebooks are `notebooks/04a_testset.ipynb` (test set), `04b_evaluate.ipynb` (all runs) and `04c_errors.ipynb` (error table and patterns). The manifest and the transcripts of every run are on Drive in `eval/indocsc_v1/`, never in git; only numbers go into `results/`: notebook cell 14 prints every run record as one line, and `python eval/scripts/results.py notebooks/04b_evaluate.ipynb eval/results/<date>_indocsc_v1.csv` writes the CSV from those lines and prints the tables. The same for the error patterns: notebook 04c cell 7, then `python eval/scripts/errors.py notebooks/04c_errors.ipynb eval/results/<date>_indocsc_v1_errors.csv`. The error table itself (reference, output, error type, pattern) quotes the test set and stays on Drive in `eval/indocsc_v1/errors/`.

Local tests: `.venv/bin/python -m pytest eval/scripts -q`. The end-to-end smoke test (`test_evaluate.py`) also needs `BEE_TINY_MODEL=<whisper-tiny folder> BEE_EVAL_SMOKE=1`, network and cmake (`PATH="$PWD/.venv/bin:$PATH"`).

The test set is ASR-IndoCSC (MagicHub, CC BY-NC-ND 4.0), kept on Drive in `datasets/indocsc/` and never in this repo; see `docs/decisions.md`. It is never used for training. Do not quote its transcript text in results files or the report (its README forbids reproducing any part without permission; see `docs/decisions.md`). Describe errors by type and count instead.

## Rules

- Same test set, same normalization, same script for every model and condition.
- Record the command, model file, config, hardware, and date with every result.
- Before trusting `wer.py`, check it against a WER you computed by hand on a tiny example.
- A run that was not done is reported as "not run", never estimated.
