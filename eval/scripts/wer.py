"""WER and CER for reference/hypothesis pairs (Phase 4). The only scoring code for test-set numbers.

Both sides go through normalize() (eval/normalization.md), then jiwer 4.0.0 aligns them: words split on spaces for
WER, characters (spaces included) for CER. Errors and reference lengths are summed over all pairs, so a long
segment counts more than a short one.

A pair whose normalized reference is empty (e.g. only [inaudible] or fillers) is left out, because it has no words
to get wrong; how many were left out is returned. A missing hypothesis (None) counts as empty: every word deleted.

Test: .venv/bin/python -m pytest eval/scripts/test_wer.py -v  (checked against a hand-computed example)
"""
import jiwer

# --- local imports (the notebook defines these in earlier cells instead) ---
from normalize import normalize
# --- end local imports ---


def score(refs, hyps):
    """Scores for a list of references and the matching hypotheses. Returns plain numbers only (no text)."""
    if len(refs) != len(hyps):
        raise ValueError(f'{len(refs)} references but {len(hyps)} hypotheses')
    pairs = [(normalize(r), normalize(h or '')) for r, h in zip(refs, hyps)]
    kept = [(r, h) for r, h in pairs if r]
    out = {'pairs': len(pairs), 'pairs_scored': len(kept), 'pairs_empty_ref': len(pairs) - len(kept)}
    if not kept:
        return out
    r, h = [p[0] for p in kept], [p[1] for p in kept]
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    out.update(wer=round(w.wer, 4), cer=round(c.cer, 4),
               ref_words=w.hits + w.substitutions + w.deletions,
               substitutions=w.substitutions, deletions=w.deletions, insertions=w.insertions, hits=w.hits,
               ref_chars=c.hits + c.substitutions + c.deletions,
               char_errors=c.substitutions + c.deletions + c.insertions)
    return out
