"""wer.score() against numbers worked out by hand.

Run: .venv/bin/python -m pytest eval/scripts/test_wer.py -v
"""
import pytest

from wer import score


def test_hand_computed_example():
    refs = ['Saya mau pergi ke pasar.', 'Apa kabar?', 'Dia makan nasi.']
    hyps = ['saya mau pergi pasar', 'apa kabar kamu', 'dia minum nasi']
    # By hand, after normalization (lowercase, no punctuation):
    #   pair 1: "ke" missing              -> 1 deletion      ref 5 words, 23 chars; chars: "ke " deleted = 3
    #   pair 2: "kamu" added              -> 1 insertion     ref 2 words,  9 chars; chars: " kamu" inserted = 5
    #   pair 3: "makan" -> "minum"        -> 1 substitution  ref 3 words, 14 chars; chars: a>i k>n a>u n>m = 4
    #   WER = 3 / 10 = 0.3      CER = (3 + 5 + 4) / (23 + 9 + 14) = 12 / 46 = 0.2609
    s = score(refs, hyps)
    assert (s['substitutions'], s['deletions'], s['insertions'], s['hits']) == (1, 1, 1, 8)
    assert s['ref_words'] == 10 and s['wer'] == 0.3
    assert s['ref_chars'] == 46 and s['char_errors'] == 12 and s['cer'] == round(12 / 46, 4)
    assert (s['pairs'], s['pairs_scored'], s['pairs_empty_ref']) == (3, 3, 0)


def test_empty_reference_is_left_out_and_missing_output_is_all_deletions():
    s = score(['[inaudible]', 'eh hmm', 'satu dua'], ['halo', 'apa', None])
    assert (s['pairs'], s['pairs_scored'], s['pairs_empty_ref']) == (3, 1, 2)
    assert s['deletions'] == 2 and s['wer'] == 1.0


def test_numbers_are_normalized_on_both_sides():
    assert score(['saya punya 2 kucing'], ['saya punya dua kucing'])['wer'] == 0.0


def test_lengths_must_match():
    with pytest.raises(ValueError):
        score(['a'], [])
