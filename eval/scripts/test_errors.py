"""Tests for errors.py on invented sentences (no test-set text): each pattern on a hand-made example, and the error
regions always hold exactly the errors wer.py counts.

Run: .venv/bin/python -m pytest eval/scripts/test_errors.py -v
"""
import json

import pyarrow as pa
import pyarrow.parquet as pq

import errors
from wer import score


def test_helpers():
    assert errors.edit_distance('kitten', 'sitting') == 3 and errors.edit_distance('', 'abc') == 3
    assert errors.has_loop(['ya'] * 4) and errors.has_loop(['a', 'b'] * 4) and not errors.has_loop(['a', 'b'] * 3)
    assert errors.is_spacing(['ke', 'mana'], ['kemana']) and errors.is_spacing(['anak', 'anak'], ['anak-anak'])
    assert errors.is_spacing(['ke', 'mana', 'saja'], ['kemana', 'aja'])          # joined pair inside a longer region
    assert not errors.is_spacing(['makan'], ['minum'])
    assert errors.is_near_miss(['sekolah'], ['sekola']) and not errors.is_near_miss(['makan'], ['minum'])
    assert [errors.bucket_of(x) for x in (0.4, 1.0, 4.9, 5.0)] == ['<1 s', '1-2 s', '2-5 s', '>=5 s']


def test_regions_by_hand():
    # ref: saya mau pergi ke pasar sekarang      hyp: saya mau pergi pasar sekarang juga
    # "ke" deleted (region 1), "juga" inserted at the end (region 2); 5 reference words hit. Any other alignment
    # costs more than these 2 edits.
    regs, hit = errors.regions('saya mau pergi ke pasar sekarang'.split(), 'saya mau pergi pasar sekarang juga'.split())
    assert regs == [(['ke'], [], 0, 1, 0), ([], ['juga'], 0, 0, 1)]
    assert hit == [True, True, True, False, True, True]


SEGS = [  # conversation c1: speaker A on a.wav, speaker B on b.wav
    {'clip_id': 'a1', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 0.0, 'end': 2.0,
     'text': 'saya mau ke sekolah'},                    # near_miss: sekolah -> sekola
    {'clip_id': 'a2', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 3.0, 'end': 3.5,
     'text': 'kamu ke mana'},                           # spacing: ke mana -> kemana
    {'clip_id': 'a3', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 6.0, 'end': 8.0,
     'text': 'iya betul'},                              # cross_talk: "nanti" said by B at the same time
    {'clip_id': 'a4', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 10.0, 'end': 16.0,
     'text': 'gimana kabarmu'},                         # oov: "gimana" not in training text
    {'clip_id': 'a5', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 20.0, 'end': 22.0,
     'text': 'buku itu bagus'},                         # no_output
    {'clip_id': 'a6', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 30.0, 'end': 32.0,
     'text': 'oke'},                                    # loop
    {'clip_id': 'a7', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 40.0, 'end': 42.0,
     'text': 'makan nasi'},                             # other: makan -> minum
    {'clip_id': 'a8', 'conversation': 'c1', 'wav': 'a.wav', 'speaker': 'A', 'start': 50.0, 'end': 51.0,
     'text': '[LAUGHTER]'},                             # empty after normalization: not scored
    {'clip_id': 'b1', 'conversation': 'c1', 'wav': 'b.wav', 'speaker': 'B', 'start': 7.0, 'end': 9.0,
     'text': 'nanti dulu'},
]
HYPS = {'a1': 'saya mau ke sekola', 'a2': 'kamu kemana', 'a3': 'iya betul nanti', 'a4': 'kemana kabarmu',
        'a5': '', 'a6': 'oke oke oke oke oke', 'a7': 'minum nasi', 'a8': 'ha ha', 'b1': 'nanti dulu'}
VOCAB = set('saya mau ke sekolah kamu mana iya betul kabarmu buku itu bagus oke makan nasi nanti dulu'.split())


def test_each_pattern_and_totals_match_wer():
    counts, table = errors.analyse_run(SEGS, HYPS, VOCAB, errors.partners(SEGS))
    by_clip = {}
    for t in table:
        by_clip.setdefault(t['clip_id'], []).append(t['pattern'])
    assert by_clip == {'a1': ['near_miss'], 'a2': ['spacing'], 'a3': ['cross_talk'], 'a4': ['oov'],
                       'a5': ['no_output'], 'a6': ['loop'], 'a7': ['other']}
    s = score([x['text'] for x in SEGS], [HYPS[x['clip_id']] for x in SEGS])
    assert counts['totals'] == {'S': s['substitutions'], 'D': s['deletions'], 'I': s['insertions']}
    assert sum(g['ref_words'] for g in counts['duration'].values()) == s['ref_words']
    assert counts['vocabulary']['not_in_training_text'] == {'ref_words': 1, 'missed': 1, 'miss_rate': 1.0}
    # a3 (6-8 s) and B's b1 (7-9 s) overlap each other in time; the others overlap nothing.
    assert counts['overlap']['overlaps_other_speaker']['segments'] == 2
    assert counts['duration']['>=5 s']['segments'] == 1 and counts['duration']['>=5 s']['wer'] == 0.5


def test_error_patterns_end_to_end(tmp_path):
    root = tmp_path / 'BeeRemember'
    tdir = root / 'eval' / 'indocsc_v1'
    (tdir / 'runs' / 'm__clean').mkdir(parents=True)
    (tdir / 'manifest.json').write_text(json.dumps(SEGS))
    s = score([x['text'] for x in SEGS], [HYPS[x['clip_id']] for x in SEGS])
    (tdir / 'runs' / 'm__clean' / 'hyps.json').write_text(json.dumps(HYPS))
    (tdir / 'runs' / 'm__clean' / 'record.json').write_text(json.dumps({'scores': {'all': s}}))
    prep = root / 'datasets' / 'prepared' / 'v1'
    prep.mkdir(parents=True)
    pq.write_table(pa.table({'text': [' '.join(sorted(VOCAB)), 'Saya 2 kali.']}), prep / 'train-00000.parquet')
    cfg = {'testset': 'indocsc_v1', 'skip_speakers': [], 'conditions': [{'name': 'clean'}, {'name': 'noisy'}],
           'models': [{'name': 'm'}]}
    rows = errors.error_patterns(str(root), cfg, code_sha256={'errors.py': 'test'})
    assert rows[0]['vocabulary']['sentences'] == 2 and rows[0]['vocabulary']['words'] == len(VOCAB | {'dua', 'kali'})
    assert rows[1]['status'] == 'done' and rows[1]['matches_record'] is True
    assert rows[2] == {'model': 'm', 'condition': 'noisy', 'status': 'not run'}
    assert (tdir / 'errors' / 'm__clean.csv').read_text().count('\n') == 1 + 7
    # Counts and the CSV rows for git hold no sentence text.
    dumped = json.dumps(rows) + json.dumps(errors.flat(rows)) + errors.markdown(rows)
    for x in SEGS:
        assert x['text'] not in dumped
    assert 'gimana' not in dumped and 'sekola' not in dumped
    assert '| m / clean |' in errors.markdown(rows)
