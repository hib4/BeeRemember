"""Tests for prepare.py on generated fake data (tones, made-up sentences).

Run: .venv/bin/python -m pytest model/train/scripts/test_prepare.py -v
"""
import io
import json
import os
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import prepare as prep

CV_DIR = 'cv-corpus-27.0-test/id'
HEADER = ['client_id', 'path', 'sentence_id', 'sentence', 'up_votes', 'down_votes']


def audio_bytes(fmt, seconds=0.2, rate=16000):
    buf = io.BytesIO()
    buf.name = f'x.{fmt.lower()}'
    tone = 0.1 * np.sin(np.linspace(0, 2 * np.pi * 440 * seconds, int(rate * seconds))).astype('float32')
    sf.write(buf, tone, rate, format=fmt)
    return buf.getvalue()


def add_file(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def tsv(rows):
    lines = ['\t'.join(HEADER)] + ['\t'.join([c, p, 'sid', s, '2', '0']) for c, p, s in rows]
    return ('\n'.join(lines) + '\n').encode('utf-8')


# validated clips (client_id, mp3 name, sentence). dev clips are also in validated, as in Common Voice.
DEV = [('spkD', 'd1.mp3', 'Kalimat dev satu.'),
       ('spkD', 'd2.mp3', 'Kalimat dev dua.')]
VALIDATED = DEV + [
    ('spkA', 'a1.mp3', 'Saya pergi ke pasar.'),          # kept
    ('spkA', 'a2.mp3', '  Dia   membaca buku. '),        # kept, whitespace tidied
    ('spkB', 'b1.mp3', 'kalimat DEV satu.'),             # dropped: same sentence as a dev clip (case ignored)
    ('spkD', 'd3.mp3', 'Kalimat lain dari pembicara dev.'),  # dropped: dev speaker (d1 and d2 too)
    ('spkB', 'b2.mp3', 'Klip ini terlalu panjang.'),     # dropped: 31 s
    ('spkB', 'b3.mp3', 'Klip ini tidak ada di arsip.'),  # dropped: mp3 missing
    ('spkC', 'c1.mp3', 'Ini kalimat validasi FLEURS.'),  # dropped: sentence is in FLEURS validation
    ('spkC', 'c2.mp3', ''),                              # dropped: empty sentence
]
DURATIONS = {'d1.mp3': 2000, 'd2.mp3': 3000, 'a1.mp3': 4000, 'a2.mp3': 5000, 'b1.mp3': 1000,
             'd3.mp3': 1000, 'b2.mp3': 31000, 'b3.mp3': 1000, 'c1.mp3': 1000, 'c2.mp3': 1000}

FLEURS_TRAIN = [('Kalimat latih FLEURS pertama.', 1.0), ('Ini kalimat validasi FLEURS.', 1.0),
                ('Kalimat FLEURS yang terlalu panjang.', 31.0)]
FLEURS_VALID = [('Ini kalimat validasi FLEURS.', 1.0)]


def fleurs_table(rows):
    data = []
    for i, (text, seconds) in enumerate(rows):
        # Short clips get a 0.2 s tone; a long clip gets a real 31 s WAV (at 8 kHz, to keep the test small).
        wav = audio_bytes('WAV', seconds=31.0, rate=8000) if seconds > 30 else audio_bytes('WAV')
        data.append({'id': i, 'num_samples': int(seconds * 16000), 'path': f'{i}.wav',
                     'audio': {'bytes': wav, 'path': f'{i}.wav'},
                     'transcription': text.lower(), 'raw_transcription': text, 'gender': 0})
    return pa.Table.from_pylist(data)


@pytest.fixture
def root(tmp_path):
    root = tmp_path / 'BeeRemember'
    cv = root / 'datasets' / 'common_voice_id'
    cv.mkdir(parents=True)
    mp3 = audio_bytes('MP3', rate=48000)
    with tarfile.open(cv / 'cv.tar.gz', 'w:gz') as tar:
        add_file(tar, f'{CV_DIR}/validated.tsv', tsv(VALIDATED))
        add_file(tar, f'{CV_DIR}/dev.tsv', tsv(DEV))
        dur = 'clip\tduration[ms]\n' + ''.join(f'{k}\t{v}\n' for k, v in DURATIONS.items())
        add_file(tar, f'{CV_DIR}/clip_durations.tsv', dur.encode())
        for _, name, _ in VALIDATED:
            if name != 'b3.mp3':
                add_file(tar, f'{CV_DIR}/clips/{name}', mp3)
    fl = root / 'datasets' / 'fleurs_id' / 'parquet-data' / 'id_id'
    fl.mkdir(parents=True)
    pq.write_table(fleurs_table(FLEURS_TRAIN), fl / 'train-00000-of-00001.parquet')
    pq.write_table(fleurs_table(FLEURS_VALID), fl / 'validation-00000-of-00001.parquet')
    pq.write_table(fleurs_table([('tidak dipakai', 1.0)]), fl / 'test-00000-of-00001.parquet')
    return root


def run(root, tmp_path, **kw):
    return prep.prepare(str(root), work_dir=str(tmp_path / 'work'), log=lambda *a: None, **kw)


def read_split(root, split):
    out = root / 'datasets' / 'prepared' / 'v1'
    files = sorted(out.glob(f'{split}-*.parquet'))
    return pa.concat_tables([pq.read_table(f) for f in files]).to_pylist()


def test_selection_and_drop_reasons(root, tmp_path):
    record = run(root, tmp_path)
    train = read_split(root, 'train')
    valid = read_split(root, 'valid')

    assert sorted(r['clip_id'] for r in train if r['source'] == 'cv') == ['cv:a1.mp3', 'cv:a2.mp3']
    assert sorted(r['clip_id'] for r in valid if r['source'] == 'cv') == ['cv:d1.mp3', 'cv:d2.mp3']
    assert [r['text'] for r in train if r['source'] == 'fleurs'] == ['Kalimat latih FLEURS pertama.']
    assert [r['text'] for r in valid if r['source'] == 'fleurs'] == ['Ini kalimat validasi FLEURS.']
    assert 'Dia membaca buku.' in [r['text'] for r in train]

    assert record['dropped']['train'] == {'dev_speaker': 3, 'longer_than_30s': 1, 'missing_mp3': 1,
                                          'empty_text': 1, 'sentence_in_valid': 2}
    assert record['dropped']['fleurs_train'] == {'sentence_in_valid': 1, 'longer_than_30s': 1}
    assert record['train']['by_source']['cv'] == {'clips': 2, 'hours': round(9 / 3600, 2), 'speakers': 1}
    assert record['valid']['by_source']['cv']['speakers'] == 1
    assert record['checks']['cv_speakers_in_train_and_valid'] == 0


def test_no_speaker_or_sentence_shared_between_train_and_valid(root, tmp_path):
    run(root, tmp_path)
    train, valid = read_split(root, 'train'), read_split(root, 'valid')
    assert not ({r['speaker'] for r in train if r['speaker']} & {r['speaker'] for r in valid if r['speaker']})
    assert not ({prep.sentence_key(r['text']) for r in train} & {prep.sentence_key(r['text']) for r in valid})


def test_audio_is_copied_unchanged_and_no_raw_client_id(root, tmp_path):
    run(root, tmp_path)
    rows = read_split(root, 'train') + read_split(root, 'valid')
    mp3 = audio_bytes('MP3', rate=48000)
    for r in rows:
        if r['source'] == 'cv':
            assert r['audio']['bytes'] == mp3
            assert r['speaker'] not in ('spkA', 'spkB', 'spkC', 'spkD') and len(r['speaker']) == 16


def test_decode_check_reads_mp3_and_wav(root, tmp_path):
    record = run(root, tmp_path)
    dc = record['decode_check']
    assert dc['train']['cv']['sample_rates'] == {48000: 2} and dc['train']['cv']['failures'] == []
    assert dc['valid']['fleurs']['sample_rates'] == {16000: 1} and dc['valid']['fleurs']['failures'] == []


def test_record_is_written_last_and_rerun_is_skipped(root, tmp_path):
    first = run(root, tmp_path)
    out = root / 'datasets' / 'prepared' / 'v1'
    saved = json.loads((out / 'prep_record.json').read_text())
    assert saved['train'] == json.loads(json.dumps(first['train']))
    assert not (root / 'datasets' / 'prepared' / 'v1.partial').exists()
    again = run(root, tmp_path)          # skipped: returns the saved record
    assert again == saved


def test_unfinished_output_needs_force(root, tmp_path):
    (root / 'datasets' / 'prepared' / 'v1').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='no prep_record.json'):
        run(root, tmp_path)
    assert run(root, tmp_path, force=True)['checks']['cv_speakers_in_train_and_valid'] == 0


def test_test_set_is_refused(tmp_path):
    with pytest.raises(ValueError, match='ASR-IndoCSC'):
        prep.guard_not_test_set('/content/drive/MyDrive/BeeRemember/datasets/indocsc/x.zip')
    with pytest.raises(ValueError, match='ASR-IndoCSC'):
        prep.prepare(str(tmp_path / 'IndoCSC_root'), work_dir=str(tmp_path / 'w'), log=lambda *a: None)


def test_small_helpers():
    assert prep.clean_text('  a   b\tc \n') == 'a b c'
    assert prep.sentence_key(' Saya  MAU. ') == 'saya mau.'
    assert prep.speaker_hash('x') == prep.speaker_hash('x') != prep.speaker_hash('y')
    assert prep.wav_duration(audio_bytes('WAV', seconds=0.5)) == pytest.approx(0.5)
    assert prep.wav_duration(b'not a wav') is None
