"""Tests for indocsc.py on a made-up zip in the ASR-IndoCSC layout (tones and invented sentences, no real data).

Run: .venv/bin/python -m pytest eval/scripts/test_indocsc.py -v
"""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import soundfile as sf

import indocsc

# Invented lines in the documented format. Line 3 of the first file is broken on purpose.
FAKE_TXT = {
    'G0001_1_0_S0001': '[0.500,2.500]\tS0001\tF\tSaya mau pergi ke pasar.\n'
                       '[2.000,3.000]\tS0001\tF\t[LAUGHTER] eh hmm\n'
                       'this line is broken\n'
                       '[4.000,40.000]\tS0001\tF\tKalimat panjang (bisik) untuk tes 2 kali.\n',
    'G0001_1_0_S0002': '﻿[1.0,1.6]\tS0002\tM\tIya.\n'
                       '[2.000,3.000]\tS0002\tM\t\n',
}


def tone_wav(seconds, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(2 * np.pi * 440 * t)).astype('float32'), sr, format='WAV', subtype='PCM_16')
    return buf.getvalue()


def fake_root(tmp_path):
    root = tmp_path / 'BeeRemember'
    d = root / 'datasets' / 'indocsc'
    d.mkdir(parents=True)
    path = d / 'Indonesian_Conversational_Speech_Corpus.zip'
    with zipfile.ZipFile(path, 'w') as zf:
        for stem, text in FAKE_TXT.items():
            zf.writestr(f'WAV/{stem}.wav', tone_wav(41.0))
            zf.writestr(f'TXT/{stem}.txt', text.encode('utf-8'))
        zf.writestr('README.txt', 'made up for tests')
    return root, hashlib.sha256(path.read_bytes()).hexdigest()


def test_parse_line_format():
    segs, unparsed = indocsc.parse_transcript(FAKE_TXT['G0001_1_0_S0001'], 'G0001_1_0_S0001')
    assert unparsed == [3]
    assert [s['clip_id'] for s in segs] == ['G0001_1_0_S0001_0001', 'G0001_1_0_S0001_0002', 'G0001_1_0_S0001_0004']
    assert segs[0]['start'] == 0.5 and segs[0]['end'] == 2.5 and segs[0]['speaker'] == 'S0001'
    assert segs[0]['conversation'] == 'G0001_1_0'
    segs, unparsed = indocsc.parse_transcript(FAKE_TXT['G0001_1_0_S0002'], 'G0001_1_0_S0002')
    assert unparsed == [] and segs[0]['start'] == 1.0 and segs[1]['text'] == ''   # BOM and empty text are fine


def test_tags_are_named_only_when_they_cannot_hold_words():
    assert indocsc.tag_names('[LAUGHTER] ya (bisik) [*] <NOISE>') == ['[LAUGHTER]', '(...)', '[*]', '<NOISE>']


def test_prepare_writes_manifest_and_a_record_without_text(tmp_path):
    root, sha = fake_root(tmp_path)
    rec = indocsc.prepare_testset(str(root), expected_sha256=sha, log=print)
    out = root / 'eval' / 'indocsc_v1'
    manifest = json.loads((out / 'manifest.json').read_text())
    assert len(manifest) == rec['segments'] == 5 and rec['unparsed_lines'] == 1
    assert manifest[0]['wav'] == 'WAV/G0001_1_0_S0001.wav'
    assert rec['duration_s']['buckets'] == {'0-1 s': 1, '1-5 s': 3, '5-10 s': 0, '10-20 s': 0, '20-30 s': 0,
                                            '>30 s': 1}
    assert rec['empty_text'] == 1 and rec['empty_after_normalize'] == 2
    assert rec['tags'] == {'[LAUGHTER]': 1, '(...)': 1}
    f1 = rec['per_file']['G0001_1_0_S0001']
    assert f1['overlapping_segments'] == 1 and f1['unparsed_lines'] == [3] and f1['end_after_wav_end'] == 0
    # No transcript text may reach the record.
    dumped = json.dumps(rec)
    for s in manifest:
        for word in s['text'].replace('.', ' ').split():
            if len(word) > 3 and word.isalpha():
                assert word not in dumped, word
    # A second call finds the record and does nothing.
    assert indocsc.prepare_testset(str(root), expected_sha256=sha) == rec


def test_wrong_archive_is_refused(tmp_path):
    root, _ = fake_root(tmp_path)
    with pytest.raises(RuntimeError, match='SHA-256'):
        indocsc.prepare_testset(str(root), expected_sha256='0' * 64)
