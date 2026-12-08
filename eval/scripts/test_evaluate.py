"""Tests for evaluate.py on the made-up IndoCSC zip of test_indocsc.py (tones, invented sentences).

The smoke test also needs BEE_TINY_MODEL (whisper-tiny), BEE_EVAL_SMOKE=1, network access and cmake: it builds
whisper.cpp for the CPU, converts whisper-tiny to ggml and runs both engines (pipeline check only, the transcripts
of tones mean nothing).
Run: BEE_TINY_MODEL=/path/to/whisper-tiny BEE_EVAL_SMOKE=1 .venv/bin/python -m pytest eval/scripts/test_evaluate.py -v
"""
import hashlib
import io
import json
import os
import shutil
import zipfile

import numpy as np
import pytest
import soundfile as sf

import evaluate
import indocsc
import test_indocsc

TINY = os.environ.get('BEE_TINY_MODEL', '')
needs_smoke = pytest.mark.skipif(os.environ.get('BEE_EVAL_SMOKE') != '1' or not os.path.isdir(TINY),
                                 reason='set BEE_EVAL_SMOKE=1 and BEE_TINY_MODEL (needs network and cmake)')


def fake_testset(tmp_path):
    root, sha = test_indocsc.fake_root(tmp_path)
    indocsc.prepare_testset(str(root), expected_sha256=sha, log=print)
    return root


def config(**changes):
    cfg = json.loads((evaluate.Path(evaluate.__file__).parents[1] / 'configs' / 'indocsc_v1.json').read_text())
    cfg.update(changes)
    return cfg


def test_config_lists_every_model_and_condition():
    cfg = config()
    assert [m['name'] for m in cfg['models']] == ['whisper-base', 'whisper-small', 'whisper-small-id-v1',
                                                 'whisper-small-id-v1-q8_0', 'whisper-small-id-v1-q5_0',
                                                 'cahya-whisper-small-id']
    assert [(c['name'], c['snr_db']) for c in cfg['conditions']] == [('clean', None), ('cafeteria_10db', 10),
                                                                     ('cafeteria_0db', 0)]


def test_clips_are_cut_padded_and_speakers_skipped(tmp_path):
    root = fake_testset(tmp_path)
    segs, skipped, _ = evaluate.load_segments(str(root), config(skip_speakers=['S0002']))
    assert skipped == 2 and [s['clip_id'] for s in segs] == ['G0001_1_0_S0001_0001', 'G0001_1_0_S0001_0002',
                                                             'G0001_1_0_S0001_0004']
    segs, _, _ = evaluate.load_segments(str(root), config(skip_speakers=[]))
    clips = evaluate.load_clips(str(root), segs, 1.0)
    x, n = clips['G0001_1_0_S0002_0001']                # 1.0 to 1.6 s: 0.6 s of audio, padded to 1 s
    assert n == 9600 and len(x) == 16000 and not x[n:].any() and x.dtype == np.int16
    x, n = clips['G0001_1_0_S0001_0004']                # 4 to 40 s
    assert n == len(x) == 36 * 16000


def test_noise_condition_is_the_same_for_every_model(tmp_path):
    root = fake_testset(tmp_path)
    segs, _, _ = evaluate.load_segments(str(root), config())
    clips = evaluate.load_clips(str(root), segs, 1.0)
    noise = (0.01 * np.random.default_rng(1).standard_normal(16000 * 60)).astype(np.float32)
    clean = evaluate.condition_audio(clips, None, noise)
    a = evaluate.condition_audio(clips, 10, noise)
    b = evaluate.condition_audio(clips, 10, noise)
    k = 'G0001_1_0_S0001_0001'
    assert np.array_equal(clean[k], clips[k][0]) and np.array_equal(a[k], b[k]) and not np.array_equal(a[k], clean[k])


def test_broken_utf8_from_whisper_cli_is_replaced(tmp_path):
    # whisper.cpp can cut a multi-byte character in half (seen on Colab, 2026-12-08). A fake whisper-cli prints and
    # writes such bytes; the run must go on, with U+FFFD in place of the broken bytes.
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    cli = bin_dir / 'whisper-cli'
    cli.write_text('#!/usr/bin/env python3\nimport sys\n'
                   'for w in [a for a in sys.argv[1:] if a.endswith(".wav")]:\n'
                   '    open(w + ".txt", "wb").write(b"saya \\xe8\\x9d pergi\\n")\n'
                   '    sys.stdout.buffer.write(b"saya \\xe8\\x9d pergi\\n")\n')
    cli.chmod(0o755)
    wavs = [str(tmp_path / 'a.wav'), str(tmp_path / 'b.wav')]
    texts, _, _, _ = evaluate.cli_transcribe(str(bin_dir), 'model.bin', wavs, [], print)
    assert texts == ['saya \ufffd pergi'] * 2
    assert evaluate.normalize(texts[0]) == 'saya pergi'


def fake_noise_spec(work_dir):
    buf = io.BytesIO()
    sf.write(buf, (0.01 * np.random.default_rng(2).standard_normal(16000 * 60)).astype(np.float32), 16000,
             format='WAV', subtype='PCM_16')
    os.makedirs(os.path.join(work_dir, 'noise'), exist_ok=True)
    path = os.path.join(work_dir, 'noise', 'fake_noise.zip')
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('PCAFETER/ch01.wav', buf.getvalue())
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    return {**evaluate.DEMAND_PCAFETER, 'file': 'fake_noise.zip', 'sha256': sha}


@needs_smoke
def test_smoke_evaluate(tmp_path):
    import export
    root = fake_testset(tmp_path)
    work = str(tmp_path / 'work')
    # whisper-tiny as an hf model and, converted to ggml, as a cpp model.
    shutil.copytree(TINY, root / 'models' / 'tiny', ignore=shutil.ignore_patterns('.cache'))
    commands = []
    stage = export.stage(TINY, TINY, str(tmp_path / 'stage'))
    wcpp = export.clone_at(export.WHISPER_CPP['url'], export.WHISPER_CPP['commit'], os.path.join(work, 'whisper.cpp'),
                           commands, print)
    wrepo = export.clone_at(export.OPENAI_WHISPER['url'], export.OPENAI_WHISPER['commit'],
                            str(tmp_path / 'whisper'), commands, print)
    export.convert(stage, wcpp, wrepo, str(root / 'models' / 'tiny-ggml'), 'tiny-f16.bin', commands, print)
    cfg = config(models=[{'name': 'tiny', 'engine': 'hf', 'path': 'models/tiny'},
                         {'name': 'tiny-f16', 'engine': 'cpp', 'path': 'models/tiny-ggml/tiny-f16.bin'}],
                 conditions=[{'name': 'clean', 'snr_db': None}, {'name': 'noise_5db', 'snr_db': 5}],
                 cpu_check={'condition': 'clean', 'segments': 2, 'seed': 42},
                 generation_config_fallback='models/tiny', hf_batch_size=2)
    spec = fake_noise_spec(work)
    rows = evaluate.evaluate(str(root), cfg, work_dir=work, cuda=False, noise_spec=spec,
                             code_sha256={'evaluate.py': 'test'})
    assert [(r['model'], r['condition'], r['status']) for r in rows] == [
        ('tiny', 'clean', 'done'), ('tiny-f16', 'clean', 'done'), ('tiny', 'noise_5db', 'done'),
        ('tiny-f16', 'noise_5db', 'done'), ('tiny-f16', 'cpu_check', 'done')]
    runs = root / 'eval' / 'indocsc_v1' / 'runs'
    rec = json.loads((runs / 'tiny-f16__noise_5db' / 'record.json').read_text())
    assert rec['testset']['segments_transcribed'] == 5 and rec['scores']['all']['pairs'] == 5
    assert rec['condition']['noise']['sha256'] == spec['sha256']
    assert rec['rtf'] > 0 and rec['model']['weights_sha256'] and 'whisper-cli' in rec['engine_info']['command']
    hf = json.loads((runs / 'tiny__clean' / 'record.json').read_text())
    assert hf['engine_info']['generation_config_from'].endswith('models/tiny')
    assert len(json.loads((runs / 'tiny__clean' / 'hyps.json').read_text())) == 5
    # No reference text in any record.
    manifest = json.loads((root / 'eval' / 'indocsc_v1' / 'manifest.json').read_text())
    for p in runs.glob('*/record.json'):
        text = p.read_text()
        for s in manifest:
            for word in s['text'].replace('.', ' ').split():
                if len(word) > 3 and word.isalpha():
                    assert word not in text, (p, word)
    # results.py turns the same records into flat rows, also without text.
    import results
    flat = results.runs(str(root), cfg)
    assert [(r['kind'], r['model'], r['condition'], r['status']) for r in flat] == [
        ('run', 'tiny', 'clean', 'done'), ('run', 'tiny-f16', 'clean', 'done'), ('run', 'tiny', 'noise_5db', 'done'),
        ('run', 'tiny-f16', 'noise_5db', 'done'), ('cpu_check', 'tiny-f16', 'cpu_check', 'done')]
    assert flat[3]['wer'] == rec['scores']['all']['wer'] and flat[3]['outputs_with_broken_utf8'] == 0
    assert flat[0]['generation_config_from'] == 'models/tiny' and str(root) not in json.dumps(flat)
    assert flat[4]['segments_compared'] == 2 and flat[4]['device'] == 'cpu'
    for s in manifest:
        for word in s['text'].replace('.', ' ').split():
            if len(word) > 3 and word.isalpha():
                assert word not in json.dumps(flat), word
    # A second call finds every record and runs nothing.
    mtime = (runs / 'tiny__clean' / 'record.json').stat().st_mtime
    assert evaluate.evaluate(str(root), cfg, work_dir=work, cuda=False, noise_spec=spec) == rows
    assert (runs / 'tiny__clean' / 'record.json').stat().st_mtime == mtime
