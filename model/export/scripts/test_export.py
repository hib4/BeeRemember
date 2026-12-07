"""Tests for export.py. They need whisper-tiny on disk (path in BEE_TINY_MODEL), see model/train/scripts/test_train.py.

The smoke test also needs BEE_EXPORT_SMOKE=1, network access and cmake (.venv/bin/pip install cmake): it clones and
builds the pinned whisper.cpp, converts and quantizes whisper-tiny, and runs whisper-cli on tones (pipeline check
only, its transcripts mean nothing).
Run: BEE_TINY_MODEL=/path/to/whisper-tiny BEE_EXPORT_SMOKE=1 .venv/bin/python -m pytest model/export/scripts -v
"""
import json
import os
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import export
import prepare
from test_train import TINY, needs_tiny, tone

needs_smoke = pytest.mark.skipif(os.environ.get('BEE_EXPORT_SMOKE') != '1' or not os.path.isdir(TINY),
                                 reason='set BEE_EXPORT_SMOKE=1 and BEE_TINY_MODEL (needs network and cmake)')


def saved_like_training(src, dst):
    """Save a model the way train.py does (transformers 5: tokenizer.json only, no vocab.json)."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    WhisperForConditionalGeneration.from_pretrained(src).save_pretrained(dst)
    WhisperProcessor.from_pretrained(src).save_pretrained(dst)
    return dst


@needs_tiny
def test_training_output_has_no_vocab_json_but_the_same_tokenizer(tmp_path):
    final = saved_like_training(TINY, tmp_path / 'final')
    assert not (final / 'vocab.json').exists()      # why stage() copies it from the base model
    assert export.same_tokenizer(final, TINY)


@needs_tiny
def test_stage_refuses_a_different_tokenizer(tmp_path):
    final = saved_like_training(TINY, tmp_path / 'final')
    staged = export.stage(final, TINY, tmp_path / 'stage')
    assert sorted(os.listdir(staged)) == ['added_tokens.json', 'config.json', 'generation_config.json',
                                          'model.safetensors', 'vocab.json']
    tok = json.loads((final / 'tokenizer.json').read_text())
    tok['model']['vocab']['saya'] = 999999
    (final / 'tokenizer.json').write_text(json.dumps(tok))
    assert not export.same_tokenizer(final, TINY)
    with pytest.raises(ValueError):
        export.stage(final, TINY, tmp_path / 'stage2')


def fake_root(tmp_path):
    """A fake Drive: whisper-tiny as base and as 'fine-tuned' model, and valid clips of 2 s tones."""
    root = tmp_path / 'BeeRemember'
    shutil.copytree(TINY, root / 'models' / 'whisper-tiny', ignore=shutil.ignore_patterns('.cache'))
    saved_like_training(TINY, root / 'models' / 'smoke')
    data = root / 'datasets' / 'prepared' / 'v1'
    data.mkdir(parents=True)
    rows = [{'audio': {'bytes': tone('MP3', 2.0) if i % 2 else tone('WAV', 2.0, 16000),
                       'path': f'v{i}.' + ('mp3' if i % 2 else 'wav')},
             'text': f'kalimat nomor {i}.', 'source': 'cv' if i % 2 else 'fleurs', 'speaker': '', 'duration_s': 2.0,
             'clip_id': f'v{i}'} for i in range(4)]
    pq.write_table(pa.Table.from_pylist(rows, schema=prepare.SCHEMA), data / 'valid-00000.parquet')
    return root


@needs_smoke
def test_smoke_export(tmp_path):
    root = fake_root(tmp_path)
    rec = export.export(str(root), run_name='smoke', base_model_dir='models/whisper-tiny', per_source=1,
                        work_dir=str(tmp_path / 'work'), log=print)
    out = root / 'models' / 'smoke-ggml'
    sizes = {k: (out / v['file']).stat().st_size for k, v in rec['files'].items()}
    assert set(sizes) == {'f16', 'q8_0', 'q5_0'}
    assert sizes['q5_0'] < sizes['q8_0'] < sizes['f16']
    for k, v in rec['files'].items():
        assert v['bytes'] == sizes[k] and any('n_vocab' in l for l in v['load_lines']), k
        assert v['clips_without_output'] == 0
    assert rec['check']['clips'] == 2 and set(rec['check']['scores']) == {'hf', 'f16', 'q8_0', 'q5_0'}
    assert 'same_as_hf' in rec['check']['scores']['f16']
    assert (out / 'export_record.json').exists() and not (root / 'models' / 'smoke-ggml.partial').exists()
    # A second call finds the record and does nothing.
    assert export.export(str(root), run_name='smoke', work_dir=str(tmp_path / 'work'), log=print) == \
        json.loads((out / 'export_record.json').read_text())
