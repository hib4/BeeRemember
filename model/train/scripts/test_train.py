"""Tests for train.py. Unit tests use generated tones; the smoke test trains openai/whisper-tiny for a few steps
on CPU (pipeline check only, its numbers mean nothing).

The tests that need whisper-tiny are skipped unless it is on disk (path in BEE_TINY_MODEL), e.g. downloaded with
huggingface_hub.snapshot_download('openai/whisper-tiny', local_dir=...).
Run: BEE_TINY_MODEL=/path/to/whisper-tiny .venv/bin/python -m pytest model/train/scripts/test_train.py -v
"""
import io
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import prepare
import train

TINY = os.environ.get('BEE_TINY_MODEL', '')
needs_tiny = pytest.mark.skipif(not os.path.isdir(TINY), reason='set BEE_TINY_MODEL to a whisper-tiny folder')


def tone(fmt, seconds=0.5, rate=48000):
    buf = io.BytesIO()
    buf.name = f'x.{fmt.lower()}'
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    sf.write(buf, (0.1 * np.sin(2 * np.pi * 440 * t)).astype('float32'), rate, format=fmt)
    return buf.getvalue()


def test_load_audio_resamples_to_16k_mono():
    wav = train.load_audio(tone('MP3', 0.5, 48000), 'a.mp3')
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert abs(len(wav) - 8000) < 1200          # mp3 adds some padding frames
    assert len(train.load_audio(tone('WAV', 0.5, 16000), 'b.wav')) == 8000


def test_pick_rows_is_fixed_and_capped():
    table = pa.table({'source': ['cv'] * 10 + ['fleurs'] * 3, 'text': [str(i) for i in range(13)]})
    a = train.pick_rows(table, 4, seed=42).column('text').to_pylist()
    b = train.pick_rows(table, 4, seed=42).column('text').to_pylist()
    assert a == b and len(a) == 7                # 4 cv + all 3 fleurs
    assert train.rows_of_source(table, 'fleurs').num_rows == 3


def test_auto_precision_uses_fp16_when_bf16_is_only_emulated(monkeypatch):
    # A T4: bf16 works only by emulation (torch's default check says yes), so 'auto' must pick fp16.
    monkeypatch.setattr(train.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(train.torch.cuda, 'is_bf16_supported', lambda including_emulation=True: including_emulation)
    assert train.precision_flags('auto') == ('fp16', {'fp16': True, 'bf16': False})
    # An A100 or L4: bf16 in hardware.
    monkeypatch.setattr(train.torch.cuda, 'is_bf16_supported', lambda including_emulation=True: True)
    assert train.precision_flags('auto')[0] == 'bf16'


@needs_tiny
def test_collator_masks_padding_and_drops_start_token():
    from transformers import WhisperProcessor
    proc = WhisperProcessor.from_pretrained(TINY, language='indonesian', task='transcribe')
    start = proc.tokenizer.convert_tokens_to_ids('<|startoftranscript|>')
    ids = proc.tokenizer(['saya', 'saya pergi ke pasar']).input_ids
    assert ids[0][0] == start
    feats = np.zeros((80, 3000), dtype=np.float32)
    batch = train.Collator(proc, start)([{'input_features': feats, 'labels': i} for i in ids])
    assert batch['input_features'].shape == (2, 80, 3000)
    assert (batch['labels'][:, 0] != start).all()
    assert batch['labels'].shape[1] == len(ids[1]) - 1
    assert (batch['labels'][0] == -100).sum() == len(ids[1]) - len(ids[0])


@needs_tiny
def test_compute_metrics_uses_normalize():
    from transformers import EvalPrediction, WhisperProcessor
    tok = WhisperProcessor.from_pretrained(TINY, language='indonesian', task='transcribe').tokenizer
    refs = tok(['Saya MAU pergi.', 'Anak2 bermain']).input_ids
    hyps = tok(['saya mau pergi', 'anak-anak main']).input_ids
    width = max(map(len, refs + hyps))
    pad = lambda rows: np.array([r + [-100] * (width - len(r)) for r in rows])
    m = train.make_compute_metrics(tok)(EvalPrediction(predictions=pad(hyps), label_ids=pad(refs)))
    assert m['wer'] == pytest.approx(1 / 5)      # only "bermain" -> "main" is wrong after normalize()
    assert m['empty_refs'] == 0


def fake_root(tmp_path):
    """A fake Drive: whisper-tiny as the base model and a tiny prepared dataset."""
    root = tmp_path / 'BeeRemember'
    shutil.copytree(TINY, root / 'models' / 'whisper-tiny', ignore=shutil.ignore_patterns('.cache'))
    data = root / 'datasets' / 'prepared' / 'v1'
    data.mkdir(parents=True)
    def rows(n, split):
        return [{'audio': {'bytes': tone('MP3') if i % 2 else tone('WAV', rate=16000), 'path': f'{split}{i}.' + ('mp3' if i % 2 else 'wav')},
                 'text': f'kalimat nomor {i}.', 'source': 'cv' if i % 2 else 'fleurs', 'speaker': '', 'duration_s': 0.5,
                 'clip_id': f'{split}{i}'} for i in range(n)]
    pq.write_table(pa.Table.from_pylist(rows(6, 'train'), schema=prepare.SCHEMA), data / 'train-00000.parquet')
    pq.write_table(pa.Table.from_pylist(rows(4, 'valid'), schema=prepare.SCHEMA), data / 'valid-00000.parquet')
    (data / 'prep_record.json').write_text(json.dumps(
        {'date_utc': 'test', 'train': {'files': ['train-00000.parquet']}, 'valid': {'files': ['valid-00000.parquet']}}))
    return root


SMOKE = {'run_name': 'smoke', 'base_model_dir': 'models/whisper-tiny', 'data_version': 'v1', 'language': 'indonesian',
         'task': 'transcribe', 'seed': 42, 'max_steps': 2, 'per_device_train_batch_size': 2,
         'gradient_accumulation_steps': 1, 'learning_rate': 1e-5, 'warmup_steps': 0, 'activation_checkpointing': True,
         'precision': 'auto', 'eval_steps': 1, 'save_steps': 1, 'save_total_limit': 2, 'logging_steps': 1,
         'per_device_eval_batch_size': 2, 'generation_max_length': 20, 'eval_subset_per_source': 1,
         'dataloader_num_workers': 0}


@needs_tiny
def test_smoke_train_then_resume(tmp_path):
    root = fake_root(tmp_path)
    work = str(tmp_path / 'work')
    rec = train.train(dict(SMOKE), str(root), work_dir=work, log=lambda *a: None)
    assert 'zeroshot_wer' in rec['zeroshot']
    assert rec['sessions'][0]['start_step'] == 0 and rec['sessions'][0]['end_step'] == 2
    assert {'final_cv_wer', 'final_fleurs_wer', 'final_all_wer'} <= set(rec['final'])
    assert rec['data']['valid_clips'] == 4
    assert (root / 'models' / 'smoke' / 'model.safetensors').exists()
    assert (root / 'models' / 'smoke' / 'run_record.json').exists()

    # A new session with a higher max_steps must resume from the last checkpoint, not start again.
    rec2 = train.train(dict(SMOKE, max_steps=3), str(root), work_dir=work, log=lambda *a: None)
    s = rec2['sessions'][1]
    assert s['resumed_from'].endswith('checkpoint-2') and s['start_step'] == 2 and s['end_step'] == 3
    assert rec2['zeroshot'] == rec['zeroshot']   # zero-shot eval is done only once
