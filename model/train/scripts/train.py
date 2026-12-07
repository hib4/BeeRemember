"""Fine-tune Whisper on datasets/prepared/<version> (Phase 2). Resumes from the last checkpoint on Drive.

Steps: copy data to local disk -> zero-shot eval (first session only) -> train -> full validation of the best
checkpoint -> save the model to <root>/models/<run_name>. WER/CER always use normalize() from eval/scripts.
Every session updates <root>/checkpoints/<run_name>/run_record.json.

Run:  python train.py --root /content/drive/MyDrive/BeeRemember --config ../configs/whisper-small.json
Test: .venv/bin/python -m pytest model/train/scripts/test_train.py -v
"""
import argparse
import datetime
import glob
import hashlib
import importlib.metadata as md
import io
import json
import os
import platform
import shutil
import time

import jiwer
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor
from transformers.trainer_utils import get_last_checkpoint

# --- local imports (the notebook defines normalize() in an earlier cell instead) ---
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'eval' / 'scripts'))
from normalize import normalize
# --- end local imports ---

SAMPLE_RATE = 16000   # Whisper's input rate. CV mp3 is 48 kHz, FLEURS wav is 16 kHz (prep_record decode check)


# ---------- audio and data ----------

def load_audio(data, path):
    """Decode mp3/wav bytes to mono float32 at 16 kHz."""
    buf = io.BytesIO(data)
    buf.name = path or 'clip.wav'          # soundfile picks the format from the extension
    wav, rate = sf.read(buf, dtype='float32', always_2d=True)
    wav = wav.mean(axis=1)                 # mono
    if rate != SAMPLE_RATE:
        wav = soxr.resample(wav, rate, SAMPLE_RATE)
    return wav.astype(np.float32)


def read_split(data_dir, split):
    """All <split>-*.parquet shards as one Arrow table (memory-mapped, so audio stays on disk until used)."""
    files = sorted(glob.glob(os.path.join(data_dir, f'{split}-*.parquet')))
    if not files:
        raise FileNotFoundError(f'no {split}-*.parquet in {data_dir}')
    return pa.concat_tables([pq.read_table(f, memory_map=True) for f in files])


def pick_rows(table, per_source, seed):
    """A fixed random subset: up to `per_source` rows from each source, chosen with the seed."""
    rng = np.random.default_rng(seed)
    sources = np.array(table.column('source').to_pylist())
    rows = []
    for s in sorted(set(sources)):
        idx = np.flatnonzero(sources == s)
        rows += sorted(rng.choice(idx, size=min(per_source, len(idx)), replace=False).tolist())
    return table.take(rows)


def rows_of_source(table, source):
    sources = np.array(table.column('source').to_pylist())
    return table.take(np.flatnonzero(sources == source).tolist())


class SpeechDataset(torch.utils.data.Dataset):
    """Decodes audio and makes log-mel features on the fly, so no features are stored on disk."""

    def __init__(self, table, processor, max_label_tokens):
        self.table, self.processor = table, processor
        labels = processor.tokenizer(table.column('text').to_pylist()).input_ids
        # Labels longer than the decoder can take are dropped (counted in the run record).
        self.rows = [i for i, ids in enumerate(labels) if len(ids) <= max_label_tokens]
        self.labels = labels
        self.dropped_long_labels = len(labels) - len(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        audio = self.table.column('audio')[r].as_py()
        wav = load_audio(audio['bytes'], audio['path'])
        feats = self.processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE).input_features[0]
        return {'input_features': feats, 'labels': self.labels[r]}


class Collator:
    """Pads features and labels. Label padding becomes -100 (ignored by the loss). The start token is removed
    from labels if the tokenizer added it, because the model adds it again when it shifts labels right."""

    def __init__(self, processor, decoder_start_token_id):
        self.processor, self.start_id = processor, decoder_start_token_id

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{'input_features': f['input_features']} for f in features], return_tensors='pt')
        lab = self.processor.tokenizer.pad([{'input_ids': f['labels']} for f in features], return_tensors='pt')
        labels = lab['input_ids'].masked_fill(lab['attention_mask'].ne(1), -100)
        if (labels[:, 0] == self.start_id).all().item():
            labels = labels[:, 1:]
        batch['labels'] = labels
        return batch


def make_compute_metrics(tokenizer):
    """WER and CER over normalize()d text (eval/normalization.md), corpus level (jiwer)."""

    def compute_metrics(pred):
        pred_ids = np.where(pred.predictions == -100, tokenizer.pad_token_id, pred.predictions)
        label_ids = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        hyps = [normalize(t) for t in tokenizer.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalize(t) for t in tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        return {'wer': jiwer.wer(refs, hyps), 'cer': jiwer.cer(refs, hyps), 'empty_refs': sum(not r for r in refs)}

    return compute_metrics


# ---------- run record ----------

def versions():
    out = {'python': platform.python_version()}
    for pkg in ['torch', 'transformers', 'accelerate', 'pyarrow', 'soundfile', 'soxr', 'jiwer', 'num2words', 'numpy']:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = 'not installed'
    return out


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)'


def precision_flags(choice):
    """'auto': bf16 if the GPU has it in hardware (A100, L4), else fp16 on GPU (T4), fp32 on CPU."""
    if choice == 'auto':
        if not torch.cuda.is_available():
            choice = 'fp32'
        else:
            # including_emulation=False: by default torch also says yes on a T4, where bf16 is only emulated
            # and much slower than fp16.
            choice = 'bf16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16'
    return choice, {'fp16': choice == 'fp16', 'bf16': choice == 'bf16'}


def sha256_file(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=2, default=str)
    os.replace(tmp, path)        # replace in one step, so a cut session never leaves half a file


# ---------- main ----------

def train(config, root, work_dir='/content/train_work', code_sha256=None, log=print):
    """Run (or resume) one training run. Returns the run record.
    code_sha256: {file: SHA-256} of the code used. The notebook passes it (it has no files); as a script it is computed."""
    t0 = time.time()
    started = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M')
    if 'indocsc' in str(root).lower() or 'indocsc' in config['data_version'].lower():
        raise ValueError('refusing to use the ASR-IndoCSC test set for training')
    out_dir = os.path.join(root, 'checkpoints', config['run_name'])
    final_dir = os.path.join(root, 'models', config['run_name'])
    os.makedirs(out_dir, exist_ok=True)
    record_path = os.path.join(out_dir, 'run_record.json')
    record = json.load(open(record_path)) if os.path.exists(record_path) else {'sessions': []}

    # Data: copy from Drive to local disk once per runtime (reading many small rows from Drive is slow).
    src = os.path.join(root, 'datasets', 'prepared', config['data_version'])
    with open(os.path.join(src, 'prep_record.json')) as fh:
        prep = json.load(fh)
    local = os.path.join(work_dir, 'data', config['data_version'])
    for name in prep['train']['files'] + prep['valid']['files']:
        dst = os.path.join(local, name)
        if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(os.path.join(src, name))):
            os.makedirs(local, exist_ok=True)
            log(f'[train] copying {name} to local disk')
            shutil.copy2(os.path.join(src, name), dst)

    base = os.path.join(root, config['base_model_dir'])
    processor = WhisperProcessor.from_pretrained(base, language=config['language'], task=config['task'])
    model = WhisperForConditionalGeneration.from_pretrained(base)
    model.generation_config.language = config['language']   # set language/task here; forced_decoder_ids is deprecated
    model.generation_config.task = config['task']
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False                           # not useful with activation checkpointing
    max_label_tokens = model.config.max_target_positions     # 448 for Whisper

    train_table = read_split(local, 'train')
    valid_table = read_split(local, 'valid')
    train_ds = SpeechDataset(train_table, processor, max_label_tokens)
    eval_ds = SpeechDataset(pick_rows(valid_table, config['eval_subset_per_source'], config['seed']),
                            processor, max_label_tokens)

    precision, flags = precision_flags(config['precision'])
    args = Seq2SeqTrainingArguments(
        output_dir=out_dir, seed=config['seed'], data_seed=config['seed'],
        max_steps=config['max_steps'], per_device_train_batch_size=config['per_device_train_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'], learning_rate=config['learning_rate'],
        warmup_steps=config['warmup_steps'], activation_checkpointing=config['activation_checkpointing'], **flags,
        eval_strategy='steps', eval_steps=config['eval_steps'], save_strategy='steps', save_steps=config['save_steps'],
        save_total_limit=config['save_total_limit'], load_best_model_at_end=True, metric_for_best_model='wer',
        greater_is_better=False, logging_steps=config['logging_steps'], logging_first_step=True,
        per_device_eval_batch_size=config['per_device_eval_batch_size'], predict_with_generate=True,
        generation_max_length=config['generation_max_length'], dataloader_num_workers=config['dataloader_num_workers'],
        label_names=['labels'], report_to='none',
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=processor,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(processor.tokenizer),
    )

    last = get_last_checkpoint(out_dir) if os.path.isdir(out_dir) else None
    start_step = int(last.rsplit('-', 1)[1]) if last else 0
    session = {'started_utc': started, 'gpu': gpu_name(), 'precision': precision, 'resumed_from': last,
               'start_step': start_step, 'versions': versions()}
    if 'zeroshot' not in record:
        log('[train] zero-shot evaluation of the base model on the eval subset')
        record['zeroshot'] = trainer.evaluate(metric_key_prefix='zeroshot')
        write_json(record_path, record)

    log(f'[train] training from step {start_step} to {config["max_steps"]} ({precision}, {gpu_name()})')
    trainer.train(resume_from_checkpoint=last)

    # load_best_model_at_end: the model now holds the best checkpoint. Evaluate it on all of valid, per source.
    log('[train] full validation of the best checkpoint')
    full = {s: SpeechDataset(rows_of_source(valid_table, s), processor, max_label_tokens)
            for s in sorted(set(valid_table.column('source').to_pylist()))}
    full['all'] = SpeechDataset(valid_table, processor, max_label_tokens)
    final_metrics = trainer.evaluate(eval_dataset=full, metric_key_prefix='final')

    trainer.save_model(final_dir)           # model + generation config, safetensors
    processor.save_pretrained(final_dir)

    session.update(ended_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
                   seconds=round(time.time() - t0), end_step=trainer.state.global_step)
    record.update(
        run_name=config['run_name'], config=config,
        data={'version': config['data_version'], 'prep_date_utc': prep['date_utc'], 'prep_code': prep.get('code_sha256'),
              'train_clips_used': len(train_ds), 'train_dropped_long_labels': train_ds.dropped_long_labels,
              'eval_subset_clips': len(eval_ds), 'valid_clips': len(full['all'])},
        code_sha256=code_sha256 or {'train.py': sha256_file(__file__),
                                    'normalize.py': sha256_file(normalize.__code__.co_filename)},
        best_checkpoint=trainer.state.best_model_checkpoint, best_eval_wer=trainer.state.best_metric,
        final=final_metrics, final_model_dir=final_dir, log_history=trainer.state.log_history,
    )
    record['sessions'].append(session)
    write_json(record_path, record)
    shutil.copy2(record_path, os.path.join(final_dir, 'run_record.json'))
    log(f'[train] done. Model: {final_dir}. Record: {record_path}')
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--work-dir', default='/content/train_work')
    args = ap.parse_args(argv)
    with open(args.config) as fh:
        config = json.load(fh)
    train(config, args.root, args.work_dir)


if __name__ == '__main__':
    main()
