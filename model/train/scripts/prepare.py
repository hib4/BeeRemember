"""Build the Phase 2 train/valid data from Common Voice and FLEURS (see docs/decisions.md).

train = CV validated minus CV dev speakers, + FLEURS train
valid = CV dev + FLEURS validation
Dropped from train: sentences that are in valid. Dropped everywhere: clips > 30 s, empty text.
ASR-IndoCSC is never read.

Output: <root>/datasets/prepared/<version>/{train,valid}-NNNNN.parquet + prep_record.json (written last).
Run:    python prepare.py --root /content/drive/MyDrive/BeeRemember
Test:   .venv/bin/python -m pytest model/train/scripts/test_prepare.py -v
"""
import argparse
import collections
import csv
import datetime
import glob
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import wave
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MAX_SECONDS = 30.0      # Whisper's input window
SHARD_ROWS = 2000       # rows per output Parquet file (CV mp3s are small, so files stay around 50-100 MB)
DECODE_CHECK_ROWS = 20  # per source and split: decode this many clips with soundfile as a sanity check

# The same layout as the Hugging Face `datasets` Audio feature ({bytes, path}), so Step 3 can load it directly.
SCHEMA = pa.schema([
    ('audio', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
    ('text', pa.string()),
    ('source', pa.string()),      # 'cv' or 'fleurs'
    ('speaker', pa.string()),     # hash of the CV client_id; '' for FLEURS (it has no speaker id)
    ('duration_s', pa.float64()),
    ('clip_id', pa.string()),
])

csv.field_size_limit(sys.maxsize)   # some Common Voice TSV fields are long


# ---------- small helpers ----------

def guard_not_test_set(path):
    """Stop if a path points into the ASR-IndoCSC test set. It must never become training data."""
    if 'indocsc' in str(path).lower():
        raise ValueError(f'refusing to read the ASR-IndoCSC test set: {path}')


def clean_text(text):
    """Training text is the original sentence; only whitespace is tidied (Whisper learns cased, punctuated text)."""
    return ' '.join((text or '').split())


def sentence_key(text):
    """Key used to find the same sentence in train and valid: whitespace tidied, case ignored."""
    return clean_text(text).casefold()


def speaker_hash(client_id):
    """Common Voice terms forbid identifying speakers, so the raw client_id is not copied; a short hash is enough
    to keep train and valid speakers apart."""
    return hashlib.sha256(('cv:' + client_id).encode('utf-8')).hexdigest()[:16]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def wav_duration(data):
    """Duration in seconds read from a WAV header, or None if the bytes are not a readable WAV."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError):
        return None


def find_one(pattern):
    found = sorted(glob.glob(pattern, recursive=True))
    if len(found) != 1:
        raise RuntimeError(f'expected exactly 1 file for {pattern}, found {len(found)}: {found}')
    guard_not_test_set(found[0])
    return found[0]


# ---------- Common Voice ----------

def read_cv_tables(tar_path):
    """Pass 1 over the archive: read validated, dev and clip_durations TSVs, and list the mp3 names.
    Streaming mode ('r|gz') reads the file once; nothing is extracted to disk."""
    guard_not_test_set(tar_path)
    tables, mp3s = {}, set()
    with tarfile.open(tar_path, mode='r|gz') as tar:
        for m in tar:
            if m.name.startswith('/') or '..' in m.name.split('/') or m.issym() or m.islnk():
                raise RuntimeError(f'unsafe archive member: {m.name}')
            if not m.isfile():
                continue
            stem, ext = os.path.splitext(os.path.basename(m.name))
            if ext == '.mp3':
                mp3s.add(os.path.basename(m.name))
            elif ext == '.tsv' and stem in ('validated', 'dev', 'clip_durations'):
                data = tar.extractfile(m).read().decode('utf-8')
                # QUOTE_NONE: the TSVs are not quoted, and sentences may contain quote marks.
                tables[stem] = list(csv.DictReader(io.StringIO(data), delimiter='\t', quoting=csv.QUOTE_NONE))
    missing = [t for t in ('validated', 'dev', 'clip_durations') if t not in tables]
    if missing:
        raise RuntimeError(f'TSV files not found in the archive: {missing}')
    rows = tables['clip_durations']
    dur_col = next(c for c in rows[0] if 'duration' in c.lower())
    clip_col = next(c for c in rows[0] if c.lower() in ('clip', 'path'))
    dur_ms = {r[clip_col]: int(r[dur_col]) for r in rows}
    return tables['validated'], tables['dev'], dur_ms, mp3s


def _cv_row(r, dur_ms):
    return {'clip': r['path'], 'text': clean_text(r['sentence']), 'speaker': speaker_hash(r['client_id']),
            'duration_s': dur_ms[r['path']] / 1000}


def _basic_drop_reason(r, dur_ms, mp3s):
    """Reasons that apply to any CV clip. Returns None if the clip is usable."""
    if r['path'] not in mp3s:
        return 'missing_mp3'
    if r['path'] not in dur_ms:
        return 'missing_duration'
    if not clean_text(r['sentence']):
        return 'empty_text'
    if dur_ms[r['path']] / 1000 > MAX_SECONDS:
        return 'longer_than_30s'
    return None


def select_cv(validated, dev, dur_ms, mp3s):
    """Returns (train_rows, valid_rows, dropped). dropped counts the first reason each clip was removed."""
    dropped = {'train': collections.Counter(), 'valid': collections.Counter()}
    valid = []
    for r in dev:
        reason = _basic_drop_reason(r, dur_ms, mp3s)
        if reason:
            dropped['valid'][reason] += 1
        else:
            valid.append(_cv_row(r, dur_ms))
    dev_speakers = {r['client_id'] for r in dev}
    train = []
    for r in validated:
        reason = 'dev_speaker' if r['client_id'] in dev_speakers else _basic_drop_reason(r, dur_ms, mp3s)
        if reason:
            dropped['train'][reason] += 1
        else:
            train.append(_cv_row(r, dur_ms))
    return train, valid, dropped


def iter_cv_audio(tar_path, wanted):
    """Pass 2 over the archive: yield (mp3 name, bytes) for the clips in `wanted`."""
    with tarfile.open(tar_path, mode='r|gz') as tar:
        for m in tar:
            name = os.path.basename(m.name)
            if m.isfile() and name in wanted:
                yield name, tar.extractfile(m).read()


# ---------- FLEURS ----------

FLEURS_TEXT_COLUMN = 'raw_transcription'   # cased and punctuated, like Common Voice sentences


def fleurs_columns(path):
    names = pq.ParquetFile(path).schema_arrow.names
    needed = ['audio', FLEURS_TEXT_COLUMN]
    if any(c not in names for c in needed):
        raise RuntimeError(f'{path}: expected columns {needed}, found {names}')
    return names


def iter_fleurs(path):
    """Yield one dict per FLEURS row: audio bytes, original path, text, duration, id. Read in batches to save memory."""
    guard_not_test_set(path)
    names = fleurs_columns(path)
    cols = [c for c in ['id', 'num_samples', 'audio', FLEURS_TEXT_COLUMN] if c in names]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=cols):
        for i, row in enumerate(batch.to_pylist()):
            audio = row['audio'] or {}
            data = audio.get('bytes') or b''
            dur = wav_duration(data)
            if dur is None and row.get('num_samples'):
                dur = row['num_samples'] / 16000     # FLEURS audio is 16 kHz
            yield {'bytes': data, 'path': audio.get('path') or '', 'text': clean_text(row[FLEURS_TEXT_COLUMN]),
                   'duration_s': dur, 'clip_id': f'fleurs:{row.get("id", "")}:{audio.get("path") or i}'}


def fleurs_drop_reason(row):
    if not row['bytes']:
        return 'missing_audio'
    if row['duration_s'] is None:
        return 'unknown_duration'
    if not row['text']:
        return 'empty_text'
    if row['duration_s'] > MAX_SECONDS:
        return 'longer_than_30s'
    return None


# ---------- output ----------

class ShardWriter:
    """Collects rows and writes them as <prefix>-00000.parquet, <prefix>-00001.parquet, ... Also keeps the counts."""

    def __init__(self, out_dir, prefix):
        self.out_dir, self.prefix = out_dir, prefix
        self.buffer, self.files = [], []
        self.stats = collections.defaultdict(lambda: {'clips': 0, 'seconds': 0.0, 'speakers': set()})
        self.samples = collections.defaultdict(list)    # source -> first audio rows, for the decode check

    def add(self, audio_bytes, audio_path, text, source, speaker, duration_s, clip_id):
        self.buffer.append({'audio': {'bytes': audio_bytes, 'path': audio_path}, 'text': text, 'source': source,
                            'speaker': speaker, 'duration_s': duration_s, 'clip_id': clip_id})
        st = self.stats[source]
        st['clips'] += 1
        st['seconds'] += duration_s
        if speaker:
            st['speakers'].add(speaker)
        if len(self.samples[source]) < DECODE_CHECK_ROWS:
            self.samples[source].append((audio_path, audio_bytes))
        if len(self.buffer) >= SHARD_ROWS:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        name = f'{self.prefix}-{len(self.files):05d}.parquet'
        pq.write_table(pa.Table.from_pylist(self.buffer, schema=SCHEMA), os.path.join(self.out_dir, name))
        self.files.append(name)
        self.buffer = []

    def summary(self):
        out = {}
        for source, st in sorted(self.stats.items()):
            out[source] = {'clips': st['clips'], 'hours': round(st['seconds'] / 3600, 2),
                           'speakers': len(st['speakers']) if source == 'cv' else 'not available'}
        return out


def decode_check(samples):
    """Decode a few clips with soundfile (the decoder Step 3 will use). Reports sample rates and failures."""
    try:
        import soundfile as sf
    except ImportError:
        return {'status': 'not run: soundfile is not installed'}
    result = {}
    for source, items in samples.items():
        rates, channels, failures = collections.Counter(), collections.Counter(), []
        for path, data in items:
            buf = io.BytesIO(data)
            buf.name = path or 'clip.wav'    # soundfile uses the extension to pick the format
            try:
                with sf.SoundFile(buf) as f:
                    rates[f.samplerate] += 1
                    channels[f.channels] += 1
                    f.read(frames=1600)
            except Exception as e:  # report every kind of decode failure, do not stop the prep
                failures.append(f'{path}: {type(e).__name__}: {e}')
        result[source] = {'checked': len(items), 'sample_rates': dict(rates), 'channels': dict(channels),
                          'failures': failures}
    return result


def versions():
    out = {'python': platform.python_version(), 'pyarrow': pa.__version__}
    try:
        import soundfile
        out['soundfile'] = soundfile.__version__
    except ImportError:
        out['soundfile'] = 'not installed'
    return out


# ---------- main ----------

def prepare(root, version='v1', work_dir=None, force=False, log=print, code_sha256=None):
    """Build datasets/prepared/<version>/ under root. Returns the record dict (or the existing one).
    code_sha256: SHA-256 of prepare.py. The notebook passes it (it has no __file__); as a script it is computed."""
    guard_not_test_set(root)
    t_start = time.time()
    final_dir = os.path.join(root, 'datasets', 'prepared', version)
    record_path = os.path.join(final_dir, 'prep_record.json')
    if os.path.exists(record_path) and not force:
        log(f'[prep] {final_dir} is already complete (prep_record.json exists); nothing to do. Use --force to rebuild.')
        with open(record_path) as fh:
            return json.load(fh)
    if os.path.exists(final_dir) and not force:
        raise RuntimeError(f'{final_dir} exists but has no prep_record.json (an unfinished run?). '
                           'Look at it, then rerun with --force to rebuild it.')

    # Write locally first (fast disk), then copy to Drive. The record is written last.
    work_dir = work_dir or os.path.join('/content', 'prep_work', version)
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir)

    cv_tar = find_one(os.path.join(root, 'datasets', 'common_voice_id', '*.tar.gz'))
    fl_train = find_one(os.path.join(root, 'datasets', 'fleurs_id', '**', 'train-*.parquet'))
    fl_valid = find_one(os.path.join(root, 'datasets', 'fleurs_id', '**', 'validation-*.parquet'))
    inputs = {}
    for label, path in [('common_voice', cv_tar), ('fleurs_train', fl_train), ('fleurs_validation', fl_valid)]:
        log(f'[prep] hashing {os.path.basename(path)} ...')
        inputs[label] = {'file': os.path.relpath(path, root), 'bytes': os.path.getsize(path), 'sha256': sha256_file(path)}

    log('[prep] Common Voice pass 1: reading the TSV files')
    validated, dev, dur_ms, mp3s = read_cv_tables(cv_tar)
    cv_train, cv_valid, dropped = select_cv(validated, dev, dur_ms, mp3s)
    dropped['fleurs_train'] = collections.Counter()
    dropped['fleurs_valid'] = collections.Counter()

    log('[prep] FLEURS validation: reading')
    fl_valid_rows = []
    for row in iter_fleurs(fl_valid):
        reason = fleurs_drop_reason(row)
        if reason:
            dropped['fleurs_valid'][reason] += 1
        else:
            fl_valid_rows.append(row)

    # Drop train clips whose sentence is also in valid (from either source).
    valid_keys = {sentence_key(r['text']) for r in cv_valid} | {sentence_key(r['text']) for r in fl_valid_rows}
    kept = []
    for r in cv_train:
        if sentence_key(r['text']) in valid_keys:
            dropped['train']['sentence_in_valid'] += 1
        else:
            kept.append(r)
    cv_train = kept

    train_w = ShardWriter(work_dir, 'train')
    valid_w = ShardWriter(work_dir, 'valid')

    log(f'[prep] Common Voice pass 2: copying {len(cv_train):,} train and {len(cv_valid):,} valid mp3 files')
    train_by_clip = {r['clip']: r for r in cv_train}
    valid_by_clip = {r['clip']: r for r in cv_valid}
    for name, data in iter_cv_audio(cv_tar, set(train_by_clip) | set(valid_by_clip)):
        for by_clip, writer in ((train_by_clip, train_w), (valid_by_clip, valid_w)):
            r = by_clip.get(name)
            if r:
                writer.add(data, name, r['text'], 'cv', r['speaker'], r['duration_s'], f'cv:{name}')

    for r in fl_valid_rows:
        valid_w.add(r['bytes'], r['path'], r['text'], 'fleurs', '', r['duration_s'], r['clip_id'])

    log('[prep] FLEURS train: reading and filtering')
    for row in iter_fleurs(fl_train):
        reason = fleurs_drop_reason(row)
        if not reason and sentence_key(row['text']) in valid_keys:
            reason = 'sentence_in_valid'
        if reason:
            dropped['fleurs_train'][reason] += 1
        else:
            train_w.add(row['bytes'], row['path'], row['text'], 'fleurs', '', row['duration_s'], row['clip_id'])

    train_w.flush()
    valid_w.flush()

    # Checks that must hold by construction. If one fails, the data is not used.
    cv_train_spk = train_w.stats['cv']['speakers']
    cv_valid_spk = valid_w.stats['cv']['speakers']
    checks = {'cv_speakers_in_train_and_valid': len(cv_train_spk & cv_valid_spk),
              'cv_train_rows_with_audio': train_w.stats['cv']['clips'], 'cv_train_rows_selected': len(cv_train),
              'cv_valid_rows_with_audio': valid_w.stats['cv']['clips'], 'cv_valid_rows_selected': len(cv_valid)}
    if checks['cv_speakers_in_train_and_valid'] != 0:
        raise RuntimeError(f'speaker overlap between train and valid: {checks}')
    if (checks['cv_train_rows_with_audio'] != checks['cv_train_rows_selected']
            or checks['cv_valid_rows_with_audio'] != checks['cv_valid_rows_selected']):
        raise RuntimeError(f'some selected clips were not found in the archive: {checks}')

    record = {
        'version': version,
        'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
        'rules': {'train': 'CV validated minus CV dev speakers, plus FLEURS train; minus any sentence in valid',
                  'valid': 'CV dev plus FLEURS validation',
                  'max_seconds': MAX_SECONDS, 'fleurs_text_column': FLEURS_TEXT_COLUMN,
                  'text': 'original sentence, whitespace tidied only'},
        'inputs': inputs,
        'train': {'files': train_w.files, 'by_source': train_w.summary()},
        'valid': {'files': valid_w.files, 'by_source': valid_w.summary()},
        'dropped': {k: dict(v) for k, v in dropped.items()},
        'checks': checks,
        'decode_check': {'train': decode_check(train_w.samples), 'valid': decode_check(valid_w.samples)},
        'code_sha256': {'prepare.py': code_sha256 or sha256_file(__file__)},
        'versions': versions(),
        'seconds_taken': round(time.time() - t_start),
    }

    # Copy to Drive: data files first, the record last. A '.partial' folder is ours, so it is safe to replace.
    partial = final_dir + '.partial'
    if os.path.exists(partial):
        shutil.rmtree(partial)
    log(f'[prep] copying {len(train_w.files) + len(valid_w.files)} files to {final_dir}')
    shutil.copytree(work_dir, partial)
    with open(os.path.join(partial, 'prep_record.json'), 'w') as fh:
        json.dump(record, fh, indent=2)
    if os.path.exists(final_dir):      # only reached with force=True
        shutil.rmtree(final_dir)
    os.rename(partial, final_dir)
    shutil.rmtree(work_dir)
    log(f'[prep] done in {record["seconds_taken"]} s; record: {record_path}')
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True, help='Drive folder, e.g. /content/drive/MyDrive/BeeRemember')
    ap.add_argument('--version', default='v1', help='output folder name under datasets/prepared/')
    ap.add_argument('--work-dir', default=None, help='local scratch folder (default /content/prep_work/<version>)')
    ap.add_argument('--force', action='store_true', help='rebuild even if the output already exists')
    args = ap.parse_args(argv)
    record = prepare(args.root, args.version, args.work_dir, args.force)
    print(json.dumps({k: record[k] for k in ('train', 'valid', 'dropped', 'checks')}, indent=2))


if __name__ == '__main__':
    main()
