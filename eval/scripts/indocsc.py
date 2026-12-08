"""Read the ASR-IndoCSC test set into a segment list (Phase 4, step 1). Evaluation only: never train on it.

Input: the MagicHub zip on Drive (datasets/indocsc/, checked by notebooks/01_setup.ipynb cell 9c). Inside: WAV/<stem>.wav
(one speaker per file, 16 kHz mono) and TXT/<stem>.txt with one segment per line:
    [start,end]<TAB>speaker<TAB>gender<TAB>text        (times in seconds)

Output, on Drive only (the transcripts must never go into git or the report, see docs/decisions.md):
    <root>/eval/indocsc_v1/manifest.json         one entry per segment, with its reference text
    <root>/eval/indocsc_v1/testset_record.json   counts and statistics only, no transcript text (written last)

Run:  python indocsc.py --root /content/drive/MyDrive/BeeRemember
Test: .venv/bin/python -m pytest eval/scripts/test_indocsc.py -v
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import time
import wave
import zipfile
from importlib.metadata import version as pkg_version

# --- local imports (the notebook defines these in earlier cells instead) ---
from normalize import normalize
# --- end local imports ---

# SHA-256 of Indonesian_Conversational_Speech_Corpus.zip, recorded in docs/decisions.md (cell 9c, 2026-12-06).
EXPECTED_SHA256 = 'eea4e68ed3200c3d28c875844cf6adf41b6477c3a49834487fcb6a889eb25013'

# "[12.345,15.678]<TAB>speaker<TAB>gender<TAB>text". Spaces around the numbers are allowed; the text may be empty.
LINE_RE = re.compile(r'^\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]\s*\t([^\t]*)\t([^\t]*)(?:\t(.*))?$')

# Markup in the text: [...], <...>, {...}, (...).
TAG_RE = re.compile(r'\[[^\]]*\]|<[^>]*>|\{[^}]*\}|\([^)]*\)')
# A tag whose name is printed in the record: short, upper case or symbols only (e.g. [LAUGHTER], [*], <NOISE>).
# Anything else (it could contain spoken words) is only counted, under its bracket type, e.g. "(...)".
NAMED_TAG_RE = re.compile(r'^.[A-Z_*#+\-/=~ ]{0,20}.$')

DURATION_BUCKETS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 30), (30, float('inf'))]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def find_zip(icsc_dir):
    archives = sorted(glob.glob(os.path.join(icsc_dir, '*.zip')))
    if len(archives) != 1:
        raise RuntimeError(f'expected exactly 1 .zip in {icsc_dir}, found {len(archives)}')
    return archives[0]


def conversation_of(stem):
    """'GroupID_ConversationID_0_SpeakerID' -> 'GroupID_ConversationID_0' (both speakers of a conversation)."""
    parts = stem.split('_')
    return '_'.join(parts[:-1]) if len(parts) > 1 else stem


def parse_transcript(text, stem):
    """Segments of one TXT file, and the line numbers (1-based) that do not match the format."""
    segments, unparsed = [], []
    for no, line in enumerate(text.splitlines(), start=1):
        line = line.lstrip('﻿').rstrip('\r')
        if not line.strip():
            continue
        m = LINE_RE.match(line)
        if not m:
            unparsed.append(no)
            continue
        start, end, speaker, gender, words = m.groups()
        segments.append({'clip_id': f'{stem}_{no:04d}', 'stem': stem, 'conversation': conversation_of(stem),
                         'line': no, 'start': float(start), 'end': float(end), 'speaker': speaker.strip(),
                         'gender': gender.strip(), 'text': (words or '').strip()})
    return segments, unparsed


def read_zip(zip_path):
    """All segments, the WAV member and duration per stem, and the unparsed line numbers per stem."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        wavs = {os.path.splitext(os.path.basename(n))[0]: n for n in names if n.lower().endswith('.wav')}
        txts = {os.path.splitext(os.path.basename(n))[0]: n for n in names if n.lower().endswith('.txt')}
        missing = sorted(set(wavs) - set(txts))
        if missing:
            raise RuntimeError(f'{len(missing)} wav file(s) have no transcript: {missing[:5]}')
        files, segments = {}, []
        for stem in sorted(wavs):
            with zf.open(wavs[stem]) as fh, wave.open(fh) as w:
                fmt = (w.getframerate(), w.getnchannels(), 8 * w.getsampwidth())
                seconds = w.getnframes() / w.getframerate()
            segs, unparsed = parse_transcript(zf.read(txts[stem]).decode('utf-8'), stem)
            files[stem] = {'wav': wavs[stem], 'seconds': seconds, 'format': fmt, 'unparsed_lines': unparsed}
            segments += segs
    return segments, files


def tag_names(text):
    """Markup found in one text: named tags as they are written, other markup as its bracket type."""
    out = []
    for t in TAG_RE.findall(text):
        out.append(t if NAMED_TAG_RE.match(t) else t[0] + '...' + t[-1])
    return out


def other_symbols(text):
    """Characters that are not letters, digits or spaces, after removing markup (e.g. '-', ',', '?')."""
    return [c for c in TAG_RE.sub(' ', text) if not (c.isalpha() or c.isdigit() or c.isspace())]


def statistics_of(segments, files):
    """Everything the record says about the test set. Numbers, IDs and tag names only: no transcript text."""
    dur = [s['end'] - s['start'] for s in segments]
    per = lambda key: {k: {'segments': len(v), 'hours': round(sum(v) / 3600, 3)} for k, v in sorted(
        _group([(s[key], s['end'] - s['start']) for s in segments]).items())}
    buckets = {f'{lo}-{hi} s' if hi != float('inf') else f'>{lo} s':
               sum(lo <= d < hi for d in dur) for lo, hi in DURATION_BUCKETS}
    per_file = {}
    for stem, f in files.items():
        segs = sorted((s for s in segments if s['stem'] == stem), key=lambda s: s['start'])
        per_file[stem] = {
            'wav_minutes': round(f['seconds'] / 60, 2), 'format_hz_ch_bits': list(f['format']),
            'segments': len(segs), 'speech_minutes': round(sum(s['end'] - s['start'] for s in segs) / 60, 2),
            'speaker_ids': dict(collections.Counter(s['speaker'] for s in segs)),
            'unparsed_lines': f['unparsed_lines'],
            'overlapping_segments': sum(b['start'] < a['end'] for a, b in zip(segs, segs[1:])),
            'end_after_wav_end': sum(s['end'] > f['seconds'] + 0.05 for s in segs),
            'zero_or_negative_length': sum(s['end'] <= s['start'] for s in segs)}
    return {
        'segments': len(segments), 'wav_files': len(files),
        'wav_hours': round(sum(f['seconds'] for f in files.values()) / 3600, 3),
        'speech_hours': round(sum(dur) / 3600, 3),
        'duration_s': {'min': round(min(dur), 2), 'median': round(statistics.median(dur), 2),
                       'p90': round(sorted(dur)[int(0.9 * (len(dur) - 1))], 2), 'max': round(max(dur), 2),
                       'buckets': buckets} if dur else {},
        'per_speaker': per('speaker'), 'per_conversation': per('conversation'),
        'genders': dict(collections.Counter(s['gender'] for s in segments)),
        'empty_text': sum(not s['text'] for s in segments),
        'empty_after_normalize': sum(not normalize(s['text']) for s in segments),
        'tags': dict(collections.Counter(t for s in segments for t in tag_names(s['text'])).most_common()),
        'segments_with_tags': sum(bool(TAG_RE.search(s['text'])) for s in segments),
        'other_symbols': dict(collections.Counter(c for s in segments for c in other_symbols(s['text'])).most_common()),
        'segments_with_digits': sum(any(c.isdigit() for c in s['text']) for s in segments),
        'unparsed_lines': sum(len(f['unparsed_lines']) for f in files.values()),
        'per_file': per_file}


def _group(pairs):
    out = collections.defaultdict(list)
    for k, v in pairs:
        out[k].append(v)
    return out


def tool_versions():
    return {'python': platform.python_version(), **{p: pkg_version(p) for p in ['num2words', 'jiwer']}}


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def prepare_testset(root, out_name='indocsc_v1', expected_sha256=EXPECTED_SHA256, force=False, code_sha256=None,
                    log=print):
    """Write the manifest and the record to <root>/eval/<out_name>/. Skips if the record already exists."""
    t0 = time.time()
    out_dir = os.path.join(root, 'eval', out_name)
    record_path = os.path.join(out_dir, 'testset_record.json')
    if os.path.exists(record_path) and not force:
        log(f'[testset] {out_dir} is already complete (testset_record.json exists); nothing to do.')
        with open(record_path) as fh:
            return json.load(fh)

    zip_path = find_zip(os.path.join(root, 'datasets', 'indocsc'))
    log(f'[testset] checking SHA-256 of {os.path.basename(zip_path)}')
    sha = sha256_file(zip_path)
    if sha != expected_sha256:
        raise RuntimeError(f'{zip_path} has SHA-256 {sha}, expected {expected_sha256} (docs/decisions.md)')

    segments, files = read_zip(zip_path)
    log(f'[testset] {len(files)} wav files, {len(segments)} segments')
    stats = statistics_of(segments, files)
    record = {
        'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
        'use': 'evaluation only, never training',
        'archive': os.path.basename(zip_path), 'bytes': os.path.getsize(zip_path), 'sha256': sha,
        'manifest': os.path.join('eval', out_name, 'manifest.json'),
        'clip_id': '<wav stem>_<line number in its TXT, 4 digits>',
        **stats, 'versions': tool_versions(), 'code_sha256': code_sha256, 'seconds_taken': round(time.time() - t0)}

    # A '.partial' folder is ours, so it is safe to replace. The record is written last.
    partial = out_dir + '.partial'
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    manifest = [{**{k: s[k] for k in ['clip_id', 'stem', 'conversation', 'line', 'start', 'end', 'speaker',
                                      'gender', 'text']}, 'wav': files[s['stem']]['wav']} for s in segments]
    write_json(os.path.join(partial, 'manifest.json'), manifest)
    write_json(os.path.join(partial, 'testset_record.json'), record)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)              # only reached with force=True
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    os.rename(partial, out_dir)
    log(f'[testset] wrote {out_dir}')
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--root', required=True)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    prepare_testset(args.root, force=args.force)
