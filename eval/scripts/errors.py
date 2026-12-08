"""Error table and error patterns of the Phase 4 runs (Phase 4, step 4).

For every run in eval/configs/indocsc_v1.json, each scored segment is aligned word by word (normalize() + jiwer,
the same as wer.py). Neighbouring errors form one *error region*: a stretch of reference words and output words
between two correctly recognized words. Each region gets the first pattern below that fits:

  no_output   the model wrote nothing for the whole segment
  loop        the output repeats a word or a two-word phrase 4+ times in a row, and the region has insertions
  spacing     a word split or joined: the region is the same text without spaces and hyphens, or two neighbouring
              words on one side, joined, are a word on the other side
  near_miss   same number of words, and the text differs by at most 1 character per 4 (spelling variants)
  cross_talk  only inserted words, and every one of them is said by the other speaker within 0.5 s of the segment
              (each speaker has their own WAV, so the partner's voice can leak into the recording)
  oov         the region has a reference word that never occurs in the training text (CV + FLEURS train);
              informal, Javanese and rare words land here
  other       none of the above

Besides the patterns, WER is split by segment duration, by whether the segment overlaps the other speaker in time,
and reference words are split into ones seen in training and ones never seen (how often each kind is missed).

Outputs:
  Drive  <root>/eval/indocsc_v1/errors/<run>.csv   the error table: reference, output, error type, pattern
                                                    (quotes the test set: Drive only, never git)
  Drive  <root>/eval/indocsc_v1/errors/record.json counts only, plus code SHA-256, vocabulary size, date
  return value: one row of counts per run (no text), printed by notebook 04c for eval/results/

Local:  .venv/bin/python eval/scripts/errors.py notebooks/04c_errors.ipynb eval/results/2026-12-08_indocsc_v1_errors.csv
Test:   .venv/bin/python -m pytest eval/scripts/test_errors.py -v
"""
import csv
import datetime
import glob
import json
import os

import jiwer
import pyarrow.parquet as pq

# --- local imports (the notebook defines these in earlier cells instead) ---
from normalize import normalize
# --- end local imports ---

PATTERNS = ['no_output', 'loop', 'spacing', 'near_miss', 'cross_talk', 'oov', 'other']
DURATION_BUCKETS = [(0, 1, '<1 s'), (1, 2, '1-2 s'), (2, 5, '2-5 s'), (5, 1e9, '>=5 s')]
CROSS_TALK_MARGIN_S = 0.5
LOOP_REPEATS = 4


def edit_distance(a, b):
    """Levenshtein distance between two strings (characters)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def has_loop(words, repeats=LOOP_REPEATS):
    """True if a word or a two-word phrase is repeated `repeats` times in a row."""
    for n in (1, 2):
        for i in range(len(words) - n * repeats + 1):
            unit = words[i:i + n]
            if all(words[i + k * n:i + (k + 1) * n] == unit for k in range(1, repeats)):
                return True
    return False


def is_spacing(ref, hyp):
    """A word split or joined, e.g. 'ke mana' / 'kemana' or 'anak anak' / 'anak-anak'."""
    if not ref or not hyp:
        return False
    if ''.join(ref).replace('-', '') == ''.join(hyp).replace('-', ''):
        return True
    joined = lambda ws: {(a + b).replace('-', '') for a, b in zip(ws, ws[1:])}
    plain = lambda ws: {w.replace('-', '') for w in ws}
    return bool(joined(ref) & plain(hyp)) or bool(joined(hyp) & plain(ref))


def is_near_miss(ref, hyp):
    if not ref or len(ref) != len(hyp):
        return False
    r, h = ' '.join(ref), ' '.join(hyp)
    return edit_distance(r, h) <= max(1, len(r) // 4)


def regions(ref_words, hyp_words):
    """Error regions of one segment: (ref words, hyp words, S, D, I), plus a hit flag per reference word."""
    chunks = jiwer.process_words(' '.join(ref_words), ' '.join(hyp_words)).alignments[0]
    out, hit, cur = [], [False] * len(ref_words), None
    for c in chunks:
        if c.type == 'equal':
            for i in range(c.ref_start_idx, c.ref_end_idx):
                hit[i] = True
            if cur:
                out.append(cur)
            cur = None
            continue
        if cur is None:
            cur = {'r0': c.ref_start_idx, 'h0': c.hyp_start_idx, 'S': 0, 'D': 0, 'I': 0}
        cur['r1'], cur['h1'] = c.ref_end_idx, c.hyp_end_idx
        key = {'substitute': 'S', 'delete': 'D', 'insert': 'I'}[c.type]
        cur[key] += (c.hyp_end_idx - c.hyp_start_idx) if c.type == 'insert' else (c.ref_end_idx - c.ref_start_idx)
    if cur:
        out.append(cur)
    return [(ref_words[g['r0']:g['r1']], hyp_words[g['h0']:g['h1']], g['S'], g['D'], g['I']) for g in out], hit


def pattern_of(ref, hyp, ins, whole_hyp, partner_words, vocab):
    """The first pattern of PATTERNS that fits an error region (see the module docstring)."""
    if not whole_hyp:
        return 'no_output'
    if ins and has_loop(whole_hyp):
        return 'loop'
    if is_spacing(ref, hyp):
        return 'spacing'
    if is_near_miss(ref, hyp):
        return 'near_miss'
    if not ref and hyp and all(w in partner_words for w in hyp):
        return 'cross_talk'
    if any(w not in vocab for w in ref):
        return 'oov'
    return 'other'


def training_vocabulary(root, pattern='datasets/prepared/v1/train-*.parquet'):
    """Every normalized word of the Phase 2 training text (text column only; no audio is read)."""
    files = sorted(glob.glob(os.path.join(root, pattern)))
    if not files:
        raise FileNotFoundError(f'no training files at {os.path.join(root, pattern)}')
    vocab, sentences = set(), 0
    for f in files:
        for t in pq.read_table(f, columns=['text']).column('text').to_pylist():
            vocab.update(normalize(t).split())
            sentences += 1
    return vocab, {'files': len(files), 'sentences': sentences, 'words': len(vocab), 'pattern': pattern}


def partners(segments):
    """clip_id -> (words of the other speaker's segments within the margin, overlaps the other speaker in time)."""
    by_conv = {}
    for s in segments:
        by_conv.setdefault(s['conversation'], []).append(s)
    out = {}
    for s in segments:
        others = [o for o in by_conv[s['conversation']] if o['wav'] != s['wav']]
        near = [o for o in others if o['start'] < s['end'] + CROSS_TALK_MARGIN_S
                and o['end'] > s['start'] - CROSS_TALK_MARGIN_S]
        words = {w for o in near for w in normalize(o['text']).split()}
        overlaps = any(o['start'] < s['end'] and o['end'] > s['start'] for o in others)
        out[s['clip_id']] = (words, overlaps)
    return out


def bucket_of(seconds):
    return next(name for lo, hi, name in DURATION_BUCKETS if lo <= seconds < hi)


def add(d, key, **counts):
    row = d.setdefault(key, {})
    for k, v in counts.items():
        row[k] = row.get(k, 0) + v


def with_rates(d):
    """Adds wer = (S+D+I) / ref_words, or miss_rate = missed / ref_words, to each group."""
    for row in d.values():
        if 'S' in row and row.get('ref_words'):
            row['wer'] = round((row['S'] + row['D'] + row['I']) / row['ref_words'], 4)
        if 'missed' in row and row.get('ref_words'):
            row['miss_rate'] = round(row['missed'] / row['ref_words'], 4)
    return d


def analyse_run(segments, hyps, vocab, partner):
    """Counts (no text) and the error table rows (with text) of one run."""
    patterns = {p: {'regions': 0, 'S': 0, 'D': 0, 'I': 0} for p in PATTERNS}
    by_duration, by_overlap, by_vocab, table = {}, {}, {}, []
    for s in segments:
        ref = normalize(s['text']).split()
        if not ref:
            continue                                    # not scored (empty reference), as in wer.py
        hyp = normalize(hyps.get(s['clip_id']) or '').split()
        words, overlaps = partner[s['clip_id']]
        regs, hit = regions(ref, hyp)
        seg = {'S': 0, 'D': 0, 'I': 0}
        for r, h, S, D, I in regs:
            p = pattern_of(r, h, I, hyp, words, vocab)
            patterns[p]['regions'] += 1
            for k, v in (('S', S), ('D', D), ('I', I)):
                patterns[p][k] += v
                seg[k] += v
            table.append({'clip_id': s['clip_id'], 'speaker': s['speaker'], 'start': s['start'], 'end': s['end'],
                          'reference': ' '.join(r), 'output': ' '.join(h), 'error_type': f'S{S} D{D} I{I}',
                          'pattern': p, 'segment_reference': ' '.join(ref), 'segment_output': ' '.join(hyp)})
        add(by_duration, bucket_of(s['end'] - s['start']), segments=1, ref_words=len(ref), **seg)
        add(by_overlap, 'overlaps_other_speaker' if overlaps else 'no_overlap', segments=1, ref_words=len(ref), **seg)
        for w, ok in zip(ref, hit):
            add(by_vocab, 'in_training_text' if w in vocab else 'not_in_training_text', ref_words=1, missed=int(not ok))
    totals = {k: sum(p[k] for p in patterns.values()) for k in ('S', 'D', 'I')}
    return {'patterns': patterns, 'duration': with_rates(by_duration), 'overlap': with_rates(by_overlap),
            'vocabulary': with_rates(by_vocab), 'totals': totals}, table


def write_table(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ['clip_id', 'speaker', 'start', 'end', 'reference', 'output', 'error_type', 'pattern',
            'segment_reference', 'segment_output']
    with open(path + '.partial', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + '.partial', path)


def error_patterns(root, cfg, code_sha256=None, log=print):
    """Analyse every finished run of the config. Returns one row of counts per run; writes the tables to Drive."""
    tdir = os.path.join(root, 'eval', cfg['testset'])
    with open(os.path.join(tdir, 'manifest.json'), encoding='utf-8') as fh:
        segments = [s for s in json.load(fh) if s['speaker'] not in cfg['skip_speakers']]
    vocab, vocab_info = training_vocabulary(root)
    log(f'[errors] {len(segments)} segments; training vocabulary {vocab_info["words"]} words '
        f'from {vocab_info["sentences"]} sentences')
    partner = partners(segments)
    rows = []
    for c in cfg['conditions']:
        for m in cfg['models']:
            name = f'{m["name"]}__{c["name"]}'
            run_dir = os.path.join(tdir, 'runs', name)
            if not os.path.exists(os.path.join(run_dir, 'record.json')):
                rows.append({'model': m['name'], 'condition': c['name'], 'status': 'not run'})
                continue
            with open(os.path.join(run_dir, 'hyps.json'), encoding='utf-8') as fh:
                hyps = json.load(fh)
            with open(os.path.join(run_dir, 'record.json'), encoding='utf-8') as fh:
                rec = json.load(fh)['scores']['all']
            counts, table = analyse_run(segments, hyps, vocab, partner)
            # The regions must hold exactly the errors that wer.py counted for this run.
            same = counts['totals'] == {'S': rec['substitutions'], 'D': rec['deletions'], 'I': rec['insertions']}
            write_table(table, os.path.join(tdir, 'errors', name + '.csv'))
            rows.append({'model': m['name'], 'condition': c['name'], 'status': 'done', 'matches_record': same,
                         **counts})
            log(f'[errors] {name}: {len(table)} error regions, totals match the run record: {same}')
    record = {'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
              'vocabulary': vocab_info, 'patterns': PATTERNS, 'cross_talk_margin_s': CROSS_TALK_MARGIN_S,
              'loop_repeats': LOOP_REPEATS, 'code_sha256': code_sha256, 'runs': rows}
    with open(os.path.join(tdir, 'errors', 'record.json'), 'w', encoding='utf-8') as fh:
        json.dump(record, fh, indent=1)
    return [{'vocabulary': vocab_info, 'code_sha256': code_sha256, 'date_utc': record['date_utc']}] + rows


def flat(rows):
    """Long-format CSV rows: one per run x table x group."""
    out = []
    for r in rows:
        if r.get('status') != 'done':
            if 'model' in r:
                out.append({'model': r['model'], 'condition': r['condition'], 'table': 'status', 'group': r['status']})
            continue
        for table in ('patterns', 'duration', 'overlap', 'vocabulary'):
            for group, v in r[table].items():
                out.append({'model': r['model'], 'condition': r['condition'], 'table': table, 'group': group, **v})
    return out


def markdown(rows, models=None, conditions=None):
    """Tables for the results report: pattern shares, WER by duration and overlap, misses by vocabulary."""
    runs = [r for r in rows if r.get('status') == 'done' and (models is None or r['model'] in models)
            and (conditions is None or r['condition'] in conditions)]
    name = lambda r: f'{r["model"]} / {r["condition"]}'
    out = ['| Run | ' + ' | '.join(PATTERNS) + ' | Totals match |', '|---|' + '---|' * (len(PATTERNS) + 1)]
    for r in runs:
        total = sum(r['totals'].values()) or 1
        cells = [f'{sum(r["patterns"][p][k] for k in "SDI")} ({100 * sum(r["patterns"][p][k] for k in "SDI") / total:.0f}%)'
                 for p in PATTERNS]
        out.append(f'| {name(r)} | ' + ' | '.join(cells) + f' | {r["matches_record"]} |')
    buckets = [b for _, _, b in DURATION_BUCKETS]
    out += ['', '| Run | ' + ' | '.join(f'WER {b}' for b in buckets) + ' | WER overlap | WER no overlap |',
            '|---|' + '---|' * (len(buckets) + 2)]
    for r in runs:
        cells = [f'{100 * r["duration"][b]["wer"]:.1f}%' if b in r['duration'] else '' for b in buckets]
        cells += [f'{100 * r["overlap"][k]["wer"]:.1f}%' if k in r['overlap'] else ''
                  for k in ('overlaps_other_speaker', 'no_overlap')]
        out.append(f'| {name(r)} | ' + ' | '.join(cells) + ' |')
    out += ['', '| Run | Missed, words in training text | Missed, words not in training text |', '|---|---|---|']
    for r in runs:
        v = r['vocabulary']
        cell = lambda k: f'{100 * v[k]["miss_rate"]:.1f}% of {v[k]["ref_words"]}' if k in v else ''
        out.append(f'| {name(r)} | {cell("in_training_text")} | {cell("not_in_training_text")} |')
    return '\n'.join(out)


if __name__ == '__main__':
    import argparse
    from results import from_notebook
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('notebook')
    p.add_argument('csv')
    args = p.parse_args()
    rows = from_notebook(args.notebook, 'er07')
    data = [r for r in rows if 'model' in r]
    out = flat(data)
    cols = ['model', 'condition', 'table', 'group', 'segments', 'ref_words', 'regions', 'S', 'D', 'I', 'wer',
            'missed', 'miss_rate']
    with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print(json.dumps(rows[0]))
    print(markdown(data))
