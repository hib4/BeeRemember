"""Phase 4 results files from the run records (numbers only, never transcript text).

Two halves, so no number is copied by hand:
- In Colab (notebook 04b, cell 14): runs(ROOT, CONFIG) reads every runs/*/record.json and prints one JSON line per
  run (model x condition, then the CPU checks); a run without a record is a 'not run' line.
- Here: the saved notebook is read back and written as one CSV, and the result tables are printed as Markdown:
    .venv/bin/python eval/scripts/results.py notebooks/04b_evaluate.ipynb eval/results/2026-12-08_indocsc_v1.csv

Test: .venv/bin/python -m pytest eval/scripts/test_results.py -v
"""
import csv
import json
import os

# Cell id in notebooks/04b_evaluate.ipynb whose output holds the JSON lines.
NOTEBOOK_CELL = 'ev14'

# CSV column order; a column a row does not have stays empty.
COLUMNS = ['kind', 'model', 'engine', 'condition', 'snr_db', 'status', 'date_utc',
           'wer', 'cer', 'substitutions', 'deletions', 'insertions', 'hits', 'ref_words', 'ref_chars', 'char_errors',
           'segments_transcribed', 'segments_scored', 'segments_empty_ref', 'segments_skipped_speaker',
           'missing_outputs', 'empty_ref_with_output', 'outputs_with_broken_utf8',
           'same_text_as_gpu', 'segments_compared', 'wer_gpu', 'cer_gpu',
           'audio_seconds_speech', 'audio_seconds_fed', 'processing_seconds', 'rtf', 'seconds_taken',
           'wer_G1238', 'wer_G1301', 'wer_G1357', 'wer_G1703',
           'weights_file', 'weights_sha256', 'device', 'dtype', 'batch_size', 'generation_config_from',
           'command', 'cmake_flags', 'backend_lines', 'whisper_cpp_commit',
           'gpu', 'cpu_count', 'platform', 'versions', 'manifest_sha256', 'noise_sha256', 'padded_to_seconds',
           'sha_evaluate', 'sha_normalize', 'sha_wer', 'sha_noise', 'sha_config']


def _rel(text, root):
    """Drive paths written relative to the project folder, so the CSV does not depend on where Drive is mounted."""
    return text.replace(root.rstrip('/') + '/', '') if isinstance(text, str) else text


def _common(r):
    """Fields every record has: hardware, versions, test set, code hashes."""
    code = r.get('code_sha256') or {}
    return {'date_utc': r['date_utc'], 'gpu': r['hardware']['gpu'], 'cpu_count': r['hardware']['cpu_count'],
            'platform': r['hardware']['platform'], 'versions': json.dumps(r['versions'], sort_keys=True),
            'manifest_sha256': r['testset']['manifest_sha256'],
            'segments_transcribed': r['testset']['segments_transcribed'],
            'segments_skipped_speaker': r['testset']['segments_skipped_speaker'],
            'padded_to_seconds': r['testset']['padded_to_seconds'],
            'sha_evaluate': code.get('evaluate.py'), 'sha_normalize': code.get('normalize.py'),
            'sha_wer': code.get('wer.py'), 'sha_noise': code.get('noise.py'), 'sha_config': code.get('indocsc_v1.json'),
            'seconds_taken': r['seconds_taken']}


def _scores(s, prefix=''):
    return {f'wer{prefix}': s.get('wer'), f'cer{prefix}': s.get('cer')} if prefix else {
        'wer': s.get('wer'), 'cer': s.get('cer'), 'substitutions': s.get('substitutions'),
        'deletions': s.get('deletions'), 'insertions': s.get('insertions'), 'hits': s.get('hits'),
        'ref_words': s.get('ref_words'), 'ref_chars': s.get('ref_chars'), 'char_errors': s.get('char_errors'),
        'segments_scored': s.get('pairs_scored'), 'segments_empty_ref': s.get('pairs_empty_ref')}


def run_row(r, root):
    """One model x condition record as a flat row."""
    m, c, info = r['model'], r['condition'], r['engine_info']
    row = {'kind': 'run', 'model': m['name'], 'engine': m['engine'], 'condition': c['name'], 'snr_db': c['snr_db'],
           'status': 'done', **_common(r), **_scores(r['scores']['all']),
           'missing_outputs': r['missing_outputs'], 'empty_ref_with_output': r['empty_ref_with_output'],
           # Added to evaluate.py after the first three runs; those records do not have it.
           'outputs_with_broken_utf8': r.get('outputs_with_broken_utf8', 'not recorded'),
           'audio_seconds_speech': r['audio_seconds_speech'], 'audio_seconds_fed': r['audio_seconds_fed'],
           'processing_seconds': r['processing_seconds'], 'rtf': r['rtf'],
           'weights_file': m['path'] if m['engine'] == 'cpp' else os.path.join(m['path'], r['model']['weights_file']),
           'weights_sha256': r['model']['weights_sha256'],
           'noise_sha256': (c.get('noise') or {}).get('sha256')}
    for spk, s in r['scores'].items():
        if spk != 'all':
            row[f'wer_{spk}'] = s.get('wer')
    if m['engine'] == 'hf':
        row.update({'device': info['device'], 'dtype': info['dtype'], 'batch_size': info['batch_size'],
                    'generation_config_from': _rel(info['generation_config_from'], root),
                    'command': f'transformers model.generate (greedy, num_beams 1, language '
                               f'{r["decoding"]["language"]}), batch {info["batch_size"]}'})
    else:
        row.update({'device': 'cuda' if info.get('gpu') else 'cpu', 'command': _rel(info['command'], root),
                    'cmake_flags': ' '.join(info['cmake_flags']), 'backend_lines': ' | '.join(info['backend_lines']),
                    'whisper_cpp_commit': info['whisper_cpp']['commit']})
    return row


def check_row(r, root):
    """One CPU-check record (whisper-cli -ng on a fixed subset, compared with the GPU run) as a flat row."""
    m = r['model']
    return {'kind': 'cpu_check', 'model': m['name'], 'engine': m['engine'], 'condition': 'cpu_check',
            'status': 'done', **_common(r), **_scores(r['scores_cpu']), **_scores(r['scores_gpu'], '_gpu'),
            'segments_compared': len(r['clip_ids']), 'same_text_as_gpu': r['same_text_as_gpu'],
            'audio_seconds_fed': r['audio_seconds_fed'], 'processing_seconds': r['processing_seconds_cpu'],
            'rtf': r['rtf_cpu'], 'device': 'cpu', 'command': _rel(r['command'], root),
            'cmake_flags': ' '.join(r['cmake_flags']), 'backend_lines': ' | '.join(r['backend_lines'])}


def runs(root, cfg):
    """Every run of the config as a flat row, in config order: model x condition, then the CPU checks."""
    runs_dir = os.path.join(root, 'eval', cfg['testset'], 'runs')

    def read(name):
        p = os.path.join(runs_dir, name, 'record.json')
        if not os.path.exists(p):
            return None
        with open(p, encoding='utf-8') as fh:
            return json.load(fh)

    rows = []
    for c in cfg['conditions']:
        for m in cfg['models']:
            r = read(f'{m["name"]}__{c["name"]}')
            rows.append(run_row(r, root) if r else {'kind': 'run', 'model': m['name'], 'engine': m['engine'],
                                                    'condition': c['name'], 'snr_db': c['snr_db'],
                                                    'status': 'not run'})
    for m in cfg['models']:
        if m['engine'] == 'cpp':
            r = read(f'{m["name"]}__cpu_check')
            rows.append(check_row(r, root) if r else {'kind': 'cpu_check', 'model': m['name'], 'engine': 'cpp',
                                                      'condition': 'cpu_check', 'status': 'not run'})
    return rows


def from_notebook(path, cell_id=NOTEBOOK_CELL):
    """The JSON lines that cell `cell_id` printed, as rows."""
    with open(path, encoding='utf-8') as fh:
        nb = json.load(fh)
    cell = next(c for c in nb['cells'] if c.get('id') == cell_id)
    text = ''.join(''.join(o.get('text', '')) for o in cell.get('outputs', []) if o.get('output_type') == 'stream')
    rows = [json.loads(l) for l in text.splitlines() if l.startswith('{')]
    if not rows:
        raise ValueError(f'cell {cell_id} of {path} has no printed rows: run it in Colab first')
    return rows


def write_csv(rows, path):
    extra = sorted({k for r in rows for k in r} - set(COLUMNS))
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS + extra)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if v is None else v) for k, v in r.items()})


def pct(x):
    return f'{100 * x:.1f}%' if isinstance(x, (int, float)) else 'not run'


def markdown_tables(rows, conditions):
    """WER and CER per model x condition, the error counts, and the CPU checks, as Markdown."""
    done = {(r['model'], r['condition']): r for r in rows if r['kind'] == 'run'}
    models = list(dict.fromkeys(r['model'] for r in rows if r['kind'] == 'run'))
    out = []
    for metric in ['wer', 'cer']:
        out += [f'| Model | ' + ' | '.join(conditions) + ' |', '|---|' + '---|' * len(conditions)]
        out += [f'| {m} | ' + ' | '.join(pct(done[(m, c)].get(metric)) for c in conditions) + ' |' for m in models]
        out.append('')
    out += ['| Model | Condition | S | D | I | Ref words | Segments scored | Processing s | RTF |',
            '|---|---|---|---|---|---|---|---|---|']
    for c in conditions:
        for m in models:
            r = done[(m, c)]
            out.append(f'| {m} | {c} | {r.get("substitutions", "")} | {r.get("deletions", "")} | '
                       f'{r.get("insertions", "")} | {r.get("ref_words", "")} | {r.get("segments_scored", "")} | '
                       f'{r.get("processing_seconds", "")} | {r.get("rtf", "not run")} |')
    out += ['', '| Model | Segments | Same text as GPU | WER CPU | WER GPU | RTF CPU |', '|---|---|---|---|---|---|']
    for r in rows:
        if r['kind'] == 'cpu_check':
            out.append(f'| {r["model"]} | {r.get("segments_compared", "")} | {r.get("same_text_as_gpu", "not run")} | '
                       f'{pct(r.get("wer"))} | {pct(r.get("wer_gpu"))} | {r.get("rtf", "not run")} |')
    return '\n'.join(out)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('notebook')
    p.add_argument('csv')
    args = p.parse_args()
    rows = from_notebook(args.notebook)
    write_csv(rows, args.csv)
    conds = list(dict.fromkeys(r['condition'] for r in rows if r['kind'] == 'run'))
    print(markdown_tables(rows, conds))
