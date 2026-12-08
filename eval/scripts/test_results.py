"""Tests for results.py: records become flat rows, the notebook lines come back unchanged, missing runs say 'not run'.

The rows of real records are checked in test_evaluate.py's smoke test (it calls results.runs on its own runs).
Run: .venv/bin/python -m pytest eval/scripts/test_results.py -v
"""
import csv
import json

import results

CFG = {'testset': 'indocsc_v1', 'conditions': [{'name': 'clean', 'snr_db': None}, {'name': 'noise_10db', 'snr_db': 10}],
       'models': [{'name': 'a', 'engine': 'hf', 'path': 'models/a'}, {'name': 'b', 'engine': 'cpp', 'path': 'b.bin'}]}


def test_missing_records_are_not_run(tmp_path):
    rows = results.runs(str(tmp_path), CFG)
    assert [(r['kind'], r['model'], r['condition'], r['status']) for r in rows] == [
        ('run', 'a', 'clean', 'not run'), ('run', 'b', 'clean', 'not run'), ('run', 'a', 'noise_10db', 'not run'),
        ('run', 'b', 'noise_10db', 'not run'), ('cpu_check', 'b', 'cpu_check', 'not run')]
    assert 'not run' in results.markdown_tables(rows, ['clean', 'noise_10db'])


def fake_notebook(path, rows):
    out = {'output_type': 'stream', 'name': 'stdout', 'text': [json.dumps(r) + '\n' for r in rows]}
    nb = {'cells': [{'cell_type': 'code', 'id': results.NOTEBOOK_CELL, 'source': [], 'outputs': [out]}]}
    path.write_text(json.dumps(nb))


def test_notebook_lines_become_the_csv(tmp_path):
    rows = [{'kind': 'run', 'model': 'a', 'condition': 'clean', 'status': 'done', 'wer': 0.25, 'cer': 0.1,
             'substitutions': 1, 'deletions': 0, 'insertions': 0, 'ref_words': 4, 'new_field': 'x'},
            {'kind': 'cpu_check', 'model': 'b', 'condition': 'cpu_check', 'status': 'done', 'wer': 0.5,
             'wer_gpu': 0.5, 'same_text_as_gpu': 2, 'segments_compared': 2, 'rtf': 3.0}]
    fake_notebook(tmp_path / 'nb.ipynb', rows)
    back = results.from_notebook(str(tmp_path / 'nb.ipynb'))
    assert back == rows
    results.write_csv(back, str(tmp_path / 'r.csv'))
    with open(tmp_path / 'r.csv', newline='') as fh:
        got = list(csv.DictReader(fh))
    assert got[0]['wer'] == '0.25' and got[0]['new_field'] == 'x' and got[1]['rtf'] == '3.0' and got[0]['rtf'] == ''
    table = results.markdown_tables(back, ['clean'])
    assert '| a | 25.0% |' in table and '| b | 2 | 2 | 50.0% | 50.0% | 3.0 |' in table
