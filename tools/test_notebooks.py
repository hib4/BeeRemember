"""Generated notebooks must match the scripts, and their cells must run.

Run: .venv/bin/python -m pytest tools/test_notebooks.py -v
"""
import json
import sys
from pathlib import Path

import pytest

# The test helpers (test_train, test_prepare) and the eval modules live next to the scripts they test.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'model' / 'train' / 'scripts'))
sys.path.insert(0, str(REPO / 'eval' / 'scripts'))

import build_notebooks as bn  # noqa: E402
import test_train  # noqa: E402
from test_prepare import root  # noqa: F401  (pytest fixture: fake Common Voice and FLEURS on a fake Drive)


def test_notebooks_are_up_to_date():
    for rel, build in bn.NOTEBOOK_BUILDERS.items():
        on_disk = json.loads((bn.REPO / rel).read_text())
        assert bn.sources(on_disk) == bn.sources(build()), f'{rel} is out of date: run build_notebooks.py'


def test_rebuild_never_deletes_outputs(tmp_path):
    path = tmp_path / 'nb.ipynb'
    old = bn.train_notebook()
    old['cells'][1]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': ['Drive root exists: True\n']}]
    old['cells'][1]['execution_count'] = 1
    old['cells'][6]['source'] = ['# an older version of this cell\n']
    old['cells'][6]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': ['old run\n']}]
    path.write_text(bn.render(old))
    new = bn.keep_outputs(bn.train_notebook(), path)
    assert new['cells'][1]['outputs'] == old['cells'][1]['outputs'] and new['cells'][1]['execution_count'] == 1
    assert new['cells'][6]['outputs'] == old['cells'][6]['outputs']   # kept even though its code changed

    # A cell with outputs that the new notebook no longer has: stop, do not overwrite.
    old['cells'].append(dict(old['cells'][1], id='gone'))
    path.write_text(bn.render(old))
    with pytest.raises(RuntimeError):
        bn.keep_outputs(bn.train_notebook(), path)


def test_rebuild_keeps_run_number_of_cell_without_outputs(tmp_path):
    path = tmp_path / 'nb.ipynb'
    old = bn.train_notebook()
    old['cells'][2]['execution_count'] = 2   # ran, printed nothing
    path.write_text(bn.render(old))
    new = bn.keep_outputs(bn.train_notebook(), path)
    assert new['cells'][2]['outputs'] == [] and new['cells'][2]['execution_count'] == 2


def test_prepare_notebook_cells_run(root, tmp_path):
    nb = json.loads((bn.NOTEBOOKS / '02a_prepare.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {'__name__': 'notebook'}
    g['ROOT'] = str(root)                      # cell 1 needs google.colab; set what it sets
    exec(code[2], g)                           # cell 3: the prepare.py code
    run = code[3].replace("version='v1',", f"version='v1', work_dir={str(tmp_path / 'w')!r},")
    exec(run, g)                               # cell 4: build
    exec(code[4], g)                           # cell 5: summary
    rec = g['record']
    assert rec['code_sha256']['prepare.py'] == g['PREPARE_SHA256']
    assert rec['checks']['cv_speakers_in_train_and_valid'] == 0
    assert rec['dropped']['train']['dev_speaker'] == 3


@test_train.needs_tiny
def test_train_notebook_cells_run(tmp_path):
    root = test_train.fake_root(tmp_path)
    nb = json.loads((bn.NOTEBOOKS / '02b_train.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {'__name__': 'notebook', 'ROOT': str(root)}
    exec(code[2], g)                           # normalize.py
    exec(code[3], g)                           # train.py
    exec(code[4], g)                           # config
    assert g['CONFIG'] == json.loads((bn.TRAIN / 'configs' / 'whisper-small.json').read_text())
    g['CONFIG'] = dict(test_train.SMOKE)       # tiny settings for the test
    run = code[5].replace('train(CONFIG, ROOT,', f'train(CONFIG, ROOT, work_dir={str(tmp_path / "w")!r},')
    exec(run, g)
    exec(code[6], g)
    rec = g['record']
    assert rec['code_sha256']['train.py'] == g['TRAIN_SHA256']
    assert rec['code_sha256']['normalize.py'] == g['NORMALIZE_SHA256']
    assert 'final_all_wer' in rec['final']


def test_export_notebook_defines_what_export_needs():
    nb = json.loads((bn.NOTEBOOKS / '03_export.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {'__name__': 'notebook'}
    for c in code[2:5]:                         # normalize.py, train.py, export.py (cells 3-5)
        exec(c, g)
    assert {'normalize', 'load_audio', 'pick_rows', 'read_split', 'export', 'EXPORT_SHA256'} <= set(g)
    assert 'sys.path.insert' not in code[4]     # local imports are stripped


def test_testset_notebook_cells_run(tmp_path):
    import test_indocsc                        # eval/scripts is on sys.path once train.py is imported (test_train)
    root, sha = test_indocsc.fake_root(tmp_path)
    nb = json.loads((bn.NOTEBOOKS / '04a_testset.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {'__name__': 'notebook', 'ROOT': str(root)}
    for c in code[2:5]:                         # normalize.py, wer.py, indocsc.py
        exec(c, g)
    assert 'from normalize import' not in code[3] + code[4]     # local imports are stripped
    exec(code[5].replace('prepare_testset(ROOT,', f'prepare_testset(ROOT, expected_sha256={sha!r},'), g)
    exec(code[6], g)
    assert g['record']['segments'] == 5
    assert g['record']['code_sha256']['indocsc.py'] == g['INDOCSC_SHA256']


def test_evaluate_notebook_defines_what_evaluate_needs():
    nb = json.loads((bn.NOTEBOOKS / '04b_evaluate.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {'__name__': 'notebook'}
    for c in code[2:10]:                        # scripts (cells 3-9) and the config (cell 10)
        exec(c, g)
    assert {'evaluate', 'summary', 'score', 'mix', 'fetch_noise', 'clone_at', 'WHISPER_CPP', 'versions',
            'CONFIG', 'EVALUATE_SHA256'} <= set(g)
    assert all('sys.path.insert' not in c for c in code[2:10])      # local imports are stripped
    assert g['CONFIG']['testset'] == 'indocsc_v1'
    exec(code[12], g)                           # cell 13: results.py
    assert {'runs', 'RESULTS_SHA256'} <= set(g)


def test_errors_notebook_runs_on_a_fake_root(tmp_path, monkeypatch):
    """Cells 3-7 of 04c on the invented test data of test_errors.py (cell 1 needs Colab, cell 2 pip)."""
    import sys
    sys.path.insert(0, str(bn.REPO / 'eval' / 'scripts'))
    import test_errors
    nb = json.loads((bn.NOTEBOOKS / '04c_errors.ipynb').read_text())
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert all('sys.path.insert' not in c for c in code[2:5])
    root = tmp_path / 'BeeRemember'
    test_errors.test_error_patterns_end_to_end(tmp_path)          # builds the fake root, runs errors.py once
    g = {'__name__': 'notebook', 'ROOT': str(root)}
    for c in code[2:5]:
        exec(c, g)
    g['CONFIG'] = {**g['CONFIG'], 'skip_speakers': [], 'conditions': [{'name': 'clean'}], 'models': [{'name': 'm'}]}
    for c in code[5:7]:
        exec(c, g)
    assert g['rows'][1]['matches_record'] is True and g['rows'][0]['code_sha256']['errors.py'] == g['ERRORS_SHA256']
