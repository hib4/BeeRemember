"""Generated notebooks must match the scripts, and their cells must run.

Run: .venv/bin/python -m pytest model/train/scripts/test_notebooks.py -v
"""
import json

import build_notebooks as bn
import test_train
from test_prepare import root  # noqa: F401  (pytest fixture: fake Common Voice and FLEURS on a fake Drive)


def test_notebooks_are_up_to_date():
    for name, build in bn.NOTEBOOK_BUILDERS.items():
        on_disk = json.loads((bn.NOTEBOOKS / name).read_text())
        assert bn.sources(on_disk) == bn.sources(build()), f'{name} is out of date: run build_notebooks.py'


def test_rebuild_keeps_outputs_of_unchanged_cells(tmp_path):
    path = tmp_path / 'nb.ipynb'
    old = bn.train_notebook()
    old['cells'][1]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': ['Drive root exists: True\n']}]
    old['cells'][1]['execution_count'] = 1
    old['cells'][6]['source'] = ['# an older version of this cell\n']
    old['cells'][6]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': ['old run\n']}]
    path.write_text(bn.render(old))
    new = bn.keep_outputs(bn.train_notebook(), path)
    assert new['cells'][1]['outputs'] == old['cells'][1]['outputs'] and new['cells'][1]['execution_count'] == 1
    assert new['cells'][6]['outputs'] == []     # its code changed, so the old output is dropped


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
