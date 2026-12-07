"""Write the Colab notebooks in model/train/notebooks/ with the code of the scripts inside them.

Colab cannot see this laptop, so each notebook carries its own code. The .py/.json files stay the
source (they are tested); never edit a generated cell in a notebook. After changing a script or config:
    .venv/bin/python model/train/scripts/build_notebooks.py
test_notebooks.py fails if a notebook is out of date. A rebuild keeps the outputs of every cell whose code did
not change, so the results of past runs stay in the notebook.

Notebook names start with the phase number: 01_ is Phase 1, 02a_ and 02b_ are Phase 2 (run in that order).
"""
import hashlib
import json
import pprint
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TRAIN = REPO / 'model' / 'train'
NOTEBOOKS = TRAIN / 'notebooks'

# train.py imports normalize() from eval/scripts when run as a file; in the notebook an earlier cell defines it.
LOCAL_IMPORTS = re.compile(r'# --- local imports.*?# --- end local imports ---\n', re.S)


def pins():
    """Package pins from requirements.txt, e.g. ['pyarrow==26.0.1', ...]."""
    lines = (TRAIN / 'requirements.txt').read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith('#')]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def script_cell(number, rel_path, sha_var):
    """A script's code (without its __main__ block and local-only imports) plus a constant with its SHA-256."""
    path = REPO / rel_path
    text = path.read_text()
    main = re.search(r'\nif __name__ == ["\']__main__["\']:', text)
    body = text[:main.start()] if main else text
    body = LOCAL_IMPORTS.sub('', body).rstrip() + '\n'
    head = (f'# {number}. Code of {rel_path}, copied in by build_notebooks.py. Do not edit here.\n'
            f"{sha_var} = '{sha256(path)}'   # SHA-256 of {path.name}, saved in the record\n\n")
    return head + body


def config_cell(number, rel_path):
    path = REPO / rel_path
    config = json.loads(path.read_text())
    return (f'# {number}. Config from {rel_path}, copied in by build_notebooks.py. Do not edit here.\n'
            f"CONFIG_SHA256 = '{sha256(path)}'\n"
            f'CONFIG = {pprint.pformat(config, sort_dicts=False, width=100)}\n')


def mount_cell():
    return """
# 1. Mount Drive (in VS Code, if this fails: "Colab: Mount Google Drive to Server...").
import os
from google.colab import drive

if not os.path.isdir('/content/drive/MyDrive'):
    drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/BeeRemember'
print('Drive root exists:', os.path.isdir(ROOT))
"""


def cell(kind, cid, text):
    c = {'cell_type': kind, 'id': cid, 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def notebook(cells):
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 5}


def prepare_notebook():
    return notebook([
        cell('markdown', 'p00', """
# 02a Prepare: build the training data (Phase 2)

- Output: Drive `datasets/prepared/v1/`. Runs once; skipped if already done.
- Cell 3 is generated from `scripts/prepare.py` by `scripts/build_notebooks.py`. Edit the .py, not the cell.
- CPU runtime is enough. Commit without outputs.
"""),
        cell('code', 'p01', mount_cell()),
        cell('code', 'p02', '# 2. Install pinned packages.\n%pip install -q ' + ' '.join(pins())),
        cell('code', 'p03', script_cell(3, 'model/train/scripts/prepare.py', 'PREPARE_SHA256')),
        cell('code', 'p04', """
# 4. Build datasets/prepared/v1.
record = prepare(ROOT, version='v1', code_sha256=PREPARE_SHA256)
"""),
        cell('code', 'p05', """
# 5. Summary. Paste this output back.
import json
print(json.dumps({k: record[k] for k in ['date_utc', 'train', 'valid', 'dropped', 'checks',
                                         'decode_check', 'code_sha256', 'versions', 'seconds_taken']}, indent=2))
"""),
    ])


def train_notebook():
    return notebook([
        cell('markdown', 't00', """
# 02b Train: fine-tune whisper-small (Phase 2)

- GPU runtime. Needs Drive `datasets/prepared/v1/` (from 02a) and `models/whisper-small/` (from 01).
- Checkpoints: Drive `checkpoints/whisper-small-id-v1/`. After a disconnect, run all cells again; it resumes.
- Final model: Drive `models/whisper-small-id-v1/`. Record: `run_record.json` in both folders.
- Cells 3-5 are generated from `scripts/` and `configs/` by `scripts/build_notebooks.py`. Edit those, not the cells.
- Commit without outputs.
"""),
        cell('code', 't01', mount_cell()),
        cell('code', 't02', '# 2. Install pinned packages and show the GPU.\n%pip install -q ' + ' '.join(pins())
             + '\n!nvidia-smi --query-gpu=name,memory.total --format=csv'),
        cell('code', 't03', script_cell(3, 'eval/scripts/normalize.py', 'NORMALIZE_SHA256')),
        cell('code', 't04', script_cell(4, 'model/train/scripts/train.py', 'TRAIN_SHA256')),
        cell('code', 't05', config_cell(5, 'model/train/configs/whisper-small.json')),
        cell('code', 't06', """
# 6. Train (or resume). Zero-shot eval first (first session only), then training, then full validation.
record = train(CONFIG, ROOT, code_sha256={'train.py': TRAIN_SHA256, 'normalize.py': NORMALIZE_SHA256,
                                          'whisper-small.json': CONFIG_SHA256})
"""),
        cell('code', 't07', """
# 7. Summary. Paste this output back.
import json
print(json.dumps({k: record.get(k) for k in ['zeroshot', 'best_checkpoint', 'best_eval_wer', 'final', 'data',
                                             'sessions', 'code_sha256', 'final_model_dir']}, indent=2, default=str))
"""),
    ])


NOTEBOOK_BUILDERS = {'02a_prepare.ipynb': prepare_notebook, '02b_train.ipynb': train_notebook}


def sources(nb):
    """What the builder decides: the cells and their code. Outputs and editor metadata are not compared."""
    return [(c['cell_type'], c.get('id'), ''.join(c['source'])) for c in nb['cells']]


def keep_outputs(new, path):
    """Copy outputs from the notebook on disk into `new` for each code cell whose id and code are unchanged.
    A cell whose code changed loses its outputs, because they no longer belong to that code."""
    if not path.exists():
        return new
    old = json.loads(path.read_text())
    old_cells = {c.get('id'): c for c in old['cells']}
    for c in new['cells']:
        o = old_cells.get(c['id'])
        if c['cell_type'] == 'code' and o and ''.join(o['source']) == ''.join(c['source']):
            c['outputs'] = o.get('outputs', [])
            c['execution_count'] = o.get('execution_count')
    new['metadata'] = old.get('metadata', new['metadata'])
    return new


def render(nb):
    return json.dumps(nb, indent=1, ensure_ascii=False) + '\n'


if __name__ == '__main__':
    for name, build in NOTEBOOK_BUILDERS.items():
        path = NOTEBOOKS / name
        path.write_text(render(keep_outputs(build(), path)))
        print('wrote', path)
