"""Write the Colab notebooks in notebooks/ (one folder for all phases) with the code of the scripts inside them.

Colab cannot see this laptop, so each notebook carries its own code. The .py/.json files stay the
source (they are tested); never edit a generated cell in a notebook. After changing a script or config:
    .venv/bin/python tools/build_notebooks.py
test_notebooks.py fails if a notebook is out of date. A rebuild never deletes cell outputs: every code cell keeps
the outputs it has on disk, even if its code changed (they show what the last run printed), and the build stops
rather than drop a cell that has outputs.

Notebook names start with the phase number: 01_ is Phase 1, 02a_ and 02b_ are Phase 2 (run in that order), 03_ is
Phase 3, 04a_, 04b_ and 04c_ are Phase 4 (run in that order).
"""
import hashlib
import json
import pprint
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / 'model' / 'train'
NOTEBOOKS = REPO / 'notebooks'

# train.py imports normalize() from eval/scripts when run as a file; in the notebook an earlier cell defines it.
LOCAL_IMPORTS = re.compile(r'# --- local imports.*?# --- end local imports ---\n', re.S)


def pins():
    """Package pins from requirements.txt, e.g. ['pyarrow==26.0.1', ...]."""
    lines = (TRAIN / 'requirements.txt').read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith('#')]


def eval_pins():
    """Package pins from eval/requirements.txt, without the test-only ones."""
    lines = (REPO / 'eval' / 'requirements.txt').read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith(('#', 'pytest'))]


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
- Cell 3 is generated from `model/train/scripts/prepare.py` by `tools/build_notebooks.py`. Edit the .py, not the cell.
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
- Cells 3-5 are generated from `model/train/scripts/`, `eval/scripts/` and `model/train/configs/` by `tools/build_notebooks.py`. Edit those, not the cells.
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


def export_notebook():
    return notebook([
        cell('markdown', 'e00', """
# 03 Export: ggml + quantize for whisper.cpp (Phase 3)

- CPU runtime is enough. Needs Drive `models/whisper-small-id-v1/` (from 02b) and `models/whisper-small/` (from 01).
- Output: Drive `models/whisper-small-id-v1-ggml/` (f16, q8_0, q5_0, `export_record.json`). Runs once; skipped if done.
- Cells 3-5 are generated from `eval/scripts/`, `model/train/scripts/` and `model/export/scripts/` by `tools/build_notebooks.py`. Edit those, not the cells.
"""),
        cell('code', 'e01', mount_cell()),
        cell('code', 'e02', '# 2. Install pinned packages (cmake only if missing).\n%pip install -q ' + ' '.join(pins())
             + '\n!which cmake || pip install -q cmake\n!cmake --version | head -1'),
        cell('code', 'e03', script_cell(3, 'eval/scripts/normalize.py', 'NORMALIZE_SHA256')),
        cell('code', 'e04', script_cell(4, 'model/train/scripts/train.py', 'TRAIN_SHA256')),
        cell('code', 'e05', script_cell(5, 'model/export/scripts/export.py', 'EXPORT_SHA256')),
        cell('code', 'e06', """
# 6. Build whisper.cpp, convert, quantize, then check every file on 50 valid clips.
record = export(ROOT, code_sha256={'export.py': EXPORT_SHA256, 'train.py': TRAIN_SHA256,
                                   'normalize.py': NORMALIZE_SHA256})
"""),
        cell('code', 'e07', """
# 7. Summary. Paste this output back.
import json
print(json.dumps({k: record[k] for k in ['date_utc', 'files', 'check', 'whisper_cpp', 'openai_whisper', 'versions',
                                         'code_sha256', 'seconds_taken']}, indent=2, ensure_ascii=False))
"""),
    ])


def testset_notebook():
    return notebook([
        cell('markdown', 'ts00', """
# 04a Test set: read ASR-IndoCSC into segments (Phase 4)

- CPU runtime is enough. Needs the ASR-IndoCSC zip in Drive `datasets/indocsc/` (checked by `01_setup` cell 9c).
- Output: Drive `eval/indocsc_v1/` (`manifest.json` with the transcripts, `testset_record.json` with counts only). Runs once; skipped if done.
- Evaluation only, never training. Never copy its transcripts into git or the report; the summary below has no transcript text.
- Cells 3-5 are generated from `eval/scripts/` by `tools/build_notebooks.py`. Edit the .py, not the cells.
"""),
        cell('code', 'ts01', mount_cell()),
        cell('code', 'ts02', '# 2. Install pinned packages.\n%pip install -q ' + ' '.join(eval_pins())),
        cell('code', 'ts03', script_cell(3, 'eval/scripts/normalize.py', 'NORMALIZE_SHA256')),
        cell('code', 'ts04', script_cell(4, 'eval/scripts/wer.py', 'WER_SHA256')),
        cell('code', 'ts05', script_cell(5, 'eval/scripts/indocsc.py', 'INDOCSC_SHA256')),
        cell('code', 'ts06', """
# 6. Check the zip, read every transcript, write the manifest and the record.
record = prepare_testset(ROOT, code_sha256={'indocsc.py': INDOCSC_SHA256, 'normalize.py': NORMALIZE_SHA256})
"""),
        cell('code', 'ts07', """
# 7. Summary (counts only, no transcript text). Paste this output back.
import json
print(json.dumps(record, indent=1, ensure_ascii=False))
"""),
    ])



def evaluate_notebook():
    return notebook([
        cell('markdown', 'ev00', """
# 04b Evaluate: every model on ASR-IndoCSC, clean and with cafeteria noise (Phase 4)

- GPU runtime (T4). Needs Drive `eval/indocsc_v1/` (from 04a), the models in `models/` and the ggml files from 03.
- One run = one model x one condition; each is saved in Drive `eval/indocsc_v1/runs/` and skipped next time. After a disconnect, run all cells again: only unfinished runs are redone.
- whisper.cpp is built with CUDA for the full runs; a CPU run on 50 clean segments checks it against the GPU.
- Transcripts stay on Drive; the summary below has numbers only. Noise-mixed audio stays in `/content/eval_work`.
- Cells 13-14 print every run record as one line for `eval/results/` (run 1, 10, 13, 14 once all runs are done).
- Cells 3-10 and 13 are generated from `eval/scripts/`, `eval/configs/`, `model/train/scripts/` and `model/export/scripts/` by `tools/build_notebooks.py`. Edit those, not the cells.
"""),
        cell('code', 'ev01', mount_cell()),
        cell('code', 'ev02', '# 2. Install pinned packages (cmake only if missing); show the GPU and the CUDA compiler.\n'
             '%pip install -q ' + ' '.join(pins())
             + '\n!which cmake || pip install -q cmake\n!cmake --version | head -1'
             + '\n!nvidia-smi --query-gpu=name,memory.total --format=csv'
             + '\n!(which nvcc || ls /usr/local/cuda/bin/nvcc) && (nvcc --version || /usr/local/cuda/bin/nvcc --version) | tail -2'),
        cell('code', 'ev03', script_cell(3, 'eval/scripts/normalize.py', 'NORMALIZE_SHA256')),
        cell('code', 'ev04', script_cell(4, 'eval/scripts/wer.py', 'WER_SHA256')),
        cell('code', 'ev05', script_cell(5, 'eval/scripts/indocsc.py', 'INDOCSC_SHA256')),
        cell('code', 'ev06', script_cell(6, 'eval/scripts/noise.py', 'NOISE_SHA256')),
        cell('code', 'ev07', script_cell(7, 'model/train/scripts/train.py', 'TRAIN_SHA256')),
        cell('code', 'ev08', script_cell(8, 'model/export/scripts/export.py', 'EXPORT_SHA256')),
        cell('code', 'ev09', script_cell(9, 'eval/scripts/evaluate.py', 'EVALUATE_SHA256')),
        cell('code', 'ev10', config_cell(10, 'eval/configs/indocsc_v1.json')),
        cell('code', 'ev11', """
# 11. Run every model x condition that is not done yet, then the CPU check.
rows = evaluate(ROOT, CONFIG, code_sha256={'evaluate.py': EVALUATE_SHA256, 'noise.py': NOISE_SHA256,
                                           'wer.py': WER_SHA256, 'normalize.py': NORMALIZE_SHA256,
                                           'indocsc.py': INDOCSC_SHA256, 'export.py': EXPORT_SHA256,
                                           'train.py': TRAIN_SHA256, 'indocsc_v1.json': CONFIG_SHA256})
"""),
        cell('code', 'ev12', """
# 12. Summary (numbers only, no transcript text). Paste this output back.
import json
for r in summary(ROOT, CONFIG):
    print(json.dumps(r, ensure_ascii=False))
"""),
        cell('code', 'ev13', script_cell(13, 'eval/scripts/results.py', 'RESULTS_SHA256')),
        cell('code', 'ev14', """
# 14. Every run record as one line for eval/results/ (numbers, hashes, commands; no transcript text).
# Needs only cells 1, 10 and 13. results.py reads these lines back from the saved notebook.
import json
for r in runs(ROOT, CONFIG):
    print(json.dumps(r, ensure_ascii=False))
"""),
    ])


def errors_notebook():
    pyarrow = [p for p in pins() if p.startswith('pyarrow==')]
    return notebook([
        cell('markdown', 'er00', """
# 04c Errors: error table and error patterns of every Phase 4 run

- CPU runtime is enough. Needs Drive `eval/indocsc_v1/` (manifest from 04a, runs from 04b) and the training text in `datasets/prepared/v1/` (text column only).
- Writes the error table (reference, output, error type, pattern) per run to Drive `eval/indocsc_v1/errors/`. It quotes the test set, so it stays on Drive and is never copied to git or the report.
- Cell 7 prints counts only (no text); `eval/scripts/errors.py` reads them back from this saved notebook for `eval/results/`.
- Cells 3-5 are generated from `eval/scripts/` and `eval/configs/` by `tools/build_notebooks.py`. Edit those, not the cells.
"""),
        cell('code', 'er01', mount_cell()),
        cell('code', 'er02', '# 2. Install pinned packages.\n%pip install -q ' + ' '.join(eval_pins() + pyarrow)),
        cell('code', 'er03', script_cell(3, 'eval/scripts/normalize.py', 'NORMALIZE_SHA256')),
        cell('code', 'er04', script_cell(4, 'eval/scripts/errors.py', 'ERRORS_SHA256')),
        cell('code', 'er05', config_cell(5, 'eval/configs/indocsc_v1.json')),
        cell('code', 'er06', """
# 6. Align every run, group the errors, write the error tables to Drive.
rows = error_patterns(ROOT, CONFIG, code_sha256={'errors.py': ERRORS_SHA256, 'normalize.py': NORMALIZE_SHA256,
                                                  'indocsc_v1.json': CONFIG_SHA256})
"""),
        cell('code', 'er07', """
# 7. Counts only (no transcript text), one line per run. errors.py reads these lines from the saved notebook.
import json
for r in rows:
    print(json.dumps(r, ensure_ascii=False))
"""),
    ])


# Path of each generated notebook, relative to the repo.
NOTEBOOK_BUILDERS = {'notebooks/02a_prepare.ipynb': prepare_notebook,
                     'notebooks/02b_train.ipynb': train_notebook,
                     'notebooks/03_export.ipynb': export_notebook,
                     'notebooks/04a_testset.ipynb': testset_notebook,
                     'notebooks/04b_evaluate.ipynb': evaluate_notebook,
                     'notebooks/04c_errors.ipynb': errors_notebook}


def sources(nb):
    """What the builder decides: the cells and their code. Outputs and editor metadata are not compared."""
    return [(c['cell_type'], c.get('id'), ''.join(c['source'])) for c in nb['cells']]


def keep_outputs(new, path):
    """Copy every code cell's outputs from the notebook on disk into `new` (matched by cell id). Outputs are never
    deleted, also when a cell's code changed: they are the record of the last run. If a cell with outputs would
    disappear from the notebook, stop instead."""
    if not path.exists():
        return new
    old = json.loads(path.read_text())
    new_ids = {c['id'] for c in new['cells']}
    lost = [c.get('id') for c in old['cells'] if c.get('outputs') and c.get('id') not in new_ids]
    if lost:
        raise RuntimeError(f'{path.name}: cells {lost} have outputs but are not in the new notebook; not overwriting')
    old_cells = {c.get('id'): c for c in old['cells']}
    for c in new['cells']:
        o = old_cells.get(c['id'])
        if c['cell_type'] == 'code' and o and o.get('outputs'):
            c['outputs'] = o['outputs']
        # A cell that ran but printed nothing has no outputs, only its run number: keep that too.
        if c['cell_type'] == 'code' and o and (o.get('outputs') or o.get('execution_count') is not None):
            c['execution_count'] = o.get('execution_count')
    new['metadata'] = old.get('metadata', new['metadata'])
    return new


def render(nb):
    # Sorted keys and indent 1, as Jupyter and VS Code save notebooks, so a rebuild of an unchanged notebook
    # leaves the file as it is.
    return json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + '\n'


if __name__ == '__main__':
    for rel, build in NOTEBOOK_BUILDERS.items():
        path = REPO / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(keep_outputs(build(), path)))
        print('wrote', path)
