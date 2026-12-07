"""Convert the fine-tuned Whisper model to whisper.cpp's ggml format and quantize it (Phase 3).

Steps: stage the model (+ vocab.json/added_tokens.json from the base model, see stage()) -> clone pinned whisper.cpp
and openai/whisper -> build whisper-cli and whisper-quantize -> convert to ggml f16 -> quantize to q8_0 and q5_0 ->
conversion check: transcribe the same valid clips with transformers and with whisper-cli on every file.
Output: <root>/models/<run_name>-ggml/ with the .bin files and export_record.json (written last).

The check uses 25 CV dev + 25 FLEURS validation clips. It shows the files load and agree with the original model;
it is not an evaluation (Phase 4 evaluates on ASR-IndoCSC, which is never read here).

Run:  python export.py --root /content/drive/MyDrive/BeeRemember
Test: .venv/bin/python -m pytest model/export/scripts/test_export.py -v
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import jiwer
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# --- local imports (the notebook defines these in earlier cells instead) ---
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'eval' / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'train' / 'scripts'))
from normalize import normalize
from train import SAMPLE_RATE, load_audio, pick_rows, read_split, versions, write_json
# --- end local imports ---

# Pinned sources (checked 2026-12-07). whisper.cpp v1.9.6 is the latest release; openai/whisper is needed only
# for whisper/assets/mel_filters.npz, which the converter reads.
WHISPER_CPP = {'url': 'https://github.com/ggml-org/whisper.cpp', 'tag': 'v1.9.6',
               'commit': '96ec4d9823e9d0211944172da35f9f29134af990'}
OPENAI_WHISPER = {'url': 'https://github.com/openai/whisper', 'commit': '86098128c0b4f24f0e2aa2994de830614b474227'}
QUANT_TYPES = ['q8_0', 'q5_0']
# The same decoding as transformers' generate() default: greedy, no temperature fallback, and non-speech tokens
# such as "[MUSIC]" suppressed (-sns; transformers does this through generation_config.suppress_tokens).
CLI_DECODING = ['-l', 'id', '-bs', '1', '-bo', '1', '-nf', '-sns', '-nt']


# ---------- staging the Hugging Face model ----------

def same_tokenizer(final_dir, base_dir):
    """True if the fine-tuned model's tokenizer.json has the base model's vocab.json and added tokens.

    transformers 5 saves only tokenizer.json, but the converter reads vocab.json and added_tokens.json. Training does
    not change the tokenizer, so the base model's files are valid for the fine-tuned model if this check passes."""
    with open(os.path.join(final_dir, 'tokenizer.json'), encoding='utf8') as fh:
        tok = json.load(fh)
    with open(os.path.join(base_dir, 'vocab.json'), encoding='utf8') as fh:
        vocab = json.load(fh)
    with open(os.path.join(base_dir, 'added_tokens.json'), encoding='utf8') as fh:
        added = json.load(fh)
    final_added = {t['content']: t['id'] for t in tok.get('added_tokens', [])}
    return tok['model']['vocab'] == vocab and all(final_added.get(k) == v for k, v in added.items())


def stage(final_dir, base_dir, stage_dir):
    """A folder the converter can read: the fine-tuned weights and config, plus the base model's tokenizer files."""
    if not same_tokenizer(final_dir, base_dir):
        raise ValueError(f'tokenizer of {final_dir} differs from {base_dir}; cannot reuse vocab.json/added_tokens.json')
    os.makedirs(stage_dir, exist_ok=True)
    for name in ['config.json', 'generation_config.json', 'model.safetensors']:
        shutil.copy2(os.path.join(final_dir, name), os.path.join(stage_dir, name))
    for name in ['vocab.json', 'added_tokens.json']:
        shutil.copy2(os.path.join(base_dir, name), os.path.join(stage_dir, name))
    return stage_dir


# ---------- whisper.cpp ----------

def run(cmd, commands, log, cwd=None):
    """Run a command, keep it in `commands` for the record, fail loudly with its output."""
    commands.append(' '.join(str(c) for c in cmd))
    log('[export] $ ' + commands[-1])
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'command failed ({p.returncode}): {commands[-1]}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}')
    return p


def clone_at(url, commit, dest, commands, log):
    """Fetch exactly one commit (shallow) and check that HEAD is that commit."""
    head = lambda: subprocess.run(['git', '-C', dest, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if os.path.isdir(os.path.join(dest, '.git')) and head() == commit:
        log(f'[export] {dest} already at {commit}')
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    run(['git', 'init', '-q', dest], commands, log)
    run(['git', '-C', dest, 'fetch', '-q', '--depth', '1', url, commit], commands, log)
    run(['git', '-C', dest, 'checkout', '-q', 'FETCH_HEAD'], commands, log)
    if head() != commit:
        raise RuntimeError(f'{dest} is at {head()}, expected {commit}')
    return dest


def build_whisper_cpp(src, commands, log):
    """CPU-only build (like the phone) of whisper-cli and whisper-quantize. Returns the bin folder."""
    build = os.path.join(src, 'build')
    run(['cmake', '-S', src, '-B', build, '-DCMAKE_BUILD_TYPE=Release', '-DGGML_METAL=OFF', '-DGGML_CUDA=OFF',
         '-DWHISPER_BUILD_TESTS=OFF', '-DWHISPER_BUILD_SERVER=OFF'], commands, log)
    run(['cmake', '--build', build, '-j', str(os.cpu_count() or 2), '--config', 'Release',
         '--target', 'whisper-cli', 'whisper-quantize'], commands, log)
    return os.path.join(build, 'bin')


def convert(stage_dir, whisper_cpp, whisper_repo, out_dir, name, commands, log):
    """HF -> ggml f16 with whisper.cpp's converter (it always writes ggml-model.bin; we rename it)."""
    os.makedirs(out_dir, exist_ok=True)
    script = os.path.join(whisper_cpp, 'models', 'convert-h5-to-ggml.py')
    p = run([sys.executable, script, stage_dir, whisper_repo, out_dir], commands, log)
    dst = os.path.join(out_dir, name)
    os.replace(os.path.join(out_dir, 'ggml-model.bin'), dst)
    return dst, p.stdout.strip().splitlines()[-1:]


def quantize(bin_dir, src, dst, kind, commands, log):
    run([os.path.join(bin_dir, 'whisper-quantize'), src, dst, kind], commands, log)
    return dst


def cli_transcribe(bin_dir, model, wavs, commands, log):
    """Transcribe all wavs in one whisper-cli call (the model loads once). whisper-cli writes <wav>.txt per input.
    Returns (texts, model-load lines from stderr, seconds)."""
    for w in wavs:
        if os.path.exists(w + '.txt'):
            os.remove(w + '.txt')
    t0 = time.time()
    p = run([os.path.join(bin_dir, 'whisper-cli'), '-m', model, '-t', str(os.cpu_count() or 2), *CLI_DECODING,
             '-otxt', *wavs], commands, log)
    seconds = round(time.time() - t0, 1)
    texts = []
    for w in wavs:
        # No .txt means whisper-cli gave no output for that clip (e.g. shorter than 1 s); counted in the record.
        texts.append(open(w + '.txt', encoding='utf8').read().strip() if os.path.exists(w + '.txt') else None)
    load = [l for l in p.stderr.splitlines() if l.startswith('whisper_model_load:') or 'total size' in l]
    return texts, load, seconds


# ---------- the original model, as the reference ----------

def hf_transcribe(model_dir, audios, language, batch_size=8):
    """Greedy transcripts from the transformers model (the same model the ggml files were made from)."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device).eval()
    texts = []
    for i in range(0, len(audios), batch_size):
        feats = processor.feature_extractor(audios[i:i + batch_size], sampling_rate=SAMPLE_RATE,
                                            return_tensors='pt').input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats, language=language, task='transcribe')
        texts += [t.strip() for t in processor.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    return texts


def scores(refs, hyps):
    """WER/CER over normalize()d text (eval/normalization.md). A missing output counts as empty."""
    r = [normalize(t) for t in refs]
    h = [normalize(t or '') for t in hyps]
    return {'wer': round(jiwer.wer(r, h), 4), 'cer': round(jiwer.cer(r, h), 4)}


def same_as(hyps, ref_hyps):
    """Share of clips whose normalize()d transcript equals the reference transcript."""
    same = sum(normalize(a or '') == normalize(b or '') for a, b in zip(hyps, ref_hyps))
    return round(same / len(hyps), 4)


def sha256_big(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def tool_versions():
    out = versions()
    out['cmake'] = subprocess.run(['cmake', '--version'], capture_output=True, text=True).stdout.splitlines()[0]
    return out


# ---------- main ----------

def export(root, run_name='whisper-small-id-v1', base_model_dir='models/whisper-small', data_version='v1',
           per_source=25, seed=42, language='indonesian', work_dir='/content/export_work', force=False,
           code_sha256=None, log=print):
    t0 = time.time()
    final_dir = os.path.join(root, 'models', f'{run_name}-ggml')
    record_path = os.path.join(final_dir, 'export_record.json')
    if os.path.exists(record_path) and not force:
        log(f'[export] {final_dir} is already complete (export_record.json exists); nothing to do.')
        with open(record_path) as fh:
            return json.load(fh)

    model_dir = os.path.join(root, 'models', run_name)
    base_dir = os.path.join(root, base_model_dir)
    commands = []
    os.makedirs(work_dir, exist_ok=True)
    out = os.path.join(work_dir, 'out')
    shutil.rmtree(out, ignore_errors=True)

    # 1. Tools.
    whisper_cpp = clone_at(WHISPER_CPP['url'], WHISPER_CPP['commit'], os.path.join(work_dir, 'whisper.cpp'), commands, log)
    whisper_repo = clone_at(OPENAI_WHISPER['url'], OPENAI_WHISPER['commit'], os.path.join(work_dir, 'whisper'),
                            commands, log)
    bin_dir = build_whisper_cpp(whisper_cpp, commands, log)

    # 2. Convert and quantize.
    stage_dir = stage(model_dir, base_dir, os.path.join(work_dir, 'stage'))
    f16, convert_tail = convert(stage_dir, whisper_cpp, whisper_repo, out, f'ggml-{run_name}-f16.bin', commands, log)
    files = {'f16': f16}
    for kind in QUANT_TYPES:
        files[kind] = quantize(bin_dir, f16, os.path.join(out, f'ggml-{run_name}-{kind}.bin'), kind, commands, log)

    # 3. Conversion check on fixed valid clips (16 kHz wav, work dir only).
    data_dir = os.path.join(root, 'datasets', 'prepared', data_version)
    if 'indocsc' in os.path.abspath(data_dir).lower():
        raise ValueError('ASR-IndoCSC is the test set; it is never used here')
    valid = pick_rows(read_split(data_dir, 'valid'), per_source, seed)
    wav_dir = os.path.join(work_dir, 'wav')
    shutil.rmtree(wav_dir, ignore_errors=True)
    os.makedirs(wav_dir)
    audios, wavs = [], []
    for i, a in enumerate(valid.column('audio').to_pylist()):
        audios.append(load_audio(a['bytes'], a['path']))
        wavs.append(os.path.join(wav_dir, f'{i:03d}.wav'))
        sf.write(wavs[-1], audios[-1], SAMPLE_RATE, subtype='PCM_16')
    refs = valid.column('text').to_pylist()
    sources = valid.column('source').to_pylist()

    log('[export] transformers reference transcripts')
    hyps = {'hf': hf_transcribe(model_dir, audios, language)}
    file_info = {}
    for kind, path in files.items():
        log(f'[export] whisper-cli with {os.path.basename(path)}')
        hyps[kind], load_lines, seconds = cli_transcribe(bin_dir, path, wavs, commands, log)
        file_info[kind] = {'file': os.path.basename(path), 'bytes': os.path.getsize(path), 'sha256': sha256_big(path),
                           'load_lines': load_lines, 'cli_seconds_all_clips': seconds,
                           'clips_without_output': sum(t is None for t in hyps[kind])}

    check = {}
    for kind, h in hyps.items():
        check[kind] = {'all': scores(refs, h)}
        for s in sorted(set(sources)):
            idx = [i for i, x in enumerate(sources) if x == s]
            check[kind][s] = scores([refs[i] for i in idx], [h[i] for i in idx])
        if kind != 'hf':
            check[kind]['same_as_hf'] = same_as(h, hyps['hf'])
    fleurs = [i for i, s in enumerate(sources) if s == 'fleurs'][:3]   # FLEURS is CC-BY-4.0, so it may be quoted
    examples = [{'ref': refs[i], **{k: hyps[k][i] for k in hyps}} for i in fleurs]

    record = {
        'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
        'run_name': run_name, 'source_model_dir': model_dir, 'tokenizer_files_from': base_dir,
        'whisper_cpp': {**WHISPER_CPP, 'build': 'CPU only (GGML_METAL=OFF, GGML_CUDA=OFF)'},
        'openai_whisper': OPENAI_WHISPER, 'converter_last_line': convert_tail, 'files': file_info,
        'check': {'what': f'conversion check on {len(refs)} valid clips ({per_source} per source, seed {seed}), '
                          'greedy decoding; not an evaluation result',
                  'cli_decoding': CLI_DECODING, 'clips': len(refs), 'data_version': data_version,
                  'scores': check, 'examples_fleurs': examples},
        'commands': commands, 'versions': tool_versions(),
        'code_sha256': code_sha256 or {'export.py': sha256_big(__file__)},
        'seconds_taken': round(time.time() - t0),
    }

    # 4. Copy to Drive: .bin files first, the record last. A '.partial' folder is ours, so it is safe to replace.
    partial = final_dir + '.partial'
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(out, partial)
    write_json(os.path.join(partial, 'export_record.json'), record)
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)            # only reached with force=True
    os.rename(partial, final_dir)
    log(f'[export] done: {final_dir}')
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--work-dir', default='/content/export_work')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    export(args.root, work_dir=args.work_dir, force=args.force)


if __name__ == '__main__':
    main()
