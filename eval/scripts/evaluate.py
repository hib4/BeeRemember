"""Score every model on the ASR-IndoCSC test set, clean and with cafeteria noise (Phase 4, step 2).

One run = one model x one condition (eval/configs/indocsc_v1.json). Each finished run is saved on Drive and skipped
the next time, so after a disconnect, running again only redoes the run that was cut off:
    <root>/eval/indocsc_v1/runs/<model>__<condition>/hyps.json     transcripts (Drive only: they are of IndoCSC audio)
    <root>/eval/indocsc_v1/runs/<model>__<condition>/record.json   scores, timing, hardware, command (no text)

Engines, both greedy with the language forced to Indonesian:
- hf:  transformers on the GPU, the same decoding as Phase 3's reference (model.generate, num_beams 1).
- cpp: whisper.cpp v1.9.6 built with CUDA, whisper-cli with the Phase 3 flags. The phone runs whisper.cpp's CPU
       code, so a CPU run (-ng) on a fixed 50-segment subset checks that CPU and GPU give the same transcripts.

Audio: each segment is cut from its speaker's WAV by its timestamps and padded with silence to 1 s (whisper.cpp
gives no output below 1 s). Segments of speaker '0' (not the file's speaker) are skipped. Noise conditions mix in
DEMAND cafeteria noise (noise.py) at a fixed SNR; every model gets exactly the same 16-bit samples.

Run:  python evaluate.py --root /content/drive/MyDrive/BeeRemember
Test: .venv/bin/python -m pytest eval/scripts/test_evaluate.py -v
"""
import argparse
import collections
import datetime
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import soundfile as sf
import torch
from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

# --- local imports (the notebook defines these in earlier cells instead) ---
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'model' / 'export' / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'model' / 'train' / 'scripts'))
from normalize import normalize
from wer import score
from indocsc import find_zip, sha256_file, write_json
from noise import DEMAND_PCAFETER, clip_rng, fetch_noise, from_int16, mix, to_int16
from export import CLI_DECODING, WHISPER_CPP, clone_at, run
from train import versions
# --- end local imports ---

SR = 16000


# ---------- test set and audio ----------

def load_segments(root, cfg):
    """Segments to transcribe (manifest order), the number skipped by speaker, and the manifest's SHA-256."""
    path = os.path.join(root, 'eval', cfg['testset'], 'manifest.json')
    with open(path, encoding='utf-8') as fh:
        manifest = json.load(fh)
    keep = [s for s in manifest if s['speaker'] not in cfg['skip_speakers']]
    return keep, len(manifest) - len(keep), sha256_file(path)


def load_clips(root, segments, min_seconds, log=print):
    """clip_id -> (16-bit samples padded to min_seconds, number of real samples). Each WAV is read once."""
    clips, min_len = {}, int(round(min_seconds * SR))
    by_wav = collections.defaultdict(list)
    for s in segments:
        by_wav[s['wav']].append(s)
    with zipfile.ZipFile(find_zip(os.path.join(root, 'datasets', 'indocsc'))) as zf:
        for wav, segs in by_wav.items():
            audio, sr = sf.read(io.BytesIO(zf.read(wav)), dtype='int16')
            if sr != SR or audio.ndim != 1:
                raise RuntimeError(f'{wav}: expected {SR} Hz mono, got {sr} Hz, shape {audio.shape}')
            for s in segs:
                x = audio[int(round(s['start'] * SR)):int(round(s['end'] * SR))]
                clips[s['clip_id']] = (np.pad(x, (0, max(0, min_len - len(x)))), len(x))
    log(f'[eval] {len(clips)} clips from {len(by_wav)} wav files')
    return clips


def condition_audio(clips, snr_db, noise):
    """clip_id -> 16-bit samples for one condition: the clean clip, or the clip with noise at snr_db."""
    if snr_db is None:
        return {k: x for k, (x, _) in clips.items()}
    return {k: to_int16(mix(from_int16(x), noise, snr_db, clip_rng(k), speech_samples=n))
            for k, (x, n) in clips.items()}


# ---------- engines ----------

def hf_transcribe(model_dir, fallback_dir, audios, language, batch_size, log=print):
    """Greedy transformers transcripts of 16-bit clips. A model without generation_config.json (e.g. cahya's,
    made with transformers 4.26) gets the one of fallback_dir (openai/whisper-small): language ids and the
    suppressed tokens come from there. Returns texts and what the record needs."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device).eval()
    gc_dir = model_dir if os.path.exists(os.path.join(model_dir, 'generation_config.json')) else fallback_dir
    model.generation_config = GenerationConfig.from_pretrained(gc_dir)
    model.generation_config.num_beams, model.generation_config.do_sample = 1, False
    load_seconds = time.time() - t0
    texts, t0 = [], time.time()
    for i in range(0, len(audios), batch_size):
        batch = [from_int16(a) for a in audios[i:i + batch_size]]
        feats = processor.feature_extractor(batch, sampling_rate=SR, return_tensors='pt').input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats, language=language, task='transcribe')
        texts += [t.strip() for t in processor.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    info = {'device': device, 'dtype': str(next(model.parameters()).dtype), 'batch_size': batch_size,
            'generation_config_from': gc_dir, 'load_seconds': round(load_seconds, 1)}
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    return texts, time.time() - t0, info


def build_whisper_cpp(src, cuda, cuda_arch, commands, log):
    """whisper-cli with CUDA (GPU on, unless -ng) or CPU only. Returns the bin folder and the cmake flags."""
    build = os.path.join(src, 'build-cuda' if cuda else 'build-cpu')
    cli = os.path.join(build, 'bin', 'whisper-cli')
    flags = ['-DCMAKE_BUILD_TYPE=Release', '-DGGML_METAL=OFF', '-DWHISPER_BUILD_TESTS=OFF',
             '-DWHISPER_BUILD_SERVER=OFF']
    if cuda:
        flags += ['-DGGML_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}']
        if not shutil.which('nvcc') and os.path.exists('/usr/local/cuda/bin/nvcc'):
            flags.append('-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc')   # Colab: nvcc is not on PATH
    else:
        flags.append('-DGGML_CUDA=OFF')
    if not os.path.exists(cli):
        run(['cmake', '-S', src, '-B', build, *flags], commands, log)
        run(['cmake', '--build', build, '-j', str(os.cpu_count() or 2), '--config', 'Release',
             '--target', 'whisper-cli'], commands, log)
    return os.path.dirname(cli), flags


def write_wavs(audio, wav_dir):
    """Write each clip as a 16-bit WAV (once per condition). Returns the paths in the order of `audio`."""
    os.makedirs(wav_dir, exist_ok=True)
    paths = []
    for k, x in audio.items():
        p = os.path.join(wav_dir, k + '.wav')
        if not os.path.exists(p):
            sf.write(p, x, SR, subtype='PCM_16')
        paths.append(p)
    return paths


def cli_transcribe(bin_dir, model, wavs, extra, log):
    """One whisper-cli call for all wavs (the model loads once); it writes <wav>.txt for each. Returns texts, seconds,
    the command (wav list shortened) and the lines that show the model and the backend (GPU or CPU)."""
    for w in wavs:
        if os.path.exists(w + '.txt'):
            os.remove(w + '.txt')
    cmd = [os.path.join(bin_dir, 'whisper-cli'), '-m', model, '-t', str(os.cpu_count() or 2), *extra,
           *CLI_DECODING, '-otxt']
    shown = ' '.join(cmd) + f' <{len(wavs)} wav files in {os.path.dirname(wavs[0])}/>'
    log('[eval] $ ' + shown)
    t0 = time.time()
    # whisper.cpp prints and writes text token by token, so a character made of several bytes can be cut in half
    # (seen on Colab: a transcript with broken UTF-8). Broken bytes become U+FFFD, as in the transformers tokenizer,
    # which decodes with errors='replace' too; normalize() then turns U+FFFD into a space.
    p = subprocess.run(cmd + wavs, capture_output=True, text=True, errors='replace')
    seconds = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f'whisper-cli failed ({p.returncode})\n{p.stderr[-3000:]}')
    texts = [open(w + '.txt', encoding='utf8', errors='replace').read().strip() if os.path.exists(w + '.txt')
             else None for w in wavs]
    keys = ('whisper_model_load:', 'use gpu', 'CUDA', 'system_info', 'whisper_backend_init')
    lines = list(dict.fromkeys(l.strip() for l in p.stderr.splitlines() if any(k in l for k in keys)))
    return texts, seconds, shown, lines[:40]


# ---------- runs ----------

def hardware():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    return {'gpu': gpu, 'cpu_count': os.cpu_count(), 'platform': platform.platform(),
            'cpu': platform.processor() or platform.machine()}


def weights_sha256(path):
    """SHA-256 of a ggml file, or of the weights file of a transformers model folder."""
    if os.path.isfile(path):
        return os.path.basename(path), sha256_file(path)
    for name in ['model.safetensors', 'pytorch_model.bin']:
        if os.path.exists(os.path.join(path, name)):
            return name, sha256_file(os.path.join(path, name))
    raise FileNotFoundError(f'no weights file in {path}')


def scores_by_speaker(segments, refs, hyps):
    out = {'all': score(refs, hyps)}
    for spk in sorted({s['speaker'] for s in segments}):
        idx = [i for i, s in enumerate(segments) if s['speaker'] == spk]
        out[spk] = score([refs[i] for i in idx], [hyps[i] for i in idx])
    return out


def save_run(run_dir, hyps, record):
    """hyps.json first, record.json last, via a '.partial' folder (ours, safe to replace)."""
    partial = run_dir + '.partial'
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    write_json(os.path.join(partial, 'hyps.json'), hyps)
    write_json(os.path.join(partial, 'record.json'), record)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.rename(partial, run_dir)


def evaluate(root, cfg, work_dir='/content/eval_work', cuda=True, noise_spec=DEMAND_PCAFETER, only_models=None,
             code_sha256=None, log=print):
    """Run every model x condition that has no record yet, then the CPU check. Returns the summary rows."""
    runs_dir = os.path.join(root, 'eval', cfg['testset'], 'runs')
    models = [m for m in cfg['models'] if only_models is None or m['name'] in only_models]
    segments, skipped, manifest_sha = load_segments(root, cfg)
    refs = [s['text'] for s in segments]
    ids = [s['clip_id'] for s in segments]
    todo = [(m, c) for c in cfg['conditions'] for m in models
            if not os.path.exists(os.path.join(runs_dir, f'{m["name"]}__{c["name"]}', 'record.json'))]
    cpp_models = [m for m in models if m['engine'] == 'cpp']
    check_todo = [m for m in cpp_models
                  if not os.path.exists(os.path.join(runs_dir, f'{m["name"]}__cpu_check', 'record.json'))]
    log(f'[eval] {len(segments)} segments ({skipped} skipped by speaker); {len(todo)} runs and '
        f'{len(check_todo)} CPU checks to do')
    if todo or check_todo:
        clips = load_clips(root, segments, cfg['min_seconds'], log)
        speech_s = sum(n for _, n in clips.values()) / SR
        fed_s = sum(len(x) for x, _ in clips.values()) / SR
    commands, cache = [], {}

    def whisper_cpp(use_cuda):
        key = 'cuda' if use_cuda else 'cpu'
        if key not in cache:
            src = clone_at(WHISPER_CPP['url'], WHISPER_CPP['commit'], os.path.join(work_dir, 'whisper.cpp'),
                           commands, log)
            cache[key] = build_whisper_cpp(src, use_cuda, cfg.get('whisper_cpp_cuda_arch', '75'), commands, log)
        return cache[key]

    def audio_for(cond):
        if cond['name'] not in cache:
            noise = None
            if cond['snr_db'] is not None:
                if 'noise' not in cache:
                    cache['noise'] = fetch_noise(os.path.join(work_dir, 'noise'), noise_spec, log)
                noise = cache['noise']
            for k in [c['name'] for c in cfg['conditions'] if c['name'] in cache]:
                del cache[k]                    # keep one condition's audio in memory at a time
            cache[cond['name']] = condition_audio(clips, cond['snr_db'], noise)
        return cache[cond['name']]

    base = {'testset': {'name': cfg['testset'], 'manifest_sha256': manifest_sha, 'segments_transcribed': len(segments),
                        'segments_skipped_speaker': skipped, 'skip_speakers': cfg['skip_speakers'],
                        'padded_to_seconds': cfg['min_seconds']},
            'hardware': hardware(), 'versions': versions(), 'code_sha256': code_sha256, 'config': cfg}

    for m, c in todo:
        name = f'{m["name"]}__{c["name"]}'
        log(f'[eval] run {name}')
        t0 = time.time()
        audio = audio_for(c)
        path = os.path.join(root, m['path'])
        weights, wsha = weights_sha256(path)
        if m['engine'] == 'hf':
            hyps, seconds, info = hf_transcribe(path, os.path.join(root, cfg['generation_config_fallback']),
                                                [audio[k] for k in ids], cfg['language'], cfg['hf_batch_size'], log)
        else:
            bin_dir, flags = whisper_cpp(cuda)
            wavs = write_wavs({k: audio[k] for k in ids}, os.path.join(work_dir, 'wav', c['name']))
            hyps, seconds, shown, lines = cli_transcribe(bin_dir, path, wavs, [], log)
            info = {'command': shown, 'backend_lines': lines, 'whisper_cpp': WHISPER_CPP, 'cmake_flags': flags,
                    'gpu': cuda}
        empty_ref = [i for i, r in enumerate(refs) if not normalize(r)]
        record = {
            'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'model': {**m, 'weights_file': weights, 'weights_sha256': wsha},
            'condition': {**c, 'noise': ({k: noise_spec[k] for k in ['record', 'file', 'member', 'sha256', 'license']}
                                         if c['snr_db'] is not None else None)},
            'decoding': {'greedy': True, 'language': cfg['language'], 'cli_flags': CLI_DECODING},
            'scores': scores_by_speaker(segments, refs, hyps),
            'missing_outputs': sum(h is None for h in hyps),
            'outputs_with_broken_utf8': sum('\ufffd' in (h or '') for h in hyps),
            'empty_ref_with_output': sum(bool(normalize(hyps[i] or '')) for i in empty_ref),
            'audio_seconds_speech': round(speech_s, 1), 'audio_seconds_fed': round(fed_s, 1),
            'processing_seconds': round(seconds, 1), 'rtf': round(seconds / fed_s, 4),
            'engine': m['engine'], 'engine_info': info, **base, 'seconds_taken': round(time.time() - t0)}
        save_run(os.path.join(runs_dir, name), dict(zip(ids, hyps)), record)
        log(f'[eval] {name}: WER {record["scores"]["all"].get("wer")}, RTF {record["rtf"]}')

    # CPU check: the same clean clips through whisper.cpp's CPU code (-ng), compared with the GPU run.
    chk = cfg['cpu_check']
    for m in check_todo:
        gpu_dir = os.path.join(runs_dir, f'{m["name"]}__{chk["condition"]}')
        if not os.path.exists(os.path.join(gpu_dir, 'record.json')):
            log(f'[eval] CPU check for {m["name"]} needs its {chk["condition"]} run first; not run')
            continue
        with open(os.path.join(gpu_dir, 'hyps.json'), encoding='utf-8') as fh:
            gpu_hyps = json.load(fh)
        rng = np.random.default_rng(chk['seed'])
        pick = sorted(rng.choice(len(ids), size=min(chk['segments'], len(ids)), replace=False).tolist())
        sub = [ids[i] for i in pick]
        t0 = time.time()
        audio = audio_for(next(c for c in cfg['conditions'] if c['name'] == chk['condition']))
        bin_dir, flags = whisper_cpp(cuda)
        wavs = write_wavs({k: audio[k] for k in sub}, os.path.join(work_dir, 'wav', 'cpu_check'))
        hyps, seconds, shown, lines = cli_transcribe(bin_dir, os.path.join(root, m['path']), wavs, ['-ng'], log)
        same = sum(normalize(a or '') == normalize(gpu_hyps[k] or '') for k, a in zip(sub, hyps))
        sub_refs = [refs[i] for i in pick]
        fed = sum(len(audio[k]) for k in sub) / SR
        record = {
            'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
            'model': m, 'what': f'{len(sub)} {chk["condition"]} segments (seed {chk["seed"]}) through whisper-cli '
                                f'with -ng (CPU), compared with the GPU run of the same build',
            'clip_ids': sub, 'same_text_as_gpu': same, 'same_share': round(same / len(sub), 4),
            'scores_cpu': score(sub_refs, hyps), 'scores_gpu': score(sub_refs, [gpu_hyps[k] for k in sub]),
            'processing_seconds_cpu': round(seconds, 1), 'audio_seconds_fed': round(fed, 1),
            'rtf_cpu': round(seconds / fed, 4), 'command': shown, 'backend_lines': lines, 'cmake_flags': flags,
            **base, 'seconds_taken': round(time.time() - t0)}
        save_run(os.path.join(runs_dir, f'{m["name"]}__cpu_check'), dict(zip(sub, hyps)), record)
        log(f'[eval] CPU check {m["name"]}: {same}/{len(sub)} same as GPU')

    if commands:
        log('[eval] build commands: ' + json.dumps(commands, indent=1))
    return summary(root, cfg)


def summary(root, cfg):
    """One row per model x condition (and CPU check) with the numbers from its record, or 'not run'."""
    runs_dir = os.path.join(root, 'eval', cfg['testset'], 'runs')
    rows = []
    for c in cfg['conditions']:
        for m in cfg['models']:
            p = os.path.join(runs_dir, f'{m["name"]}__{c["name"]}', 'record.json')
            if not os.path.exists(p):
                rows.append({'model': m['name'], 'condition': c['name'], 'status': 'not run'})
                continue
            with open(p) as fh:
                r = json.load(fh)
            a = r['scores']['all']
            rows.append({'model': m['name'], 'condition': c['name'], 'status': 'done', 'wer': a.get('wer'),
                         'cer': a.get('cer'), 'S': a.get('substitutions'), 'D': a.get('deletions'),
                         'I': a.get('insertions'), 'ref_words': a.get('ref_words'), 'scored': a.get('pairs_scored'),
                         'empty_ref': a.get('pairs_empty_ref'), 'missing': r['missing_outputs'],
                         'rtf': r['rtf'], 'processing_s': r['processing_seconds'], 'date_utc': r['date_utc'],
                         'per_speaker_wer': {k: v.get('wer') for k, v in r['scores'].items() if k != 'all'}})
    for m in cfg['models']:
        p = os.path.join(runs_dir, f'{m["name"]}__cpu_check', 'record.json')
        if m['engine'] == 'cpp':
            if os.path.exists(p):
                with open(p) as fh:
                    r = json.load(fh)
                rows.append({'model': m['name'], 'condition': 'cpu_check', 'status': 'done',
                             'same_as_gpu': f'{r["same_text_as_gpu"]}/{len(r["clip_ids"])}',
                             'wer_cpu': r['scores_cpu'].get('wer'), 'wer_gpu': r['scores_gpu'].get('wer'),
                             'rtf_cpu': r['rtf_cpu'], 'date_utc': r['date_utc']})
            else:
                rows.append({'model': m['name'], 'condition': 'cpu_check', 'status': 'not run'})
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--root', required=True)
    p.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs' / 'indocsc_v1.json'))
    p.add_argument('--work-dir', default='/content/eval_work')
    p.add_argument('--cpu', action='store_true', help='build whisper.cpp without CUDA')
    args = p.parse_args()
    with open(args.config) as fh:
        config = json.load(fh)
    for row in evaluate(args.root, config, work_dir=args.work_dir, cuda=not args.cpu):
        print(row)
