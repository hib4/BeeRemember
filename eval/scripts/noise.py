"""Background noise for the Phase 4 noise condition: DEMAND cafeteria noise mixed into speech at a fixed SNR.

Noise: DEMAND (Thiemann, Ito, Vincent 2013), environment PCAFETER (busy office cafeteria), 16 kHz version,
Zenodo record 1227121, license CC BY-SA 3.0. One channel (ch01, 300 s) is used. The mixed audio is never saved
outside the Colab work folder and never shared (ASR-IndoCSC's license, see docs/decisions.md).

Test: .venv/bin/python -m pytest eval/scripts/test_noise.py -v
"""
import hashlib
import io
import os
import urllib.request
import zipfile
import zlib

import numpy as np
import soundfile as sf

# Checked 2026-12-07: downloaded and hashed; the zip holds PCAFETER/ch01.wav ... ch16.wav (16 kHz, PCM_16, 300 s).
DEMAND_PCAFETER = {'url': 'https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1',
                   'file': 'PCAFETER_16k.zip', 'bytes': 107431494,
                   'sha256': '89be7194b83cd583c4b12f4bf7c19e9cf0e612b95312e9f4aedc968cd811bcd5',
                   'member': 'PCAFETER/ch01.wav', 'license': 'CC BY-SA 3.0', 'record': 'zenodo.org/records/1227121'}


def fetch_noise(dest_dir, spec=DEMAND_PCAFETER, log=print):
    """Download the noise zip once (kept in dest_dir), check its SHA-256, return the channel as float32 at 16 kHz."""
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, spec['file'])
    if not os.path.exists(path):
        log(f'[noise] downloading {spec["url"]}')
        urllib.request.urlretrieve(spec['url'], path + '.partial')
        os.rename(path + '.partial', path)
    with open(path, 'rb') as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    if sha != spec['sha256']:
        raise RuntimeError(f'{path} has SHA-256 {sha}, expected {spec["sha256"]}')
    with zipfile.ZipFile(path) as zf:
        noise, sr = sf.read(io.BytesIO(zf.read(spec['member'])), dtype='float32')
    if sr != 16000 or noise.ndim != 1:
        raise RuntimeError(f'{spec["member"]}: expected 16 kHz mono, got {sr} Hz, shape {noise.shape}')
    return noise


def clip_rng(clip_id):
    """A random generator that depends only on the clip: every model and every SNR gets the same noise excerpt."""
    return np.random.default_rng(zlib.crc32(clip_id.encode('utf-8')))


def power(x):
    return float(np.mean(np.square(x, dtype=np.float64)))


def mix(speech, noise, snr_db, rng, speech_samples=None):
    """speech + a random excerpt of noise, scaled so that power(speech) / power(scaled noise) = 10^(snr_db/10).

    The speech power is measured over the first `speech_samples` samples (the segment without any padding added
    after it). If the sum would clip, speech and noise are scaled down together, which keeps the SNR."""
    n = len(speech)
    if len(noise) < n:
        raise ValueError(f'noise ({len(noise)} samples) is shorter than the speech ({n})')
    start = int(rng.integers(0, len(noise) - n + 1))
    excerpt = noise[start:start + n].astype(np.float64)
    ps, pn = power(speech[:speech_samples]), power(excerpt)
    if ps == 0 or pn == 0:
        raise ValueError('speech or noise excerpt is silent; SNR is undefined')
    scaled = excerpt * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    out = speech.astype(np.float64) + scaled
    peak = np.max(np.abs(out))
    if peak > 0.999:
        out *= 0.999 / peak
    return out.astype(np.float32)


def to_int16(x):
    """float audio -> 16-bit samples. Clips are kept as 16-bit, as written to WAV for whisper.cpp, so every engine
    gets exactly the same samples (whisper.cpp reads them as sample / 32768, like from_int16)."""
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)


def from_int16(x):
    return x.astype(np.float32) / 32768
