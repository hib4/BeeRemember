"""Tests for noise.py: the SNR of a mix is the one asked for, and the same clip always gets the same noise.

Run: .venv/bin/python -m pytest eval/scripts/test_noise.py -v
"""
import hashlib
import io
import zipfile

import numpy as np
import pytest
import soundfile as sf

import noise


def snr_db(speech, mixed):
    return 10 * np.log10(noise.power(speech) / noise.power(mixed.astype(np.float64) - speech))


def signals():
    rng = np.random.default_rng(0)
    speech = (0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.float32)
    return speech, (0.02 * rng.standard_normal(160000)).astype(np.float32)


@pytest.mark.parametrize('target', [10, 0, -5])
def test_mix_has_the_target_snr(target):
    speech, n = signals()
    mixed = noise.mix(speech, n, target, noise.clip_rng('clip_a'))
    assert abs(snr_db(speech, mixed) - target) < 0.01


def test_clipping_is_avoided_without_changing_the_snr():
    speech, n = signals()
    loud = speech * 9.0                              # peak 0.9: speech + noise at 0 dB would pass 1.0
    mixed = noise.mix(loud, n, 0, noise.clip_rng('clip_a'))
    # The same mix done by hand, without the clipping guard: same excerpt, scaled to 0 dB.
    rng = noise.clip_rng('clip_a')
    start = int(rng.integers(0, len(n) - len(loud) + 1))
    excerpt = n[start:start + len(loud)].astype(np.float64)
    unclipped = loud + excerpt * np.sqrt(noise.power(loud) / noise.power(excerpt))
    assert np.max(np.abs(unclipped)) > 1.0 and np.max(np.abs(mixed)) <= 0.999
    k = 0.999 / np.max(np.abs(unclipped))            # speech and noise scaled by the same k: the SNR stays 0 dB
    assert np.allclose(mixed, k * unclipped, atol=1e-6)


def test_speech_power_ignores_padding():
    speech, n = signals()
    padded = np.concatenate([speech, np.zeros(16000, np.float32)])
    mixed = noise.mix(padded, n, 10, noise.clip_rng('x'), speech_samples=len(speech))
    assert abs(10 * np.log10(noise.power(speech) / noise.power(mixed - padded)) - 10) < 0.01


def test_same_clip_same_excerpt_for_every_snr():
    speech, n = signals()
    a10 = noise.mix(speech, n, 10, noise.clip_rng('clip_a')) - speech
    a0 = noise.mix(speech, n, 0, noise.clip_rng('clip_a')) - speech
    b10 = noise.mix(speech, n, 10, noise.clip_rng('clip_b')) - speech
    assert np.allclose(a0, a10 * 10 ** 0.5, atol=1e-6)          # same excerpt, 10 dB louder
    assert not np.allclose(a10, b10)


def test_int16_round_trip():
    samples = np.array([0, 1, -1, 16384, -32768, 32767], np.int16)
    assert np.array_equal(noise.to_int16(noise.from_int16(samples)), samples)
    assert noise.to_int16(np.array([1.5, -1.5], np.float32)).tolist() == [32767, -32768]   # clipped, not wrapped


def test_fetch_noise_checks_the_sha(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, np.float32), 16000, format='WAV', subtype='PCM_16')
    path = tmp_path / 'n.zip'
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('PCAFETER/ch01.wav', buf.getvalue())
    spec = {**noise.DEMAND_PCAFETER, 'file': 'n.zip', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    assert len(noise.fetch_noise(str(tmp_path), spec)) == 16000
    with pytest.raises(RuntimeError, match='SHA-256'):
        noise.fetch_noise(str(tmp_path), {**spec, 'sha256': '0' * 64})
