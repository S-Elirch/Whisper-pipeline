"""timbre_dist.py — 音色距离（与对话中的分析同一算法）

MFCC c1–c13（60–8000 Hz，有声段）的均值与标准差，距离 = sqrt(Σ(Δμ)² + 0.5·Σ(Δσ)²)。
大致尺度：同一声音换一句通常只差几个单位，不同声线差得明显更多（具体数值随录音而变，只作相对比较）。
另给 LPC 共振峰 F1–F4 中位数（16 kHz 重采样，阶数 18）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.linalg import solve_toeplitz


def _read(p: Path):
    try:
        import soundfile as sf

        x, sr = sf.read(str(p), dtype="float64", always_2d=True)
        return x.mean(axis=1), int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, x = wavfile.read(str(p))
        if x.dtype.kind == "i":
            x = x.astype(np.float64) / float(2 ** (8 * x.dtype.itemsize - 1))
        x = np.asarray(x, dtype=np.float64)
        return (x.mean(axis=1) if x.ndim > 1 else x), int(sr)


def _frames(x, sr, win=0.025, hop=0.010):
    w, h = int(win * sr), int(hop * sr)
    n = 1 + max(0, (len(x) - w) // h)
    return x[np.arange(w)[None, :] + h * np.arange(n)[:, None]]


def _active(F, rel=-35):
    e = 10 * np.log10(np.mean(F**2, axis=1) + 1e-20)
    return e > e.max() + rel


def _melfb(sr, nfft, nm=40, fmin=60, fmax=8000):
    m = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    im = lambda v: 700 * (10 ** (v / 2595) - 1)  # noqa: E731
    pts = im(np.linspace(m(fmin), m(min(fmax, sr / 2)), nm + 2))
    b = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((nm, nfft // 2 + 1))
    for i in range(nm):
        a, c, d = b[i], b[i + 1], b[i + 2]
        fb[i, a:c] = (np.arange(a, c) - a) / max(c - a, 1)
        fb[i, c:d] = (d - np.arange(c, d)) / max(d - c, 1)
    return fb


def _formants(x, sr, order=18):
    y = signal.resample_poly(x, 16000, sr) if sr != 16000 else x
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    F = _frames(y, 16000)
    F = F[_active(F, -30)]
    W = np.hamming(F.shape[1])
    out = []
    for fr in F[::2]:
        fr = fr * W
        r = np.correlate(fr, fr, "full")[len(fr) - 1 : len(fr) + order]
        if r[0] <= 0:
            continue
        try:
            a = solve_toeplitz(r[:order], -r[1 : order + 1])
        except Exception:
            continue
        rt = np.roots(np.r_[1, a])
        rt = rt[np.imag(rt) > 0]
        fq = np.angle(rt) * 16000 / (2 * np.pi)
        bw = -np.log(np.abs(rt)) * 16000 / np.pi
        fq = np.sort(fq[(bw < 400) & (fq > 200) & (fq < 5000)])
        if len(fq) >= 4:
            out.append(fq[:4])
    return np.median(np.array(out), axis=0) if out else np.full(4, np.nan)


def features_array(x: np.ndarray, sr: int) -> dict:
    x = x / (np.max(np.abs(x)) + 1e-12)
    F = _frames(x, sr)
    F = F[_active(F)]
    nfft = 2048
    P = np.abs(np.fft.rfft(F * np.hanning(F.shape[1]), nfft)) ** 2
    M = np.log(P @ _melfb(sr, nfft).T + 1e-12)
    C = dct(M, type=2, norm="ortho", axis=1)[:, 1:14]
    return {"mu": C.mean(axis=0), "sd": C.std(axis=0), "fm": _formants(x, sr)}


def features_file(p: Path) -> dict:
    x, sr = _read(p)
    return features_array(x, sr)


def mfcc_dist(a: dict, b: dict) -> float:
    return float(np.sqrt(np.sum((a["mu"] - b["mu"]) ** 2) + 0.5 * np.sum((a["sd"] - b["sd"]) ** 2)))
