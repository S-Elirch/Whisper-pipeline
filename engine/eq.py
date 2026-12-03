"""
eq.py — 参数 EQ（RBJ 双二阶），供 space_chain / UI 共用；前端画的曲线用同一套公式。

段类型：bell（峰值）、lowshelf、highshelf、highpass、lowpass（后两种 12 dB/oct，Q 控制拐点处的形状）。
段格式（dict）：{"type": "bell", "f": 325.6, "g": 2.37, "q": 1.66, "on": true}

命令行写法：  bell:325.6:2.37:1.66,highshelf:4100:3.2:0.71,highpass:60:0:0.71
"""
from __future__ import annotations

import numpy as np
from scipy import signal

TYPES = ("bell", "lowshelf", "highshelf", "highpass", "lowpass")
MAX_BANDS = 8


def clean(bands) -> list[dict]:
    """校验并夹紧参数；只保留开启且有实际作用的段。"""
    out = []
    for b in (bands or [])[:MAX_BANDS]:
        t = str(b.get("type", "bell"))
        if t not in TYPES or not b.get("on", True):
            continue
        f = float(np.clip(float(b.get("f", 1000)), 10, 22000))
        g = float(np.clip(float(b.get("g", 0)), -24, 24))
        q = float(np.clip(float(b.get("q", 0.71)), 0.05, 30))
        if t in ("bell", "lowshelf", "highshelf") and abs(g) < 0.01:
            continue
        out.append({"type": t, "f": f, "g": g, "q": q, "on": True})
    return out


def biquad(t: str, f: float, g: float, q: float, sr: int) -> np.ndarray:
    """返回一节 sos：[b0, b1, b2, 1, a1, a2]。"""
    f = min(f, 0.49 * sr)
    w0 = 2 * np.pi * f / sr
    c, s = np.cos(w0), np.sin(w0)
    al = s / (2 * q)
    A = 10 ** (g / 40)
    sA = np.sqrt(A)
    if t == "bell":
        b = [1 + al * A, -2 * c, 1 - al * A]
        a = [1 + al / A, -2 * c, 1 - al / A]
    elif t == "lowshelf":
        b = [A * ((A + 1) - (A - 1) * c + 2 * sA * al), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - 2 * sA * al)]
        a = [(A + 1) + (A - 1) * c + 2 * sA * al, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - 2 * sA * al]
    elif t == "highshelf":
        b = [A * ((A + 1) + (A - 1) * c + 2 * sA * al), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - 2 * sA * al)]
        a = [(A + 1) - (A - 1) * c + 2 * sA * al, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - 2 * sA * al]
    elif t == "highpass":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + al, -2 * c, 1 - al]
    elif t == "lowpass":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        a = [1 + al, -2 * c, 1 - al]
    else:
        raise ValueError(t)
    return np.r_[np.array(b) / a[0], 1.0, np.array(a[1:]) / a[0]]


def design(bands, sr: int) -> np.ndarray | None:
    bs = clean(bands)
    if not bs:
        return None
    return np.vstack([biquad(b["type"], b["f"], b["g"], b["q"], sr) for b in bs])


def apply(x: np.ndarray, sr: int, bands) -> np.ndarray:
    sos = design(bands, sr)
    return x if sos is None else signal.sosfilt(sos, x, axis=0)


def response_db(bands, sr: int, freqs: np.ndarray) -> np.ndarray:
    sos = design(bands, sr)
    if sos is None:
        return np.zeros(len(freqs))
    _, h = signal.sosfreqz(sos, worN=np.asarray(freqs, float), fs=sr)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def parse(spec: str) -> list[dict]:
    out = []
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        bits = part.split(":")
        t, f, g, q = (bits + ["1000", "0", "0.71"][len(bits) - 1:])[:4]
        out.append({"type": t.strip(), "f": float(f), "g": float(g), "q": float(q), "on": True})
    return clean(out)


def label(bands) -> str:
    """简短描述，用于日志。"""
    short = {"bell": "B", "lowshelf": "LS", "highshelf": "HS", "highpass": "HP", "lowpass": "LP"}
    return " ".join(f"{short[b['type']]}{b['f']:.0f}" + (f"{b['g']:+.1f}" if b["type"] not in ("highpass", "lowpass") else "") for b in clean(bands))
