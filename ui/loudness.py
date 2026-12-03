"""
loudness.py — 积分响度（ITU-R BS.1770-4 / EBU R128）

    integrated_lufs(x, sr) -> float | None   # x: (n,) 或 (n, ch)
    sample_peak_db(x) -> float

K 计权按任意采样率设计（与 libebur128 相同的双线性变换参数），
400 ms 块、75% 重叠，绝对门限 -70 LUFS、相对门限 -10 LU。左右声道权重均为 1。
全是静音或太短时返回 None。
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def k_weighting(sr: int):
    # 第一级：高搁架（头部效应）
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0])
    # 第二级：RLB 高通
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    d = 1 + K / Q + K * K
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2 * (K * K - 1) / d, (1 - K / Q + K * K) / d])
    return (b1, a1), (b2, a2)


def integrated_lufs(x: np.ndarray, sr: int) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] < int(0.4 * sr):
        return None
    (b1, a1), (b2, a2) = k_weighting(sr)
    y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)
    blk, hop = int(round(0.4 * sr)), int(round(0.1 * sr))
    n = 1 + (y.shape[0] - blk) // hop
    # 每块、每声道的均方（用累积和，避免逐块循环）
    c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y * y, axis=0)])
    starts = np.arange(n) * hop
    z = (c[starts + blk] - c[starts]) / blk  # (n, ch)
    zs = z.sum(axis=1)
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(zs)
    g = lj > -70.0
    if not g.any():
        return None
    rel = -0.691 + 10 * np.log10(zs[g].mean()) - 10.0
    g &= lj > rel
    if not g.any():
        return None
    return float(-0.691 + 10 * np.log10(zs[g].mean()))


def sample_peak_db(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 20 * np.log10(p) if p > 0 else -np.inf
