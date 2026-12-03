r"""
tests/test_spatial_interp.py — 渲染器 3 的 HRTF 插值：亚采样对齐、分数距离延迟、查询结果与历史无关、三角形快速查找。

  uv run python -m pytest tests\test_spatial_interp.py -q

只用合成信号和 data\hrir 里的公开 HRTF 库（缺哪个库就跳过对应的测试）。
阈值按 2026-11-30 的测试结果定（见 archive/pre-renderer3-20261130 之前的讨论）：
旧算法在这些测试里会失败（近耳误差最坏 9–25 dB、ITD 以 2 个采样跳动、靠近时高频周期性下凹约 1.9 dB）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import spatial as sp  # noqa: E402

SR = 48000
HRIR = ROOT / "data" / "hrir"
FIELDS = [d for d in ("field_ku100_nf_3d_ext2", "field_kemar_nf_3d", "field_kemar_sim_3d") if (HRIR / d / "field.npz").is_file()]
pytestmark = pytest.mark.skipif(sp.LEGACY, reason="WP_SPATIAL_LEGACY=1 时是旧算法，不跑这些测试")

_cache: dict = {}


def field(name: str) -> sp.Field:
    if name not in _cache:
        _cache[name] = sp.Field.load(HRIR / name)
    return _cache[name]


def need(name: str):
    return pytest.mark.skipif(not (HRIR / name / "field.npz").is_file(), reason=f"缺 {name}")


# ---- 小工具 ----
_F = np.fft.rfftfreq(2048, 1 / SR)
_S = None


def sdb(h: np.ndarray) -> np.ndarray:
    """1/6 倍频程平滑的功率谱（dB）。"""
    global _S
    if _S is None:
        _S = np.zeros((len(_F), len(_F)))
        for i, f0 in enumerate(_F):
            m = (_F >= f0 * 2 ** (-1 / 12)) & (_F <= f0 * 2 ** (1 / 12)) if f0 > 0 else (_F == 0)
            _S[i, m] = 1 / m.sum()
    return 10 * np.log10(_S @ (np.abs(np.fft.rfft(h, 2048)) ** 2) + 1e-15)


def spec_err(h: np.ndarray, ref: np.ndarray) -> float:
    """200 Hz–16 kHz 最大频谱偏差（去掉整体电平差，只看峰值 30 dB 以内的频点）。"""
    r = sdb(ref)
    band = (_F >= 200) & (_F <= 16000)
    m = band & (r > r[band].max() - 30)
    d = sdb(h) - r
    d -= d[m].mean()
    return float(np.abs(d[m]).max())


def itd_us(h: np.ndarray) -> float:
    """1.5 kHz 以下的耳间互相关求 ITD（µs，左耳晚为正）。"""
    from scipy import signal
    sos = signal.butter(4, 1500, "low", fs=SR, output="sos")
    n0 = 1024
    a = signal.sosfilt(sos, np.r_[h[0], np.zeros(n0 - h.shape[1])])
    b = signal.sosfilt(sos, np.r_[h[1], np.zeros(n0 - h.shape[1])])
    n = n0 * 8
    c = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n)
    lags = np.r_[np.arange(0, n // 2), np.arange(-n // 2, 0)] / 8
    m = np.abs(lags) <= 48
    return float(lags[m][np.argmax(c[m])] / SR * 1e6)


def near_ear(h: np.ndarray) -> int:
    return int(np.sum(h[1] ** 2) >= np.sum(h[0] ** 2))


# 1 混合：同一个 IR 混合后不变；纯分数延迟的两个 IR 混合后到达时间取加权平均
@pytest.mark.skipif(not FIELDS, reason="缺 HRTF 场")
def test_mix_basic():
    f = field(FIELDS[0])
    h = f.ir[100]
    m = sp.mix_irs(np.stack([h, h, h]), np.array([0.2, 0.3, 0.5]))
    assert np.abs(m - h).max() < 1e-9 * np.abs(h).max() + 1e-12
    L = 4 * h.shape[1]
    h2 = np.stack([sp._frac_shift(h[c], 3.0, L)[: h.shape[1]] for c in range(2)])
    m = sp.mix_irs(np.stack([h, h2]), np.array([0.5, 0.5]))
    sh = np.fft.irfft(np.fft.rfft(m[0], 4096) * np.conj(np.fft.rfft(h[0], 4096)), 4096 * 8)
    k = int(np.argmax(sh))
    assert abs((k if k < len(sh) // 2 else k - len(sh)) / 8 - 1.5) <= 0.125


# 2 查询结果只取决于位置：先查附近的位置再查，结果逐位相同
@pytest.mark.parametrize("name", FIELDS)
def test_query_history_independent(name):
    rng = np.random.default_rng(1)
    Q = [(rng.uniform(-180, 180), rng.uniform(-60, 80), rng.uniform(0.2, 1.6)) for _ in range(200)]
    a = sp.Field.load(HRIR / name)
    b = sp.Field.load(HRIR / name)
    for az, el, d in Q:                    # 让 b 先缓存一批 0.04° / 0.4 mm 之外的位置
        b.query(az + 0.04, el + 0.04, d + 0.0004)
    for q in Q:
        assert np.array_equal(a.query(*q)[0], b.query(*q)[0])


# 3 三角形快速查找与全量扫描结果完全相同（含仰角被截断、距离越界）
@pytest.mark.parametrize("name", FIELDS)
def test_fast_lookup_equals_full_scan(name):
    f = field(name)
    rng = np.random.default_rng(2)
    saved = f._near
    try:
        for _ in range(600):
            az, el = rng.uniform(-180, 180), float(np.degrees(np.arcsin(rng.uniform(-1, 1))))
            r = f.dists[int(rng.integers(len(f.dists)))]
            if f._sub[r][0] != "sphere":
                continue
            f._near = saved
            i1, w1 = f._dir_weights(r, az, el)
            f._near = {}
            i2, w2 = f._dir_weights(r, az, el)
            assert np.array_equal(i1, i2) and np.allclose(w1, w2, atol=1e-12)
    finally:
        f._near = saved


# 4 插值准确度：拿掉一个实测点，用周围的点预测它（近耳 p90 与 ITD）
@need("field_ku100_nf_3d_ext2")
@pytest.mark.parametrize("r", [0.5, 1.0])
def test_loo_accuracy_ku100(r):
    from scipy.spatial import ConvexHull
    f = field("field_ku100_nf_3d_ext2")
    _, idx, tri, inv, elr = f._sub[r]
    V = sp._unit(f.pos[idx, 0], f.pos[idx, 1])
    rng = np.random.default_rng(3)
    E, I = [], []
    for ti in rng.choice(len(idx), 40, replace=False):
        keep = np.r_[0:ti, ti + 1:len(idx)]
        T = ConvexHull(V[keep]).simplices
        b = np.einsum("tij,j->ti", np.linalg.pinv(V[keep][T].transpose(0, 2, 1)), V[ti])
        ok = np.all(b >= -1e-9, 1)
        t = int(np.argmax(ok)) if ok.any() else int(np.argmax(b.min(1)))
        w = np.clip(b[t], 0, None)
        w /= w.sum()
        H = sp.mix_irs(f.ir[idx[keep][T[t]]], w)
        true = f.ir[idx[ti]]
        c = near_ear(true)
        E.append(spec_err(H[c], true[c]))
        I.append(abs(itd_us(H) - itd_us(true)))
    assert np.percentile(E, 90) < 4.0, np.percentile(E, 90)     # 旧算法约 4.7–5.9，最坏 18–25 dB
    assert max(E) < 10.0, max(E)
    assert np.percentile(I, 90) < 10.0, np.percentile(I, 90)    # 旧算法约 21–31 µs


# 5 连续性：0.3 m 侧方慢扫，每 0.25° 一步，近耳不跳、ITD 不跳
@pytest.mark.parametrize("name", FIELDS)
def test_lateral_sweep_smooth(name):
    f = field(name)
    A = np.arange(45, 135, 0.25)
    seq = [f.query(a, 0, 0.3)[0] for a in A]
    steps = [spec_err(seq[i + 1][near_ear(seq[i])], seq[i][near_ear(seq[i])]) for i in range(len(seq) - 1)]
    itd = np.abs(np.diff([itd_us(h) for h in seq]))
    assert max(steps) < 2.0, max(steps)                         # 旧算法最大 9–11 dB
    assert itd.max() < 10.0, itd.max()                          # 旧算法以 41.7 µs 跳


# 6 靠近时高频不再周期性下凹（分数距离延迟）
@need("field_ku100_nf_3d_ext2")
def test_approach_no_hf_dips():
    f = sp.Field.load(HRIR / "field_ku100_nf_3d_ext2")
    path = sp.Path3({"time": "ratio", "keys": [{"t": 0, "az": 90, "dist": 1.2, "ease": "out"}, {"t": 1, "az": 90, "dist": 0.25}]})
    dur = 4.0
    n = int(dur * SR)
    imp = np.arange(300, n - 600, 331)
    x = np.zeros(n)
    x[imp] = 1.0
    y, _, _ = sp.render(x, SR, f, path)
    P = path.eval(imp / SR, dur)
    fq = np.fft.rfftfreq(4096, 1 / SR)
    band = (fq > 8000) & (fq < 16000)
    dev = []
    for i, t0 in enumerate(imp):
        hi = f.query(P["az"][i], 0, P["dist"][i])[0]
        h = y[t0:t0 + hi.shape[1]].T
        e1 = np.sum(np.abs(np.fft.rfft(h[1], 4096))[band] ** 2)
        e0 = np.sum(np.abs(np.fft.rfft(hi[1], 4096))[band] ** 2)
        dev.append(10 * np.log10(e1 / e0))
    assert np.percentile(dev, 5) > -0.5, np.percentile(dev, 5)   # 旧算法约 −1.4 ~ −1.9 dB


# 7 渲染器：位置不动的动态路径与静态卷积一致
@need("field_ku100_nf_3d_ext2")
def test_dynamic_equals_static():
    f = field("field_ku100_nf_3d_ext2")
    x = np.random.default_rng(0).standard_normal(SR)
    ys, _, _ = sp.render(x, SR, f, sp.static_path(90, 0, 0.3))
    yd, _, _ = sp.render(x, SR, f, sp.Path3({"keys": [{"t": 0, "az": 90, "el": 0, "dist": 0.3}, {"t": 1, "az": 90.00001, "el": 0, "dist": 0.3}]}))
    n = min(len(ys), len(yd))
    assert np.abs(ys[:n] - yd[:n]).max() < 1e-9 * np.abs(ys).max()
