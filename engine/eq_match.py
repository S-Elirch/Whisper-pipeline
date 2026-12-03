#!/usr/bin/env python3
r"""
eq_match.py — 按参考录音做 EQ Match：算出空间化之前要加的音色 EQ，并拟合成几个可编辑的频点。

要解决的问题：参考录音是双耳录音的近耳声道时，用它当参考生成的语音已经带着一份近耳染色；
再过 HRIR 放到耳边，又加了一份。这里直接比较「贴耳渲染后的近耳声道」和参考录音本身：

  1. 源：所选音频（单声道混合）→ 库均衡（与处理时相同）→ 当前 HRTF 库在右耳侧 90°、最近距离渲染 → 取右耳。
  2. 参考：参考录音（立体声取较响的一路）。
  3. 两边只取有声段（相对最大帧能量 > −35 dB），求长时平均功率谱，1/3 倍频程平滑。
  4. 曲线 = 参考 − 源；再平滑（1 kHz 以下 1 倍频程，抹掉浊音谐波；2 kHz 以上 1/2 倍频程）；500–2000 Hz 归零（只改谱形，不改音量）；
     80 Hz 以下、两边有效带宽以上平滑归零；限幅 ±max_db。
  5. 拟合：低搁架 + 若干峰值 + 高搁架（RBJ，与 eq.py 同一套公式），最小二乘；去掉增益很小的段。

拟合结果在空间化之前作用于干声，所以对所有方位都一样：方向线索不变，只把重复的那份近耳染色拿掉
（同时也会补上生成语音与真实录音之间的音色差，这是这种做法本身带的）。

  uv run python engine\eq_match.py <生成的音频>.wav --ref data\ref\<参考录音文件夹> --field data\hrir\field_ku100_nf_3d_ext2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, signal

if __package__ in (None, ""):   # 直接运行（python engine\eq_match.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import eq as peq
from engine import space_chain as sc
from engine import spatial as sp

GRID = np.geomspace(40.0, 20000.0, 240)
FIT_LO, FIT_HI = 70.0, 16000.0
AUDIO_EXT = {".wav", ".flac"}


def _mono(x: np.ndarray, pick_louder: bool) -> np.ndarray:
    if x.ndim == 1 or x.shape[1] == 1:
        return x.reshape(len(x), -1)[:, 0]
    if pick_louder:  # 双耳录音：取近耳（较响的一路）
        return x[:, int(np.argmax(np.mean(x**2, axis=0)))]
    return x.mean(axis=1)


def ltas(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """有声段的长时平均功率谱（dB，GRID 上，1/3 倍频程平滑）与有效带宽上限（Hz）。"""
    n, hop = 4096, 1024
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    f, _, Z = signal.stft(x, sr, window="hann", nperseg=n, noverlap=n - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    e = P.sum(axis=0)
    keep = e > e.max() * 10 ** (-35 / 10)
    pw = P[:, keep].mean(axis=1) if keep.any() else P.mean(axis=1)
    out = np.empty(len(GRID))
    for i, c in enumerate(GRID):
        sel = (f >= c * 2 ** (-1 / 6)) & (f <= c * 2 ** (1 / 6))
        out[i] = pw[sel].mean() if sel.any() else np.interp(c, f, pw)
    db = 10 * np.log10(out + 1e-30)
    pk = db[(GRID >= 200) & (GRID <= 8000)].max()
    ok = np.nonzero(db > pk - 55)[0]
    bw = float(min(GRID[ok[-1]] if len(ok) else 8000.0, sr / 2 * 0.95))
    return db, bw


def _smooth(db: np.ndarray, oct_w: float | None = None) -> np.ndarray:
    """按倍频程宽度平滑。oct_w 为 None 时宽度随频率变：1 kHz 以下 1 倍频程（抹掉浊音的谐波结构），
    2 kHz 以上 1/2 倍频程，中间按对数过渡。"""
    lg = np.log2(GRID)
    if oct_w is None:
        w = np.interp(lg, [np.log2(1000), np.log2(2000)], [1.0, 0.5])
    else:
        w = np.full(len(lg), oct_w)
    return np.array([db[np.abs(lg - v) <= w[i] / 2].mean() for i, v in enumerate(lg)])


def load_audio(paths, pick_louder: bool, sr_to: int | None = None, max_seconds: float = 120.0) -> tuple[np.ndarray, int, float, int]:
    """读入并接在一起（各段之间不加东西，只用于求长时平均谱）。返回 (x, sr, 秒数, 文件数)。"""
    parts, sr_out, total, n = [], None, 0.0, 0
    for p in paths:
        x, sr = sc.read(Path(p))
        m = _mono(x, pick_louder)
        tgt = sr_to or sr_out or sr
        m = sc.resample(m, sr, tgt)
        sr_out = tgt
        parts.append(m)
        total += len(m) / tgt
        n += 1
        if total >= max_seconds:
            break
    if not parts:
        raise ValueError("没有可读的音频")
    return np.concatenate(parts), int(sr_out), total, n


def ref_files(ref: str | Path) -> list[Path]:
    p = Path(ref)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT)
    return [p] if p.is_file() else []


def render_near(x: np.ndarray, sr: int, field: sp.Field, df: float = 0.0, df_max: float = 12.0) -> tuple[np.ndarray, str]:
    """与处理时相同的库均衡，然后放在右耳侧 90°、最近距离，返回右耳（近耳）信号。"""
    x = sc.resample(x, sr, field.sr)
    if df > 0:
        cur = field.df_curve(field.r_ref)
        if cur is not None:
            x = signal.fftconvolve(x, sc.df_fir(cur[0], cur[1], field.sr, df, df_max), mode="same")
    ir, _ = field.query(90.0, 0.0, field.r_ref)
    y = signal.fftconvolve(x, ir[1])[: len(x)]
    return y, f"{field.info.get('label') or field.name}，右耳侧 90°，{field.r_ref:g} m"


def target_curve(src_db, src_bw, ref_db, ref_bw, max_db: float = 9.0) -> tuple[np.ndarray, float]:
    d = _smooth(ref_db - src_db)
    mid = (GRID >= 500) & (GRID <= 2000)
    d = d - d[mid].mean()
    hi = min(src_bw, ref_bw, FIT_HI)
    w = np.ones(len(GRID))
    w[GRID < 60] = 0
    lo_t = (GRID >= 60) & (GRID < 100)
    w[lo_t] = np.log(GRID[lo_t] / 60) / np.log(100 / 60)
    up = GRID > hi
    w[up] = np.clip(1 - np.log2(GRID[up] / hi), 0, 1)
    return np.clip(d * w, -max_db, max_db), float(hi)


def _resp(params, kinds, f):
    bands = [{"type": k, "f": float(params[3 * i]), "g": float(params[3 * i + 1]), "q": float(params[3 * i + 2]), "on": True}
             for i, k in enumerate(kinds)]
    return peq.response_db(bands, 48000, f)


def fit_bands(target: np.ndarray, hi: float, n_bells: int = 4, gmax: float = 9.0) -> tuple[list[dict], float, float]:
    """低搁架 + n 个峰值 + 高搁架 拟合目标曲线（70 Hz – 有效带宽）。返回 (频点, 拟合前 RMS, 拟合后 RMS)。"""
    sel = (GRID >= FIT_LO) & (GRID <= max(2000.0, hi))
    f, t = GRID[sel], target[sel]
    rms0 = float(np.sqrt(np.mean(t**2)))
    if rms0 < 0.3:
        return [], rms0, rms0
    kinds = ["lowshelf"] + ["bell"] * n_bells + ["highshelf"]
    lo_g = float(np.mean(t[f < 150])) if np.any(f < 150) else 0.0
    hi_g = float(np.mean(t[f > min(8000, hi * 0.7)])) if np.any(f > min(8000, hi * 0.7)) else 0.0
    p0 = [150.0, lo_g, 0.7]
    resid = t - _resp(p0 + [1000, 0, 1] * n_bells + [min(8000.0, hi * 0.7), hi_g, 0.7], kinds, f)
    lg = np.log2(f)
    for _ in range(n_bells):  # 依次在残差最大的地方放一个峰值
        i = int(np.argmax(np.abs(resid)))
        p0 += [float(f[i]), float(resid[i]), 1.4]
        resid = resid - resid[i] * np.exp(-((lg - lg[i]) / 0.5) ** 2)
    p0 += [min(8000.0, hi * 0.7), hi_g, 0.7]
    lb, ub = [], []
    for k in kinds:
        if k == "lowshelf":
            lb += [60, -gmax, 0.4]; ub += [500, gmax, 1.0]
        elif k == "highshelf":
            lb += [2000, -gmax, 0.4]; ub += [max(2500.0, min(14000.0, hi)), gmax, 1.0]
        else:
            lb += [80, -gmax, 0.5]; ub += [max(200.0, min(14000.0, hi)), gmax, 3.0]
    p0 = np.clip(p0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    gi = np.arange(len(kinds)) * 3 + 1
    lam = 0.2  # 增益的轻微惩罚：避免相邻两段一正一负互相抵消（看起来像在拟合，其实是噪声）
    r = optimize.least_squares(lambda p: np.r_[_resp(p, kinds, f) - t, lam * np.sqrt(len(f)) * p[gi] / gmax * 3],
                               p0, bounds=(lb, ub), x_scale="jac", max_nfev=400)
    p = r.x
    bands = []
    for i, k in enumerate(kinds):
        fr, g, q = p[3 * i: 3 * i + 3]
        if abs(g) < 0.4:
            continue
        bands.append({"type": k, "f": round(float(fr), 1), "g": round(float(g), 2), "q": round(float(q), 3), "on": True})
    bands.sort(key=lambda b: b["f"])
    rms1 = float(np.sqrt(np.mean((peq.response_db(bands, 48000, f) - t) ** 2)))
    return bands, rms0, rms1


def match(src_paths, ref, field: sp.Field, df: float = 0.0, df_max: float = 12.0, max_db: float = 9.0, n_bells: int = 4) -> dict:
    rf = ref_files(ref)
    if not rf:
        raise ValueError(f"{ref} 里没有音频")
    xs, sr, src_sec, n_src = load_audio(src_paths, pick_louder=False)
    y, how = render_near(xs, sr, field, df, df_max)
    s_db, s_bw = ltas(y, field.sr)
    xr, srr, ref_sec, n_ref = load_audio(rf, pick_louder=True)
    r_db, r_bw = ltas(xr, srr)
    tgt, hi = target_curve(s_db, s_bw, r_db, r_bw, max_db)
    bands, rms0, rms1 = fit_bands(tgt, hi, n_bells, max_db)
    fit = peq.response_db(bands, 48000, GRID) if bands else np.zeros(len(GRID))
    return {"f": GRID.round(1).tolist(), "target": tgt.round(2).tolist(), "fit": np.asarray(fit).round(2).tolist(),
            "bands": bands, "rms_before": round(rms0, 2), "rms_after": round(rms1, 2), "band_hi": round(hi),
            "render": how, "src": {"files": n_src, "seconds": round(src_sec, 1)},
            "ref": {"files": [str(p) for p in rf[:n_ref]], "seconds": round(ref_sec, 1)},
            "max_db": max_db, "df": df}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按参考录音做 EQ Match，输出可编辑的频点")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--ref", required=True, help="参考录音（文件或文件夹）")
    ap.add_argument("--field", required=True, help="HRTF 场目录")
    ap.add_argument("--df-eq", type=float, default=0.0, help="库均衡强度 0–1（与处理时一致）")
    ap.add_argument("--max-db", type=float, default=9.0)
    ap.add_argument("--bells", type=int, default=4)
    a = ap.parse_args(argv)
    r = match(sc.collect(a.inputs), a.ref, sp.Field.load(a.field), a.df_eq, 12.0, a.max_db, a.bells)
    print(f"渲染：{r['render']}；源 {r['src']['files']} 个文件 {r['src']['seconds']} s，参考 {r['ref']['seconds']} s")
    print(f"目标曲线 RMS {r['rms_before']} dB → 拟合后残差 {r['rms_after']} dB")
    print("EQ：" + peq.label(r["bands"]))
    print(json.dumps(r["bands"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
