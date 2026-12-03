#!/usr/bin/env python3
r"""
field_df.py — 给 HRTF 场计算扩散场曲线（diffuse-field response），写进 field_info.json 的 "df_eq"

  uv run python tools\field_df.py data\hrir\field_ku100_nf_3d data\hrir\field_kemar_nf_3d data\hrir\field_kemar_sim_3d
  uv run python tools\field_df.py data\hrir\field_ku100_nf_h --from data\hrir\field_ku100_nf_3d    # 只有水平面的库：借同一个人头的全球面曲线

做法（Møller 1992；Larcher, Jot & Vandernoot 1998, AES 105th Conv. Paper 4858）
  · 每个距离单独算：所有方向、两耳的能量谱按球面面积加权平均。
    全球面数据用球面 Voronoi 面积；只覆盖部分仰角的数据按仰角环带面积（cos 仰角）加权，并记下覆盖范围。
  · 1/3 倍频程平滑，以 1 kHz 为 0 dB（只记形状，不记总增益）；300 Hz 以下、16 kHz 以上置平
    （128 点 IR 的低频不可靠；16 kHz 以上多是测量系统滚降）。
  · 某个距离只测了一个平面（如 KU100 的 0.25 m）时，改用同一个场里覆盖最好、距离最近的一组。
  · 只写曲线本身（dB）；均衡时取反，强度和限幅由 space_chain.py 的 --df-eq / --df-max-db 决定。
不改 field.npz，只在 field_info.json 里增加 "df_eq"。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NFFT = 4096
FLAT_BELOW = 300.0
FLAT_ABOVE = 16000.0  # 16 kHz 以上多是测量系统的滚降，不去补它
REF_HZ = 1000.0


def _unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], 1)


def area_weights(az: np.ndarray, el: np.ndarray) -> tuple[np.ndarray, str]:
    if el.max() - el.min() > 170:  # 全球面
        from scipy.spatial import SphericalVoronoi

        u, idx = np.unique(np.round(_unit(az, el), 9), axis=0, return_inverse=True)
        idx = idx.ravel()
        a = SphericalVoronoi(u).calculate_areas()
        return a[idx] / np.bincount(idx)[idx], "全球面，球面 Voronoi 面积加权"
    rings = np.round(el, 1)
    ue = np.unique(rings)
    if len(ue) == 1:
        return np.ones(len(az)), f"仅仰角 {ue[0]:g}° 一个平面，各方位等权（不是真正的扩散场）"
    edges = np.concatenate([[ue[0] - (ue[1] - ue[0]) / 2], (ue[1:] + ue[:-1]) / 2, [ue[-1] + (ue[-1] - ue[-2]) / 2]])
    w = np.zeros(len(az))
    for i, e in enumerate(ue):
        m = rings == e
        band = abs(np.sin(np.radians(min(edges[i + 1], 90))) - np.sin(np.radians(max(edges[i], -90))))
        w[m] = band / m.sum()
    return w, f"仅仰角 {ue[0]:g}…{ue[-1]:g}°，按环带面积加权（缺少的仰角没有算进去）"


def _smooth(f: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = p.copy()
    for i, fi in enumerate(f):
        if fi < 20:
            continue
        s = (f >= fi / 2 ** (1 / 6)) & (f <= fi * 2 ** (1 / 6))
        out[i] = p[s].mean()
    return out


def grid() -> np.ndarray:
    return np.unique(np.round(np.geomspace(20, 24000, 160), 1))


def compute(field_dir: Path) -> dict:
    z = np.load(field_dir / "field.npz")
    pos, ir, sr = z["pos"], z["ir"], int(z["sr"])
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    g = grid()
    d = np.round(pos[:, 2], 4)
    by, cover = {}, {}
    for dd in np.unique(d):
        m = d == dd
        w, how = area_weights(pos[m, 0], pos[m, 1])
        P = np.abs(np.fft.rfft(ir[m], NFFT, axis=-1)) ** 2  # (n, 2, F)
        p = (w[:, None, None] * P).sum(0).mean(0) / w.sum()
        db = 10 * np.log10(_smooth(f, p) + 1e-20)
        db -= np.interp(REF_HZ, f, db)
        c = np.interp(g, f, db)
        lo, hi = np.interp(FLAT_BELOW, g, c), np.interp(FLAT_ABOVE, g, c)
        c[g < FLAT_BELOW], c[g > FLAT_ABOVE] = lo, hi
        by[f"{float(dd):g}"] = [round(float(v), 2) for v in c]
        cover[f"{float(dd):g}"] = {"points": int(m.sum()), "weighting": how, "el_span": float(np.ptp(pos[m, 1]))}
    # 某个距离只有单一平面（如 KU100 的 0.25 m 只测了水平面）：借用同一个场里覆盖最好、距离最近的那一组
    best = max(cover.values(), key=lambda c: c["el_span"])["el_span"]
    for k, c in cover.items():
        if c["el_span"] < 1 and best > 1:
            cand = [j for j, cj in cover.items() if cj["el_span"] >= best - 1e-6]
            j = min(cand, key=lambda j: abs(float(j) - float(k)))
            by[k] = list(by[j])
            c["substituted_from"] = j
            c["weighting"] += f"；改用 {j} m 的全覆盖曲线"
    return {"method": "diffuse-field response: area-weighted power average over directions and both ears, 1/3-oct smoothed, 0 dB at 1 kHz",
            "refs": ["Møller 1992, Applied Acoustics 36:171–218", "Larcher, Jot & Vandernoot 1998, AES 105th Convention, Paper 4858"],
            "freqs_hz": [float(v) for v in g], "by_dist": by, "coverage": cover, "flat_below_hz": FLAT_BELOW, "flat_above_hz": FLAT_ABOVE, "ref_hz": REF_HZ}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="计算 HRTF 场的扩散场曲线，写入 field_info.json")
    ap.add_argument("fields", nargs="+")
    ap.add_argument("--from", dest="src", default=None, help="借用另一个场（同一个人头）的曲线，用于只有水平面的库")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    borrowed = compute(Path(a.src)) if a.src else None
    for fd in map(Path, a.fields):
        info_p = fd / "field_info.json"
        info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.is_file() else {}
        df = dict(borrowed) if borrowed else compute(fd)
        if borrowed:
            df["borrowed_from"] = Path(a.src).name
        info["df_eq"] = df
        k = sorted(df["by_dist"], key=float)
        g = np.array(df["freqs_hz"])
        mid = np.array(df["by_dist"][k[len(k) // 2]])
        pk = int(np.argmax(np.abs(mid)))
        print(f"{fd.name}：{len(k)} 个距离；{k[len(k) // 2]} m 处最大偏离 {mid[pk]:+.1f} dB @ {g[pk]:.0f} Hz"
              + (f"（借用 {df['borrowed_from']}）" if borrowed else f"；{next(iter(df['coverage'].values()))['weighting']}"))
        if not a.dry_run:
            info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
