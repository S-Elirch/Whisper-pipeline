#!/usr/bin/env python3
r"""
sofa_to_field.py — 把一个或多个 SOFA（AES69）HRIR 文件合成 spatial.py 用的 HRTF 场（field.npz + field_info.json）

  # KU100 近场·水平面：五个距离合成一个场（距离可调）
  uv run --with h5py python tools\sofa_to_field.py data\hrir\sofa\HRIR_CIRC360_NF*.sofa -o data\hrir\field_ku100_nf_h ^
      --label "KU100 近场 · 水平面" --license "CC BY 4.0" --normalized
  # KU100 近场·全球面（3D）
  uv run --with h5py python tools\sofa_to_field.py data\hrir\sofa\HRIR_L2702_NF*.sofa -o data\hrir\field_ku100_nf_3d ^
      --label "KU100 近场 · 3D" --license "CC BY 4.0" --normalized

- 坐标：SOFA 方位逆时针为正（左），本项目正 = 右，转换时取反；仰角、距离照搬。
- 声道：SOFA 接收器 0 = 左耳（用方位 +90° 核对，不符时报错）。
- --normalized：数据已按声源距离归一化（TH Köln 近场数据是这样）；渲染时按 1/r 和传播延迟加回。
  不确定时用 --check 看各距离正前方的电平和到达时间：几乎相同 → 已归一化。
- --gains：各距离的增益表（恢复真实的远近电平差），写法 0.25:0,0.5:-9.65,...；
  --gains ku100 = TH Köln 给 KU100 近场数据的官方表（NF_Datasets_Gains_infos.pdf）：
  0.25 m 0 dB、0.5 m −9.65、0.75 m −12.1、1.0 m −15.7、1.5 m −20.4。不给表时渲染按 1/r。
  --gains phys = 没有官方表时按物理估计：取各距离正前、正后方两耳的低频（200–800 Hz）电平，
  校准成点声源 1/√(r² + a²)（a = 8.75 cm，耳到头心的距离）。field_info 里会注明是估计值。
- --dists：只保留这些距离（如 0.2,0.25,0.3,...）；数据距离很密（如每 1 cm）时用来控制体积，中间由插值补上。
- --dist-every N：每 N 个距离保留一个（总是保留最近和最远的），不知道具体距离值时用这个。
- --taps：截短 IR（末尾 1/8 做半余弦淡出），用来去掉测量装置的晚期反射。
- --max-points：全球面数据点太多时均匀抽稀（默认不抽）。
依赖：numpy、scipy；读取 SOFA 需要 h5py（无 h5py 时在 Linux 上尝试用系统 libhdf5，见 sofa_to_bank.py）。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy import signal

if __package__ in (None, ""):   # 直接运行（python tools\sofa_to_field.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.sofa_to_bank import read_sofa  # noqa: E402

KU100_GAINS = {0.25: 0.0, 0.5: -9.65, 0.75: -12.1, 1.0: -15.7, 1.5: -20.4}  # NF_Datasets_Gains_infos.pdf（TH Köln）
KU100_ATTR = ("Johannes M. Arend, Annika Neidhardt, Christoph Pörschmann (TH Köln): Spherical Near-Field (NF) HRIR "
              "Compilation of the Neumann KU100, https://zenodo.org/records/4297951 — cite Arend et al., TMT 2016 and "
              "Pörschmann et al., AES 142nd Convention 2017.")


def log(m: str) -> None:
    print(m, file=sys.stderr, flush=True)


def phys_gains(pos: np.ndarray, ir: np.ndarray, sr: int, a: float = 0.0875) -> dict:
    f = np.fft.rfftfreq(4096, 1 / sr)
    m = (f >= 200) & (f < 800)
    out, ref = {}, None
    for r in sorted({round(float(v), 4) for v in pos[:, 2]}):
        sel = np.isclose(pos[:, 2], r, atol=5e-4) & (np.abs(pos[:, 1]) < 3)
        idx = [np.nonzero(sel & (np.abs(((pos[:, 0] - x + 180) % 360) - 180) < 3))[0] for x in (0.0, 180.0)]
        idx = [i[0] for i in idx if len(i)]
        if not idx:
            raise SystemExit(f"{r} m 没有正前/正后方的点，无法按物理估计增益")
        meas = np.mean([10 * np.log10(np.mean(np.abs(np.fft.rfft(ir[i, c], 4096)[m]) ** 2)) for i in idx for c in range(2)])
        phys = 20 * np.log10(1 / np.sqrt(r * r + a * a))
        if ref is None:
            ref = (meas, phys)
        out[r] = round(float((phys - ref[1]) - (meas - ref[0])), 2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SOFA → HRTF 场")
    ap.add_argument("sofa", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--label", default=None)
    ap.add_argument("--license", default=None)
    ap.add_argument("--attribution", default=None, help="署名；省略且文件名像 TH Köln KU100 近场数据时自动填写")
    ap.add_argument("--normalized", action="store_true", help="数据已按声源距离归一化（渲染时加回 1/r 与传播延迟）")
    ap.add_argument("--gains", default=None, help="各距离增益表（dB）：ku100，或 0.25:0,0.5:-9.65,...")
    ap.add_argument("--dists", default=None, help="只保留这些距离（m），逗号分隔")
    ap.add_argument("--dist-every", type=int, default=0, help="每 N 个距离保留一个（保留首尾）")
    ap.add_argument("--taps", type=int, default=0, help="截短到这么多抽头（0 = 不截）")
    ap.add_argument("--max-points", type=int, default=0, help="每个距离最多保留的点数（0 = 全部）")
    ap.add_argument("--check", action="store_true", help="只打印各文件的距离、点数、正前方电平与到达时间")
    a = ap.parse_args(argv)

    files = []
    for s in a.sofa:
        files += sorted(glob.glob(s)) if any(ch in s for ch in "*?") else [s]
    if not files:
        raise SystemExit("没有找到 SOFA 文件")
    P, I, src = [], [], []
    for f in files:
        S = read_sofa(Path(f))
        ir, pos, sr = S["ir"], S["pos"], int(round(S["sr"]))
        if ir.ndim != 3 or ir.shape[1] != 2:
            raise SystemExit(f"{f}: Data.IR 形状 {ir.shape} 不是 (M, 2, N)")
        hz = np.abs(pos[:, 1]) < 3
        cand = np.nonzero(hz)[0] if hz.any() else np.arange(len(pos))
        i90 = cand[int(np.argmin(np.abs(((pos[cand, 0] - 90 + 180) % 360) - 180)))]
        e = np.sum(ir[i90] ** 2, axis=1)
        if e[0] < e[1]:
            raise SystemExit(f"{f}: 核对失败——SOFA 方位 +90° 时接收器 1 更响，声道顺序与约定不符")
        i0 = cand[int(np.argmin(np.abs(((pos[cand, 0] + 180) % 360) - 180)))]
        h0 = ir[i0, 0]
        lvl = 10 * np.log10(np.sum(h0**2) + 1e-20)
        on = int(np.argmax(np.abs(h0) > 0.2 * np.abs(h0).max()))
        r = np.unique(np.round(pos[:, 2], 3))
        log(f"{Path(f).name}: {len(pos)} 点，距离 {r.tolist()} m，仰角 {pos[:, 1].min():.0f}…{pos[:, 1].max():.0f}°，"
            f"{sr} Hz × {ir.shape[2]}，正前方左耳 {lvl:.1f} dB、到达 {on} 样本")
        if a.check:
            continue
        if a.dists:
            want = [float(v) for v in a.dists.split(",")]
            keep = np.zeros(len(pos), bool)
            for d in want:
                keep |= np.isclose(pos[:, 2], d, atol=5e-4)
            ir, pos = ir[keep], pos[keep]
        if a.dist_every and a.dist_every > 1:
            ds = sorted({round(float(v), 4) for v in pos[:, 2]})
            want = set(ds[:: a.dist_every]) | {ds[-1]}
            keep = np.array([round(float(v), 4) in want for v in pos[:, 2]])
            ir, pos = ir[keep], pos[keep]
            log(f"  按每 {a.dist_every} 个保留：{len(want)} 个距离")
        if a.taps and ir.shape[2] > a.taps:
            ir = ir[:, :, : a.taps].copy()
            fl = max(4, a.taps // 8)
            ir[:, :, -fl:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, fl + 1) / fl)
        if a.max_points and len(pos) > a.max_points:
            sel = np.linspace(0, len(pos) - 1, a.max_points).round().astype(int)
            ir, pos = ir[sel], pos[sel]
        if sr != a.sr:
            g = gcd(sr, a.sr)
            ir = signal.resample_poly(ir, a.sr // g, sr // g, axis=2)
        p = pos[:, :3].astype(np.float64).copy()
        p[:, 0] = -(((p[:, 0] + 180) % 360) - 180)  # SOFA 逆时针为正（左）→ 本项目正 = 右
        P.append(p)
        I.append(ir.astype(np.float32))
        src.append(Path(f).name)
    if a.check:
        return 0
    N = max(i.shape[2] for i in I)
    I = [np.pad(i, ((0, 0), (0, 0), (0, N - i.shape[2]))) for i in I]
    pos, ir = np.concatenate(P), np.concatenate(I)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "field.npz", pos=pos, ir=ir, sr=np.int64(a.sr))
    gains = None
    gain_note = None
    if a.gains and a.gains.strip().lower() == "phys":
        tab = phys_gains(pos, ir, a.sr)
        gain_note = "各距离增益按物理估计：正前/正后方两耳 200–800 Hz 电平校准成点声源 1/√(r²+a²)，a = 8.75 cm；不是数据发布方给的值"
        log("物理估计的增益（dB，相对最近距离）：" + "  ".join(f"{k:g} m {v:+.1f}" for k, v in sorted(tab.items())))
    elif a.gains:
        tab = KU100_GAINS if a.gains.strip().lower() == "ku100" else {float(k): float(v) for k, v in (x.split(":") for x in a.gains.split(","))}
    if a.gains:
        have = sorted({round(float(v), 3) for v in pos[:, 2]})
        miss = [d for d in have if not any(abs(d - k) < 1e-3 for k in tab)]
        if miss:
            raise SystemExit(f"增益表缺少这些距离：{miss}")
        gains = {f"{k:g}": v for k, v in sorted(tab.items()) if any(abs(k - d) < 1e-3 for d in have)}
    attr = a.attribution or (KU100_ATTR if any("NF" in s and ("CIRC360" in s or "L2702" in s) for s in src) else None)
    info = {
        "label": a.label or out.name,
        "license": a.license,
        "attribution": attr,
        "sources": src,
        "normalized": bool(a.normalized),
        "dist_gain_db": gains,
        "dist_gain_note": gain_note or ("TH Köln 官方增益表（NF_Datasets_Gains_infos.pdf）" if a.gains and a.gains.strip().lower() == "ku100" else None),
        "points": int(len(pos)),
        "distances_m": sorted({round(float(v), 3) for v in pos[:, 2]}),
        "elevation_deg": [round(float(pos[:, 1].min()), 1), round(float(pos[:, 1].max()), 1)],
        "sample_rate": a.sr,
        "taps": int(N),
        "convention": "pos = [方位°（正 = 右，0 = 正前，±180 = 正后）, 仰角°（正 = 上）, 距离 m]；ir = (点, [左, 右], 抽头)",
    }
    (out / "field_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"→ {out}：{len(pos)} 点，距离 {info['distances_m']} m，仰角 {info['elevation_deg']}°，{N} 抽头")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
