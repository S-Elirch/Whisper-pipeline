#!/usr/bin/env python3
r"""
sofa_to_bank.py — 把 SOFA（AES69）HRIR 转成 space_chain 用的方位库 az_<角度>.wav

  uv run --with h5py python tools\sofa_to_bank.py HRIR_CIRC360_NF025.sofa -o data\hrir\bank_ku100_nf025
  uv run --with h5py python tools\sofa_to_bank.py HRIR_CIRC360_NF050.sofa -o data\hrir\bank_ku100_nf050 --step 5

- 只取水平面（仰角 0°）；SOFA 方位角逆时针为正（左），本项目约定**正 = 右**，转换时取反。
- 声道：SOFA 接收器 0 = 左耳、1 = 右耳（脚本会用 90° 方位核对，不符时报错）。
- 采样率不是 --sr 时重采样；每个文件写成双声道 float wav（左, 右）。
- 同目录写 bank_info.json：来源文件、距离、角度步长，以及 SOFA 里的许可/作者等全局属性（用 h5py 读取时）。
依赖：numpy、scipy；读取 SOFA 需要 h5py（无 h5py 时在 Linux 上尝试用系统 libhdf5）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal


def log(m: str) -> None:
    print(m, file=sys.stderr, flush=True)


def read_sofa(path: Path) -> dict:
    try:
        import h5py

        with h5py.File(path, "r") as f:
            attrs = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in f.attrs.items()}
            return {
                "ir": np.asarray(f["Data.IR"], dtype=np.float64),
                "sr": float(np.asarray(f["Data.SamplingRate"]).ravel()[0]),
                "pos": np.asarray(f["SourcePosition"], dtype=np.float64),
                "attrs": attrs,
            }
    except ImportError:
        pass
    import ctypes

    try:
        L = ctypes.CDLL("libhdf5_serial.so.103")
    except OSError:
        try:
            L = ctypes.CDLL("libhdf5.so")
        except OSError:
            raise SystemExit("需要 h5py：uv run --with h5py python tools/sofa_to_bank.py ...")
    hid = ctypes.c_int64
    L.H5open()
    L.H5Fopen.restype = hid
    L.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, hid]
    L.H5Dopen2.restype = hid
    L.H5Dopen2.argtypes = [hid, ctypes.c_char_p, hid]
    L.H5Dget_space.restype = hid
    L.H5Dget_space.argtypes = [hid]
    L.H5Sget_simple_extent_ndims.argtypes = [hid]
    L.H5Sget_simple_extent_dims.argtypes = [hid, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    L.H5Dread.argtypes = [hid, hid, hid, hid, hid, ctypes.c_void_p]
    for fn in (L.H5Dclose, L.H5Sclose, L.H5Fclose):
        fn.argtypes = [hid]
    dbl = hid.in_dll(L, "H5T_NATIVE_DOUBLE_g").value
    f = L.H5Fopen(str(path).encode(), 0, 0)

    def rd(name):
        d = L.H5Dopen2(f, name.encode(), 0)
        s = L.H5Dget_space(d)
        n = L.H5Sget_simple_extent_ndims(s)
        dims = (ctypes.c_uint64 * max(n, 1))()
        L.H5Sget_simple_extent_dims(s, dims, None)
        a = np.empty(tuple(dims[i] for i in range(n)) or (1,), dtype=np.float64)
        L.H5Dread(d, dbl, 0, 0, 0, a.ctypes.data_as(ctypes.c_void_p))
        L.H5Sclose(s)
        L.H5Dclose(d)
        return a

    out = {"ir": rd("Data.IR"), "sr": float(rd("Data.SamplingRate").ravel()[0]), "pos": rd("SourcePosition"), "attrs": {}}
    L.H5Fclose(f)
    return out


def write_wav(p: Path, y: np.ndarray, sr: int) -> None:
    try:
        import soundfile as sf

        sf.write(str(p), y, sr, subtype="FLOAT")
    except ImportError:
        from scipy.io import wavfile

        wavfile.write(str(p), sr, y.astype(np.float32))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SOFA → 方位库")
    ap.add_argument("sofa")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--step", type=float, default=5.0, help="导出的方位间隔（度）；插值由 space_chain 完成")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--label", default=None, help="前端显示的名称")
    ap.add_argument("--license", default=None, help="数据许可，如 CC BY 4.0（写入 bank_info.json）")
    ap.add_argument("--attribution", default=None, help="署名/引用要求（写入 bank_info.json）")
    a = ap.parse_args(argv)

    S = read_sofa(Path(a.sofa))
    ir, pos, sr = S["ir"], S["pos"], S["sr"]
    if ir.ndim != 3 or ir.shape[1] != 2:
        raise SystemExit(f"Data.IR 形状 {ir.shape} 不是 (M, 2, N)")
    horiz = np.abs(pos[:, 1]) < 0.5
    dist = float(np.median(pos[horiz, 2]))
    # 核对声道：SOFA 方位 +90°（左）时，接收器 0 应更响
    i90 = int(np.argmin(np.abs(((pos[:, 0] - 90 + 180) % 360) - 180) + (~horiz) * 1e9))
    e = np.sum(ir[i90] ** 2, axis=1)
    if e[0] < e[1]:
        raise SystemExit("核对失败：SOFA 方位 +90° 时接收器 1 更响，声道顺序与约定不符")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for k in np.arange(0, 360, a.step):
        i = int(np.argmin(np.abs(((pos[:, 0] - k + 180) % 360) - 180) + (~horiz) * 1e9))
        h = ir[i]
        if int(sr) != a.sr:
            from math import gcd

            g = gcd(int(sr), a.sr)
            h = signal.resample_poly(h, a.sr // g, int(sr) // g, axis=1)
        ours = -((k + 180) % 360 - 180)  # SOFA 逆时针为正（左）→ 本项目正 = 右
        if abs(ours + 180) < 1e-9:
            ours = 180.0
        name = f"az_{ours:+g}.wav" if ours != 0 else "az_0.wav"
        write_wav(out / name, h.T, a.sr)
        n += 1
    info = {
        "label": a.label,
        "license": a.license,
        "attribution": a.attribution,
        "source": Path(a.sofa).name,
        "distance_m": dist,
        "step_deg": a.step,
        "sample_rate": a.sr,
        "taps": int(ir.shape[2] * a.sr / sr),
        "convention": "az 正 = 右，0 = 正前，±180 = 正后；声道 (左, 右)",
        "sofa_attributes": S["attrs"],
    }
    (out / "bank_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{Path(a.sofa).name}：距离 {dist} m，导出 {n} 个方位（步长 {a.step}°）→ {out}")
    lic = {k: v for k, v in S["attrs"].items() if k.lower() in ("license", "authorcontact", "organization", "title", "references", "comment")}
    if lic:
        log("SOFA 许可/来源信息：" + json.dumps(lic, ensure_ascii=False))
    else:
        log("未读到 SOFA 全局属性（需要 h5py）。许可请以数据发布页为准。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
