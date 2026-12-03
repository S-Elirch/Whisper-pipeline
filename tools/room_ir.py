#!/usr/bin/env python3
r"""
room_ir.py — 从公开 BRIR 截取「房间尾声」，并做合成房间 / 实测房间的 A/B 试听（试听版，不改主链路）

一、截取（extract）：BRIR → data\room_ir\<名字>.wav（双声道：左耳, 右耳）+ 同名 .json（测量值）+ .txt（出处与许可）
  uv run --with h5py python tools\room_ir.py extract BRIR_CR1_KU_ROTM_L.sofa --name wdr_cr1 --preset wdr
  uv run --with h5py python tools\room_ir.py extract BRIR_Classroom_LSC_KU100_P1_circ360.sofa --name thk_classroom --preset thk2021
  uv run python tools\room_ir.py extract air_binaural_office_1_1_1.mat air_binaural_office_0_1_1.mat --name air_office --preset air --dist 1
  （AIR 每只耳一个 .mat：先给左耳，再给右耳。文件名 air_binaural_<房间>_<声道>_<人头>_<距离序号>[_<方位>]：
    声道 1 = 左、0 = 右；人头 1 = 有人工头；距离序号见 load_air.m，如 office 1/2/3 = 1/2/3 m。）

  做法：
  - 取「声源在正前方」（--az，本项目约定：正 = 右）那一个头部朝向的 BRIR；SOFA 里头部转动记在 ListenerView，
    相对方位 = 声源方位 − 头部朝向（SOFA 逆时针为正，转换时取反）。
  - 找直达声起点（两耳中较大值首次超过峰值的 10%），起点之后 --cut-ms（默认 2.5 ms）以内置零：
    直达声由本项目的 HRTF 库负责，这里只留反射和尾声。输出的第 0 个采样 = 直达声到达时刻，
    所以反射相对直达声的时间关系不变。
  - 尾声按噪声底截断（包络降到噪声底 +3 dB 处，最长 --max-s），末尾 30 ms 淡出；统一重采样到 48 kHz。
  - 电平：除以直达声能量的平方根，即「直达声能量 = 1」。这样文件里保留了这间房原本的直混比。
  - .json 里记 T30（或 T20）、EDT、直混比、声源距离（SOFA 里有坐标时）。

二、试听（ab）：同一句话按同一位置渲染出 无 / 合成房间 / 各实测房间，单独存，并拼成一条 AB_<句名>.wav
  uv run python tools\room_ir.py ab <一句干声>.wav --field data\hrir\field_ku100_nf_3d_ext2 ^
      --az 90 --dist 0.25 --rooms data\room_ir\wdr_cr1.wav data\room_ir\thk_classroom.wav data\room_ir\air_office.wav

  - 渲染走 space_chain.chain（同样的起音柔化、HRTF、统一响度、削波保护），只把「空间量」那一步换掉：
    实测房间 = 单声道干声分别卷积左右两条尾声（直达声仍由 HRTF 库渲染）。
  - 湿声电平默认与合成房间相同（--amount 对应的湿声 dB，整段 RMS 校准一次），只比较「房间的音色和形状」。
  - --natural 时另出一版「按实测直混比」：湿声电平 = 这间房实测的尾声/直达声能量比，
    再按声源距离换算到参考距离（场内最近距离）。需要 .json 里有声源距离；是粗略换算，供参考。
依赖：numpy、scipy；读 SOFA 需要 h5py（uv run --with h5py）；engine\ 里的 space_chain.py、spatial.py、eq.py。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import signal

if __package__ in (None, ""):   # 直接运行（python tools\room_ir.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import space_chain as sc  # noqa: E402
from engine import spatial as sp  # noqa: E402
from engine import eq as peq  # noqa: E402

SR = 48000

PRESETS = {
    "wdr": (
        "来源：Philipp Stade, Benjamin Bernschütz, Maximilian Rühl（TH Köln）：\n"
        "  A Spatial Audio Impulse Response Compilation Captured at the WDR Broadcast Studios。\n"
        "  https://zenodo.org/records/3930833\n"
        "引用：P. Stade, B. Bernschütz, M. Rühl, \"A Spatial Audio Impulse Response Compilation Captured at the WDR\n"
        "  Broadcast Studios\", Proc. 27th Tonmeistertagung – VDT International Convention, 2012, pp. 1–17.\n"
        "测量：Neumann KU100 人工头，水平面 360 个头部朝向（1°）。\n"
        "许可：CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）\n"
    ),
    "thk2021": (
        "来源：Tim Lübeck, Johannes M. Arend, Christoph Pörschmann（TH Köln）：\n"
        "  A High-Resolution Spatial Room Impulse Response Database。https://zenodo.org/records/5031335\n"
        "引用：T. Lübeck, J. M. Arend, C. Pörschmann, \"A High-Resolution Spatial Room Impulse Response Database\",\n"
        "  Proc. 47th DAGA, Vienna, 2021.\n"
        "测量：Neumann KU100 人工头，水平面 360 个头部朝向。\n"
        "许可：CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）\n"
    ),
    "air": (
        "来源：Aachen Impulse Response (AIR) Database v1.4，RWTH Aachen University, IKS。\n"
        "  https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/\n"
        "引用：M. Jeub, M. Schäfer, P. Vary, \"A Binaural Room Impulse Response Database for the Evaluation of\n"
        "  Dereverberation Algorithms\", Proc. International Conference on Digital Signal Processing (DSP), 2009.\n"
        "测量：人工头（型号见数据集说明）。\n"
        "许可：MIT。再分发时须附上数据集压缩包里的 MIT 许可全文（放在同目录 LICENSE_AIR.txt）。\n"
    ),
}


def log(m: str) -> None:
    print(m, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
class _SofaFile:
    """SOFA（HDF5）的最小读取：优先 h5py；没有 h5py 时用系统 libhdf5（ctypes），同 sofa_to_bank.py。"""

    def __init__(self, p: Path):
        try:
            import h5py

            self._f = h5py.File(p, "r")
            self._h5py = True
        except ImportError:
            self._h5py = False
            self._open_ctypes(p)

    def _open_ctypes(self, p: Path) -> None:
        import ctypes

        for name in ("libhdf5_serial.so.103", "libhdf5.so", "hdf5.dll"):
            try:
                L = ctypes.CDLL(name)
                break
            except OSError:
                L = None
        if L is None:
            raise SystemExit("读 SOFA 需要 h5py：uv run --with h5py python tools/room_ir.py extract ...")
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
        L.H5Lexists.argtypes = [hid, ctypes.c_char_p, hid]
        L.H5Aexists.argtypes = [hid, ctypes.c_char_p]
        L.H5Aopen.restype = hid
        L.H5Aopen.argtypes = [hid, ctypes.c_char_p, hid]
        L.H5Aget_type.restype = hid
        L.H5Aget_type.argtypes = [hid]
        L.H5Tget_size.restype = ctypes.c_size_t
        L.H5Tget_size.argtypes = [hid]
        L.H5Tis_variable_str.argtypes = [hid]
        L.H5Aread.argtypes = [hid, hid, ctypes.c_void_p]
        for fn in (L.H5Dclose, L.H5Sclose, L.H5Fclose, L.H5Aclose, L.H5Tclose):
            fn.argtypes = [hid]
        self._L, self._ct = L, ctypes
        self._dbl = hid.in_dll(L, "H5T_NATIVE_DOUBLE_g").value
        self._fid = L.H5Fopen(str(p).encode(), 0, 0)
        if self._fid < 0:
            raise SystemExit(f"打不开 {p}")

    def has(self, name: str) -> bool:
        if self._h5py:
            return name in self._f
        return self._L.H5Lexists(self._fid, name.encode(), 0) > 0

    def read(self, name: str) -> np.ndarray:
        if self._h5py:
            return np.asarray(self._f[name], dtype=np.float64)
        L, ct = self._L, self._ct
        d = L.H5Dopen2(self._fid, name.encode(), 0)
        sp_ = L.H5Dget_space(d)
        k = L.H5Sget_simple_extent_ndims(sp_)
        dims = (ct.c_uint64 * max(k, 1))()
        L.H5Sget_simple_extent_dims(sp_, dims, None)
        a = np.empty(tuple(dims[i] for i in range(k)) or (1,), dtype=np.float64)
        L.H5Dread(d, self._dbl, 0, 0, 0, a.ctypes.data_as(ct.c_void_p))
        L.H5Sclose(sp_)
        L.H5Dclose(d)
        return a

    def attr(self, name: str | None, key: str) -> str | None:
        if self._h5py:
            o = self._f[name] if name else self._f
            v = o.attrs.get(key)
            if v is None:
                return None
            v = v.decode(errors="replace") if isinstance(v, bytes) else v
            return str(v[0] if isinstance(v, np.ndarray) and v.size == 1 else v)
        L, ct = self._L, self._ct
        o = L.H5Dopen2(self._fid, name.encode(), 0) if name else self._fid
        try:
            if L.H5Aexists(o, key.encode()) <= 0:
                return None
            at = L.H5Aopen(o, key.encode(), 0)
            t = L.H5Aget_type(at)
            if L.H5Tis_variable_str(t) > 0:
                p_ = ct.c_char_p()
                L.H5Aread(at, t, ct.byref(p_))
                v = (p_.value or b"").decode(errors="replace")
            else:
                b = ct.create_string_buffer(L.H5Tget_size(t))
                L.H5Aread(at, t, b)
                v = b.raw.split(b"\0")[0].decode(errors="replace")
            L.H5Tclose(t)
            L.H5Aclose(at)
            return v
        finally:
            if name:
                L.H5Dclose(o)

    def close(self) -> None:
        if self._h5py:
            self._f.close()
        else:
            self._L.H5Fclose(self._fid)


def _is_spherical(f: _SofaFile, name: str) -> bool:
    # 有的文件把 Type 和 Units 写反（如 TH Köln 2021 的 ListenerView），两个属性都看
    t = " ".join(x for x in (f.attr(name, "Type"), f.attr(name, "Units")) if x).lower()
    return "spher" in t or "degree" in t


def _pos(f: _SofaFile, name: str, m: int) -> tuple[np.ndarray | None, bool]:
    """SOFA 坐标变量 → ((M, 3) 原始值, 是否球坐标)。EmitterPosition 等 (E, 3, I) 取第一个发声器。"""
    if not f.has(name):
        return None, False
    v = f.read(name)
    if v.ndim == 3:
        v = v[:, :, 0] if v.shape[1] == 3 else v[0]
    if v.ndim == 1:
        v = v[None, :]
    if v.shape[-1] != 3 and v.shape[0] == 3:
        v = v.T
    v = v[:1] if name == "EmitterPosition" else v
    return (np.repeat(v, m, axis=0) if len(v) == 1 else v), _is_spherical(f, name)


def _cart(v: np.ndarray, sph: bool) -> np.ndarray:
    if not sph:
        return v
    az, el, r = np.radians(v[:, 0]), np.radians(v[:, 1]), v[:, 2]
    return np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], axis=1)


def read_sofa(p: Path, az: float) -> tuple[np.ndarray, int, dict]:
    f = _SofaFile(p)
    try:
        ir = f.read("Data.IR")  # SimpleFreeFieldHRIR / SingleRoomDRIR：(M, R, N)；MultiSpeakerBRIR：(M, R, E, N)
        if ir.ndim == 4:
            ir = ir[:, :, 0, :]
        sr = int(round(float(f.read("Data.SamplingRate").ravel()[0])))
        m = ir.shape[0]
        attrs = {k: f.attr(None, k) for k in ("SOFAConventions", "Title", "License", "AuthorContact", "Organization",
                                              "References", "RoomType", "RoomDescription", "Comment", "ListenerShortName")}
        src, s_sph = _pos(f, "SourcePosition", m)
        emi, e_sph = _pos(f, "EmitterPosition", m)
        lis, l_sph = _pos(f, "ListenerPosition", m)
        view, v_sph = _pos(f, "ListenerView", m)
    finally:
        f.close()
    if src is None:
        raise SystemExit(f"{p.name} 里没有 SourcePosition")
    pos = _cart(src, s_sph) + (_cart(emi, e_sph) if emi is not None else 0.0)  # 声源位置 = Source + Emitter（相对 Source）
    rel = pos - (_cart(lis, l_sph) if lis is not None else 0.0)
    src_az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    if view is None:
        view_az = np.zeros(m)
    elif v_sph:
        view_az = view[:, 0]  # 球坐标：直接取方位（半径可能是 0，不能转笛卡尔再求角度）
    else:
        view_az = np.degrees(np.arctan2(view[:, 1], view[:, 0]))
    rel_az = (src_az - view_az + 180.0) % 360.0 - 180.0  # SOFA：逆时针（左）为正
    want = -az  # 本项目：正 = 右
    k = int(np.argmin(np.abs((rel_az - want + 180.0) % 360.0 - 180.0)))
    dist = float(np.linalg.norm(rel[k]))
    if ir.shape[1] < 2:
        raise SystemExit(f"{p.name} 只有 {ir.shape[1]} 个接收器，不是双耳数据")
    meta = {"file": p.name, "index": k, "measurements": m, "rel_az_sofa": round(float(rel_az[k]), 2),
            "head_view_az_sofa": round(float(view_az[k]), 2), "source_dist_m": round(dist, 3) if dist > 0 else None,
            "sofa_attrs": {a: v for a, v in attrs.items() if v}}
    return ir[k, :2], sr, meta


def read_mat(p: Path) -> tuple[np.ndarray, int]:
    from scipy.io import loadmat

    d = loadmat(str(p), squeeze_me=True, struct_as_record=False)
    h = np.asarray(d["h_air"], dtype=np.float64).ravel()
    sr = SR
    info = d.get("air_info")
    if info is not None and hasattr(info, "fs"):
        sr = int(info.fs)
    return h, sr


def read_src(paths: list[str], az: float) -> tuple[np.ndarray, int, dict]:
    ps = [Path(x) for x in paths]
    if ps[0].suffix.lower() == ".sofa":
        return read_sofa(ps[0], az)
    if len(ps) == 2:  # 左耳、右耳各一个文件
        hs, srs = [], []
        for p in ps:
            if p.suffix.lower() == ".mat":
                h, s = read_mat(p)
            else:
                w, s = sc.read(p)
                h = w[:, 0]
            hs.append(h)
            srs.append(s)
        if srs[0] != srs[1]:
            raise SystemExit("左右两个文件的采样率不同")
        n = max(len(h) for h in hs)
        return np.stack([np.r_[h, np.zeros(n - len(h))] for h in hs]), srs[0], {"file": [p.name for p in ps]}
    w, s = sc.read(ps[0])
    if w.shape[1] != 2:
        raise SystemExit("单个 wav 必须是双声道（左耳, 右耳）；否则给左右两个文件")
    return w.T, s, {"file": ps[0].name}


# --------------------------------------------------------------------------- #
# 截取与测量
# --------------------------------------------------------------------------- #
def edc_db(e: np.ndarray) -> np.ndarray:
    c = np.cumsum(e[::-1])[::-1]
    return 10 * np.log10(c / (c[0] + 1e-30) + 1e-30)


def decay_time(e: np.ndarray, sr: int, hi: float, lo: float) -> float | None:
    d = edc_db(e)
    i0, i1 = np.argmax(d <= hi), np.argmax(d <= lo)
    if d[-1] > lo or i1 <= i0 + 2:
        return None
    t = np.arange(i0, i1) / sr
    slope = np.polyfit(t, d[i0:i1], 1)[0]
    return float(-60.0 / slope) if slope < 0 else None


def truncate_point(e: np.ndarray, sr: int, start: int, max_n: int) -> int:
    """包络（10 ms 平均）降到噪声底 +3 dB 的位置；噪声底取最后 10% 的平均能量。"""
    w = max(1, int(0.010 * sr))
    env = np.convolve(e, np.ones(w) / w, mode="same")
    noise = float(np.mean(e[-max(w, len(e) // 10):])) + 1e-30
    env_db = 10 * np.log10(env + 1e-30)
    thr = 10 * np.log10(noise) + 3.0
    below = np.nonzero(env_db[start:] <= thr)[0]  # 起点之后第一次降到阈值
    end = start + int(below[0]) if len(below) else len(e)
    return int(min(max(end, start + int(0.05 * sr)), max_n, len(e)))


def extract(h: np.ndarray, sr: int, cut_ms: float, max_s: float) -> tuple[np.ndarray, dict]:
    if sr != SR:
        h = np.stack([sc.resample(h[c][:, None], sr, SR)[:, 0] for c in range(2)])
        sr = SR
    a = np.max(np.abs(h), axis=0)
    n0 = int(np.argmax(a > 0.1 * a.max()))
    cut = n0 + int(round(cut_ms / 1000 * sr))
    pre = int(round(0.0005 * sr))
    e = np.sum(h**2, axis=0)
    end = truncate_point(e, sr, cut, n0 + int(max_s * sr))
    e_dir = float(np.sum(e[max(0, n0 - pre):cut]))
    full = h[:, n0:end].copy()
    tail = full.copy()
    k = cut - n0
    tail[:, :k] = 0.0
    fi = int(0.001 * sr)  # 1 ms 半汉宁淡入
    tail[:, k:k + fi] *= np.hanning(2 * fi)[:fi]
    fo = min(int(0.030 * sr), tail.shape[1] // 4)
    tail[:, -fo:] *= np.hanning(2 * fo)[fo:]
    e_tail = float(np.sum(tail**2))
    ef = np.sum(full**2, axis=0)
    t30 = decay_time(ef, sr, -5, -35)
    t20 = decay_time(ef, sr, -5, -25)
    edt = decay_time(ef, sr, 0, -10)
    tail /= np.sqrt(e_dir) + 1e-30  # 直达声能量 = 1
    info = {"sr": sr, "length_s": round(tail.shape[1] / sr, 3), "cut_ms": cut_ms,
            "T30_s": round(t30, 3) if t30 else None, "T20_s": round(t20, 3) if t20 else None,
            "EDT_s": round(edt, 3) if edt else None,
            "DRR_dB": round(10 * np.log10((e_dir + 1e-30) / (e_tail + 1e-30)), 2),
            "tail_over_direct_dB": round(10 * np.log10((e_tail + 1e-30) / (e_dir + 1e-30)), 2)}
    return tail, info


def _same_extract(o: Path, a) -> bool:
    """o（.wav / .txt）旁边的 .json 是这个工具上次用同名、同来源生成的 → 可以覆盖。"""
    js = o.with_suffix(".json")
    try:
        j = json.loads(js.read_text(encoding="utf-8"))
    except Exception:
        return False
    f = (j.get("source") or {}).get("file")
    return j.get("name") == a.name and (f if isinstance(f, list) else [f]) == [Path(x).name for x in a.src]


def cmd_extract(a) -> int:
    out = Path(a.out) / f"{a.name}.wav"
    # 写任何文件之前整批检查：不写到读入的文件上，不覆盖认不出的文件（Codex 20261203 F00）
    sc.check_outputs([Path(x) for x in a.src], [out, out.with_suffix(".txt"), out.with_suffix(".json")],   # 三个文件都要查：同名的无关 .json 也不覆盖
                     ours=lambda o, i: _same_extract(o, a), overwrite=a.overwrite)
    h, sr, meta = read_src(a.src, a.az)
    if a.dist is not None:
        meta["source_dist_m"] = a.dist
    tail, info = extract(h, sr, a.cut_ms, a.max_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    from scipy.io import wavfile   # 固定写 32 bit 浮点（不随有没有 soundfile 变成 24 bit），哪台电脑生成的格式都一样
    wavfile.write(str(out), SR, tail.T.astype(np.float32))
    js = {"name": a.name, "source": meta, "az_project": a.az, **info, "preset": a.preset}
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
    credit = PRESETS.get(a.preset, "") if a.preset else ""
    src_files = meta.get("file")
    lic = (meta.get("sofa_attrs") or {}).get("License")
    if lic:
        credit += f"文件内 License 属性：{lic}（与上面的许可不同时，以数据集发布页的现行许可为准）\n"
    credit += (f"\n使用的文件：{', '.join(src_files) if isinstance(src_files, list) else src_files}"
               + (f"（第 {meta['index']} 个测量，相对方位 {meta['rel_az_sofa']}°）" if "index" in meta else "") + "\n"
               "本项目的改动：只取一个头部朝向；直达声起点后 "
               f"{a.cut_ms:g} ms 以内置零（直达声改由 HRTF 库渲染）；按噪声底截断并淡出；重采样到 48 kHz；"
               "电平按直达声能量归一。\n数据按原许可提供，原作者与本项目都不对数据作任何保证。\n")
    out.with_suffix(".txt").write_text(credit, encoding="utf-8")
    rt = info["T30_s"] or info["T20_s"]
    log(f"{out}  长 {info['length_s']} s  T30 {info['T30_s']}  T20 {info['T20_s']}  EDT {info['EDT_s']}  "
        f"直混比 {info['DRR_dB']} dB" + (f"  声源距离 {meta['source_dist_m']} m" if meta.get("source_dist_m") else "")
        + ("" if rt else "  （动态范围不够，没算出衰减时间）"))
    return 0


# --------------------------------------------------------------------------- #
# A/B 试听
# --------------------------------------------------------------------------- #
_CAP: dict = {}
_render0 = sp.render
_add_room0 = sc.add_room


def _render_capture(x, sr, field, path, *args, **kw):
    _CAP["x"] = np.asarray(x, dtype=np.float64)
    return _render0(x, sr, field, path, *args, **kw)


def measured_room(tail: np.ndarray, label: str, wet_db_override: float | None = None):
    def add_room(y, sr, amount, feed=None, seed=7, **kw):   # 新版 chain 还会传 mono / ir_id / w，这里不用
        prm = sc.room_params(amount)
        if prm is None:
            return y, None
        x = _CAP["x"]
        pad = tail.shape[1]
        yd = np.vstack([y, np.zeros((pad, 2))])
        fd = yd if feed is None else np.vstack([feed, np.zeros((pad, 2))])
        wet = np.zeros_like(yd)
        for c in range(2):
            w = signal.fftconvolve(x, tail[c])
            n = min(len(w), len(yd))
            wet[:n, c] = w[:n]
        wet = signal.sosfilt(peq.biquad("highpass", 80, 0, 0.71, sr)[None, :], wet, axis=0)
        wet_db = prm["wet_db"] if wet_db_override is None else wet_db_override
        wet *= np.sqrt(np.mean(fd**2)) * 10 ** (wet_db / 20) / (np.sqrt(np.mean(wet**2)) + 1e-20)
        return yd + wet, {"amount": prm["amount"], "wet_db": round(wet_db, 2), "ir": label, "hp_hz": 80}
    return add_room


def render_one(x, sr, a, field, path, room_fn, amount):
    sp.render = _render_capture
    sc.add_room = room_fn or _add_room0
    try:
        opt = SimpleNamespace(eq=None, attack_ms=a.attack_ms, release_ms=a.release_ms, comp=0.0, comp_max_db=4.0,
                              df_eq=a.df_eq, df_max_db=12.0, dist_atten=a.dist_atten, room=amount, level_by="near",
                              bed_db=None, bed_native=False, level_db=a.level_db,
                              room_ir="synth")   # 「1_合成」那一版明确用合成房间（以前没写，默认成了实测办公室）；实测版由 room_fn 换掉 add_room
        ya, sr2, meta = sc.chain(x, sr, opt, field=field, path=path, ir=None, sr_ir=field.sr)
    finally:
        sp.render = _render0
        sc.add_room = _add_room0
    y, _ = sc.finish(ya, sr2, None)
    return y, sr2, meta["room"]


def _ab_tags(rooms: list[tuple], a, r_ref: float) -> list[tuple]:
    """每个输入要出的版本：(标签, 尾声, 湿声电平覆盖)。"""
    vers = [("0_无", None, None), ("1_合成", None, None)]
    for i, (name, t, info) in enumerate(rooms):
        vers.append((f"{i + 2}_{name}", (t, name), None))
        d = (info.get("source") or {}).get("source_dist_m")
        if a.natural and d and info.get("tail_over_direct_dB") is not None:
            vers.append((f"{i + 2}n_{name}_实测比", (t, name), info["tail_over_direct_dB"] + 20 * np.log10(r_ref / d)))
    return vers


def cmd_ab(a) -> int:
    field = sp.Field.load(a.field)
    path = sp.static_path(a.az, a.el, a.dist)
    out = Path(a.out)
    rooms = []
    for r in a.rooms:
        t, s = sc.read(Path(r))
        if s != field.sr:
            t = sc.resample(t, s, field.sr)
        js = Path(r).with_suffix(".json")
        info = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {}
        rooms.append((Path(r).stem, t.T, info))
    # 写任何文件之前整批检查（Codex 20261203 F00）：输入、尾声（含旁边的 .json）都不能被写到；同名的成品只认这个工具生成的
    tags = [t for t, _, _ in _ab_tags(rooms, a, field.r_ref)]
    ins = [Path(f) for f in a.inputs] + [Path(r) for r in a.rooms] + [Path(r).with_suffix(".json") for r in a.rooms]
    plan, srcs = [], []
    for f in a.inputs:
        st = Path(f).stem
        for o in [out / f"{st}__{t}.wav" for t in tags] + [out / f"AB_{st}.wav", out / f"AB_{st}.txt"]:
            plan.append(o)
            srcs.append(Path(f))
    def ours(o: Path, i: int) -> bool:   # 同一批的 A/B 说明在、写着播放顺序 → 是这个工具上次生成的
        t = out / f"AB_{srcs[i].stem}.txt"
        try:
            return t.read_text(encoding="utf-8").startswith("播放顺序：")
        except OSError:
            return False
    sc.check_outputs(ins, plan, sources=srcs, ours=ours, overwrite=a.overwrite)
    out.mkdir(parents=True, exist_ok=True)
    for f in a.inputs:
        f = Path(f)
        x, sr = sc.read(f)
        x = x.mean(axis=1)
        vers = [(tag, measured_room(*tn, nat) if tn else None, 0.0 if tag == "0_无" else a.amount)
                for tag, tn, nat in _ab_tags(rooms, a, field.r_ref)]
        parts, gap = [], None
        for tag, fn, amt in vers:
            y, sr2, room = render_one(x, sr, a, field, path, fn, amt)
            sc.write(out / f"{f.stem}__{tag}.wav", y, sr2)
            rt = "" if not room else f"  湿 {room['wet_db']:g} dB" + (f"，RT60 {room['rt60']:g} s" if "rt60" in room else "")
            log(f"{f.stem}__{tag}{rt}")
            gap = np.zeros((int(0.8 * sr2), 2))
            parts += [y, gap]
        sc.write(out / f"AB_{f.stem}.wav", np.vstack(parts[:-1]), sr2)
        (out / f"AB_{f.stem}.txt").write_text("播放顺序：" + " → ".join(v[0] for v in vers) + "\n", encoding="utf-8")
    log(f"写到 {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="公开 BRIR → 房间尾声；合成 / 实测房间 A/B 试听")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("src", nargs="+", help="一个 .sofa / 双声道 .wav，或左右耳两个 .mat / .wav")
    e.add_argument("--name", required=True)
    e.add_argument("-o", "--out", default="data/room_ir")
    e.add_argument("--az", type=float, default=0.0, help="取哪个相对方位的 BRIR（正 = 右，默认正前方）")
    e.add_argument("--cut-ms", type=float, default=2.5, help="直达声起点之后置零的长度")
    e.add_argument("--max-s", type=float, default=1.5, help="尾声最长秒数")
    e.add_argument("--dist", type=float, default=None, help="声源距离（m）；SOFA 里有坐标时不用给，.mat / .wav 来源手动填")
    e.add_argument("--preset", choices=sorted(PRESETS), default=None, help="写进 .txt 的出处与许可")
    e.add_argument("--overwrite", action="store_true", help="同名文件不是这个工具上次生成的也覆盖（输入文件永远不覆盖）")
    b = sub.add_parser("ab")
    b.add_argument("inputs", nargs="+")
    b.add_argument("--rooms", nargs="+", required=True)
    b.add_argument("--field", default="data/hrir/field_ku100_nf_3d_ext2")
    b.add_argument("--az", type=float, default=90.0)
    b.add_argument("--el", type=float, default=0.0)
    b.add_argument("--dist", type=float, default=None)
    b.add_argument("--amount", type=float, default=0.5, help="空间量（湿声电平按它，与合成房间相同）")
    b.add_argument("--natural", action="store_true", help="另出一版按实测直混比换算的湿声电平")
    b.add_argument("--attack-ms", type=float, default=10.0)
    b.add_argument("--release-ms", type=float, default=40.0)
    b.add_argument("--df-eq", type=float, default=0.0)
    b.add_argument("--dist-atten", type=float, default=0.5)
    b.add_argument("--level-db", type=float, default=-20.0)
    b.add_argument("-o", "--out", default="out/room_ab")
    b.add_argument("--overwrite", action="store_true", help="同名文件不是这个工具上次生成的也覆盖（输入文件永远不覆盖）")
    a = ap.parse_args(argv)
    return cmd_extract(a) if a.cmd == "extract" else cmd_ab(a)


if __name__ == "__main__":
    sys.exit(main())
