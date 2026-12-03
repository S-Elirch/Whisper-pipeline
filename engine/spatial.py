#!/usr/bin/env python3
r"""
spatial.py — 方位 × 仰角 × 距离的 HRTF 场、关键帧运动路径、时变双耳渲染（供 space_chain 与 UI 共用）

HRTF 场（data\hrir\field_*\field.npz + field_info.json）
  pos  (M, 3)  每个测量点的 [方位°, 仰角°, 距离 m]；方位 正 = 右、0 = 正前、±180 = 正后；仰角 正 = 上
  ir   (M, 2, N) 左耳、右耳
  sr
  field_info.json："normalized": true 表示各距离的数据被分别归一化过、传播延迟也被对齐掉了
  （TH Köln KU100 近场数据就是这样），渲染时加回：
    电平：有 "dist_gain_db"（数据发布方给的各距离增益表，如 KU100 的 0 / −9.65 / −12.1 / −15.7 / −20.4 dB）
          就按表，表中各点之间按 log 距离插值；没有表时按 1/r。
    延迟：(r − r_ref) / c，按分数延迟加回（渲染器 3 起；之前取整到采样，靠近 / 远离时高频会周期性下凹）。
  r_ref = 场内最近的测量距离，所以在最近距离上的结果与原来的单距离方位库一致。

取 IR（Field.query）
  位置先取整到缓存网格（方位、仰角 0.1°，距离 1 mm），再按取整后的位置计算：结果只取决于位置本身，
        不受之前查询过什么影响（渲染器 3 起；之前缓存键取整、内容却按第一次查询的精确位置算）。
  距离：在相邻两个测量距离之间按 log r 插值（电平随之按 dB 线性过渡）；超出范围时夹到边界。
  方向：只有水平面数据时，在相邻两个方位之间插值（仰角忽略）；有全球面数据时，在包含该方向的
        球面三角形里按重心坐标插值（先找最近的 3 个测量点，只检查它们周围的三角形；找不到再全量扫描）。
  混合：每只耳先对齐再混合波形形状，电平在对数域插值，到达时间线性插值（避免梳状滤波）。
        对齐（渲染器 3 起）：以权重最大的 IR 为基准，用 4 倍上采样的互相关 + 抛物线插值估计各 IR 的时差
        （亚采样精度），在频域按分数延迟移位。之前用整数采样的 argmax 主峰，会在相邻波峰之间跳，
        造成音色跳变和 ITD 以 2 个采样为单位跳动。做法参考 Matsumoto et al. 的到达时间校正、
        Pörschmann, Lübeck & Arend（AES 2023）的互相关时间对齐插值；亚采样精度见 Brinkmann & Weinzierl（2018）。
        环境变量 WP_SPATIAL_LEGACY=1 时改回旧的混合与整数延迟（只用于对比试听和回归测试）。

路径（Path）：关键帧 {t, az, el, dist, ease}；ease 是从这一帧到下一帧的过渡：
  linear 线性 / ease 缓入缓出 / in 渐快 / out 渐慢 / hold 保持到下一帧再跳变。
  方位不做取模，-90 → 270 表示从左经后方绕到右（UI 拖动时自动取最近的绕法）。
  time = "sec"（秒）或 "ratio"（0–1，按每个文件的时长伸缩）。

时变渲染（render）：帧长 2·hop 的升余弦窗、50 % 重叠（窗函数之和恒为 1），每帧用帧中心时刻的
  位置取 IR，卷积后重叠相加。位置不变时等价于普通卷积；位置变化时相邻帧的 IR 自然交叉淡化。
依赖：numpy、scipy。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import signal

C_SOUND = 343.0
EASES = ("linear", "ease", "in", "out", "hold")
LEGACY = os.environ.get("WP_SPATIAL_LEGACY") == "1"   # 只用于对比旧算法（渲染器 2 的混合与整数距离延迟）
XCORR_UP = 4   # 互相关上采样倍数（再加抛物线插值）；4 和 8 的精度测下来一样，4 更快


def _frac_shift(h: np.ndarray, d: float, n: int) -> np.ndarray:
    """沿最后一维把 h 向后移 d 个采样（d 可带小数），在长度 n 的循环缓冲里做（n 要留够余量）。"""
    w = np.fft.rfftfreq(n) * 2 * np.pi
    return np.fft.irfft(np.fft.rfft(h, n, axis=-1) * np.exp(-1j * w * d), n, axis=-1)


# --------------------------------------------------------------------------- #
# 混合多个 IR
# --------------------------------------------------------------------------- #
def mix_irs(irs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """irs (k, 2, N)、权重 w (k,) → (2, N)。每耳亚采样对齐后混合形状，电平对数插值，到达时间线性插值。"""
    if LEGACY:
        return _mix_irs_legacy(irs, w)
    w = np.asarray(w, dtype=np.float64)
    keep = w > 1e-9
    irs, w = irs[keep], w[keep] / w[keep].sum()
    if len(w) == 1:
        return np.asarray(irs[0], dtype=np.float64)
    k, _, N = irs.shape
    L = 4 * N                       # 循环缓冲留足余量，移位时头尾不会互相卷进来
    n = L * XCORR_UP
    wl = np.fft.rfftfreq(L) * 2 * np.pi
    r = int(np.argmax(w))           # 基准：权重最大的 IR
    ar = np.arange(k)
    out = np.zeros((2, N))
    for c in range(2):
        R = np.fft.rfft(irs[:, c], L, axis=1)
        nrm = np.linalg.norm(irs[:, c], axis=1) + 1e-12
        cc = np.fft.irfft(R * np.conj(R[r]), n, axis=1)      # 各 IR 与基准的互相关（上采样）
        p = np.argmax(cc, axis=1)
        d = np.where(p > n // 2, p - n, p).astype(np.float64)
        y0, y1, y2 = cc[ar, (p - 1) % n], cc[ar, p], cc[ar, (p + 1) % n]
        den = y0 - 2 * y1 + y2
        d = (d + np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.0), 0.0)) / XCORR_UP
        d[r] = 0.0                                           # d[i]：IR i 比基准晚多少采样
        S = np.sum((w / nrm)[:, None] * R * np.exp(1j * wl[None, :] * d[:, None]), axis=0)   # 都对齐到基准后加权
        shape = np.fft.irfft(S, L)
        shape /= np.linalg.norm(shape) + 1e-12
        lvl = float(np.exp(np.sum(w * np.log(nrm))))
        out[c] = _frac_shift(shape * lvl, float(np.sum(w * d)), L)[:N]                      # 到达时间：加权平均
    return out


def _mix_irs_legacy(irs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """渲染器 2 的混合：整数采样 argmax 主峰对齐。只在 WP_SPATIAL_LEGACY=1 时用。"""
    w = np.asarray(w, dtype=np.float64)
    keep = w > 1e-9
    irs, w = irs[keep], w[keep] / w[keep].sum()
    if len(w) == 1:
        return np.asarray(irs[0], dtype=np.float64)
    k, _, N = irs.shape
    out = np.zeros((2, N))
    for c in range(2):
        h = np.zeros((k, 2 * N))
        h[:, :N] = irs[:, c]
        p = np.argmax(np.abs(h), axis=1)
        nrm = np.linalg.norm(h, axis=1) + 1e-12
        shape = np.zeros(2 * N)
        for i in range(k):
            shape += w[i] * np.roll(h[i], -p[i]) / nrm[i]
        shape /= np.linalg.norm(shape) + 1e-12
        lvl = float(np.exp(np.sum(w * np.log(nrm))))
        out[c] = np.roll(shape * lvl, int(round(float(np.sum(w * p)))))[:N]
    return out


def _wrap(a):
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _unit(az, el):
    a, e = np.radians(az), np.radians(el)
    # x = 右，y = 前，z = 上
    return np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], axis=-1)


# --------------------------------------------------------------------------- #
# HRTF 场
# --------------------------------------------------------------------------- #
class Field:
    def __init__(self, pos: np.ndarray, ir: np.ndarray, sr: int, info: dict | None = None, name: str = ""):
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.pos[:, 0] = _wrap(self.pos[:, 0])
        self.pos[np.isclose(self.pos[:, 0], -180.0), 0] = 180.0
        self.ir = np.asarray(ir, dtype=np.float64)
        self.sr = int(sr)
        self.info = dict(info or {})
        # 各距离增益表（dB），{"0.25": 0, "0.5": -9.65, ...}：直接乘到对应距离的数据上
        self.gain_table = {float(k): float(v) for k, v in (self.info.get("dist_gain_db") or {}).items()}
        for k, v in self.gain_table.items():
            m = np.isclose(pos[:, 2], k)
            self.ir[m] *= 10 ** (v / 20)
        self.name = name
        self.normalized = bool(self.info.get("normalized", False))
        d = self.pos[:, 2]
        if np.all(np.isnan(d)):
            self.pos[:, 2] = 1.0
            self.dists = [None]
        else:
            self.dists = sorted({round(float(v), 4) for v in d})
        self.r_ref = float(self.dists[0]) if self.dists[0] is not None else 1.0
        self._sub: dict = {}
        for r in self.dists:
            idx = np.nonzero(np.isclose(self.pos[:, 2], r if r is not None else 1.0))[0]
            el = self.pos[idx, 1]
            if np.ptp(el) > 1.0 and len(idx) >= 8:  # 全球面（或至少多仰角）：球面三角剖分
                from scipy.spatial import ConvexHull

                v = _unit(self.pos[idx, 0], el)
                hull = ConvexHull(v)
                tri = hull.simplices  # (T, 3)
                M = v[tri].transpose(0, 2, 1)  # (T, 3, 3) 列 = 三个顶点
                inv = np.linalg.pinv(M)
                self._sub[r] = ("sphere", idx, tri, inv, (float(el.min()), float(el.max())))
            else:
                o = np.argsort(self.pos[idx, 0])
                self._sub[r] = ("circle", idx[o], self.pos[idx[o], 0])
        self.has_el = any(s[0] == "sphere" for s in self._sub.values())
        sph = [r for r, s in self._sub.items() if s[0] == "sphere" and r is not None]
        self.el_min_dist = min(sph) if sph else None  # 比这更近的距离只有水平面数据，仰角会逐渐失效
        self.el_range = (float(self.pos[:, 1].min()), float(self.pos[:, 1].max()))
        # 为最远距离预留的延迟；+1 给分数延迟移位后多出的一个采样
        self.max_delay = int(math.ceil(((self.dists[-1] or 1.0) - self.r_ref) / C_SOUND * self.sr)) + 1 if self.normalized else 0
        # 三角形快速查找：每个测量点属于哪些三角形，查找时只看最近 3 个点周围的三角形
        self._near: dict = {}
        for r, sub in self._sub.items():
            if sub[0] != "sphere":
                continue
            _, idx, tri, _, _ = sub
            inc: list[list[int]] = [[] for _ in range(len(idx))]
            for t, (a, b, c) in enumerate(tri):
                inc[a].append(t)
                inc[b].append(t)
                inc[c].append(t)
            self._near[r] = (_unit(self.pos[idx, 0], self.pos[idx, 1]), [np.asarray(x, dtype=int) for x in inc])
        self._cache: dict = {}

    # ---- 载入 ----
    @classmethod
    def load(cls, d: str | Path) -> "Field":
        d = Path(d)
        if (d / "field.npz").is_file():
            z = np.load(d / "field.npz")
            info = {}
            if (d / "field_info.json").is_file():
                info = json.loads((d / "field_info.json").read_text(encoding="utf-8"))
            return cls(z["pos"], z["ir"], int(z["sr"]), info, d.name)
        return cls.from_bank(d)

    @classmethod
    def from_bank(cls, d: str | Path) -> "Field":
        """旧式方位库（az_<角度>.wav）：只有水平面、单一距离（距离不可调）。"""
        import re

        from scipy.io import wavfile

        d = Path(d)
        pos, irs, sr = [], [], None
        for f in sorted(d.glob("az_*.wav")):
            m = re.match(r"az_([+-]?\d+(?:\.\d+)?)$", f.stem)
            if not m:
                continue
            try:
                import soundfile as sf

                x, s = sf.read(str(f), dtype="float64", always_2d=True)
            except ImportError:
                s, x = wavfile.read(str(f))
                if x.dtype.kind == "i":
                    x = x.astype(np.float64) / float(2 ** (8 * x.dtype.itemsize - 1))
                x = np.asarray(x, dtype=np.float64)
            sr = sr or int(s)
            pos.append([float(m.group(1)), 0.0, np.nan])
            irs.append(x.T)
        if not irs:
            raise SystemExit(f"{d} 里没有 az_<角度>.wav 或 field.npz")
        N = max(h.shape[1] for h in irs)
        ir = np.stack([np.pad(h, ((0, 0), (0, N - h.shape[1]))) for h in irs])
        info = {"label": d.name, "normalized": False}
        if (d / "bank_info.json").is_file():
            try:
                info.update(json.loads((d / "bank_info.json").read_text(encoding="utf-8")))
                info["normalized"] = False
            except Exception:
                pass
        return cls(np.array(pos), ir, int(sr), info, d.name)

    # ---- 扩散场曲线（field_df.py 写进 field_info.json 的 "df_eq"） ----
    def df_curve(self, dist: float | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """返回 (频率 Hz, 扩散场响应 dB)，按距离在 log r 上插值；没有曲线就返回 None。"""
        df = self.info.get("df_eq")
        if not df or not df.get("by_dist"):
            return None
        f = np.asarray(df["freqs_hz"], float)
        ks = sorted(df["by_dist"], key=float)
        ds = np.array([float(k) for k in ks])
        cs = np.array([df["by_dist"][k] for k in ks], float)
        d = float(dist) if dist is not None else (self.r_ref if self.r_ref is not None else float(ds[0]))
        if len(ds) == 1 or d <= ds[0]:
            return f, cs[0]
        if d >= ds[-1]:
            return f, cs[-1]
        j = int(np.searchsorted(ds, d))
        w = (math.log(d) - math.log(ds[j - 1])) / (math.log(ds[j]) - math.log(ds[j - 1]))
        return f, (1 - w) * cs[j - 1] + w * cs[j]

    # ---- 描述（给 UI） ----
    def describe(self) -> dict:
        has_d = self.dists[0] is not None and len(self.dists) > 1
        return {
            "label": self.info.get("label") or self.name,
            "license": self.info.get("license"),
            "attribution": self.info.get("attribution"),
            "dists": [d for d in self.dists if d is not None],
            "dist_adjustable": has_d,
            "has_el": self.has_el,
            "el_range": [round(self.el_range[0], 1), round(self.el_range[1], 1)],
            "points": int(len(self.pos)),
            "angles": sorted({round(float(a), 2) for a in self.pos[:, 0]}) if not self.has_el and len(self.pos) <= 72 else [],
            "normalized": self.normalized,
            "el_min_dist": self.el_min_dist,
            "dist_gain_db": [round(20 * math.log10(self.query(0.0, 0.0, d)[1]), 2) for d in self.dists if d is not None],
            "gain_model": ("table" if self.gain_table else "1/r") if self.normalized else "none",
            "has_df": bool((self.info.get("df_eq") or {}).get("by_dist")),
            "coverage": self.coverage(),
            "about": self.info.get("about"),  # 给界面的库说明（field_info.json 里手写）
        }

    def coverage(self) -> list[dict]:
        """每个测量距离的仰角覆盖：{"d": 距离, "el": [下, 上]}；只有水平面时 "el" 为 None。"""
        out = []
        for r, sub in self._sub.items():
            if r is None:
                continue
            out.append({"d": r, "el": [round(sub[4][0], 1), round(sub[4][1], 1)] if sub[0] == "sphere" else None})
        return sorted(out, key=lambda c: c["d"])

    # ---- 方向权重 ----
    def _dir_weights(self, r, az: float, el: float) -> tuple[np.ndarray, np.ndarray]:
        sub = self._sub[r]
        if sub[0] == "circle":
            idx, angs = sub[1], sub[2]
            if len(idx) == 1:
                return idx, np.ones(1)
            a = float(_wrap(az))
            ext = np.r_[angs - 360.0, angs, angs + 360.0]
            k = int(np.searchsorted(ext, a))
            a0, a1 = ext[k - 1], ext[k]
            i0, i1 = idx[(k - 1) % len(idx)], idx[k % len(idx)]
            if a1 - a0 < 1e-9:
                return np.array([i0]), np.ones(1)
            w = (a - a0) / (a1 - a0)
            return np.array([i0, i1]), np.array([1 - w, w])
        _, idx, tri, inv, elr = sub
        # 只有部分仰角的距离（KEMAR 实测 −25…35° 等）：先截到这个距离自己的仰角范围。
        # 否则越界方向会落在凸包「封顶」的大三角形上，混入方位相差很远的几个点。
        el = min(max(el, elr[0] + 1e-3), elr[1] - 1e-3) if elr[1] - elr[0] < 179.0 else el
        v = _unit(az, el)
        near = self._near.get(r)
        if near is not None:
            V, inc = near
            nb = np.argpartition(-(V @ v), 3)[:3]                 # 最近的 3 个测量点
            T = np.unique(np.concatenate([inc[j] for j in nb]))   # 它们周围的三角形
            bt = inv[T] @ v
            okt = np.all(bt >= -1e-9, axis=1) & (bt.sum(axis=1) > 0)
            if okt.any():
                t = int(T[okt].min())    # 和全量扫描一样取编号最小的有效三角形
                bw = np.clip(inv[t] @ v, 0, None)
                return idx[tri[t]], bw / (bw.sum() + 1e-12)
        b = inv @ v  # (T, 3)：找不到时全量扫描（与原来完全相同）
        ok = np.all(b >= -1e-9, axis=1) & (b.sum(axis=1) > 0)
        t = int(np.argmax(ok)) if ok.any() else int(np.argmax(b.min(axis=1)))
        bw = np.clip(b[t], 0, None)
        return idx[tri[t]], bw / (bw.sum() + 1e-12)

    def query(self, az: float, el: float = 0.0, dist: float | None = None) -> tuple[np.ndarray, float]:
        """返回 (IR (2, N + max_delay), 距离增益)。距离增益 = 相对 r_ref 的电平倍数（未归一化的场恒为 1）。"""
        if not self.has_el:
            el = 0.0
        else:
            el = float(np.clip(el, self.el_range[0], self.el_range[1]))
        # 先取整到缓存网格，再按取整后的位置计算：同一个缓存键永远对应同一个结果，不受查询历史影响
        az = round(float(_wrap(az)), 1)
        el = round(el, 1)
        if self.dists[0] is None:
            r = None
            dw = [(None, 1.0)]
        else:
            r = round(float(np.clip(dist if dist is not None else self.r_ref, self.dists[0], self.dists[-1])), 3)
            r = float(np.clip(r, self.dists[0], self.dists[-1]))
            k = int(np.searchsorted(self.dists, r))
            if k <= 0 or abs(self.dists[min(k, len(self.dists) - 1)] - r) < 1e-6:
                dw = [(self.dists[min(k, len(self.dists) - 1)], 1.0)]
            else:
                d0, d1 = self.dists[k - 1], self.dists[k]
                t = math.log(r / d0) / math.log(d1 / d0)
                dw = [(d0, 1 - t), (d1, t)]
        key = (az, el, r)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        ids, ws = [], []
        for rr, wd in dw:
            if wd <= 1e-9:
                continue
            i, w = self._dir_weights(rr, az, el)
            ids.append(i)
            ws.append(w * wd)
        ids, ws = np.concatenate(ids), np.concatenate(ws)
        h = mix_irs(self.ir[ids], ws)
        g = 1.0
        if self.normalized and r is not None:
            if self.gain_table:  # 增益已在数据里（按表），插值后的 IR 电平自然按 dB 过渡；g 只用于房间馈送与响度对齐
                g = 10 ** (sum(w * self.gain_table.get(d, 0.0) for d, w in dw) / 20) / 10 ** (self.gain_table.get(self.dists[0], 0.0) / 20)
                hg = h
            else:
                g = self.r_ref / r
                hg = h * g
            n = h.shape[1]
            exact = (r - self.r_ref) / C_SOUND * self.sr      # 传播延迟（采样，带小数）
            out = np.zeros((2, n + self.max_delay))
            if LEGACY:
                d0 = int(round(exact))
                out[:, d0 : d0 + n] = hg
            else:
                # 分数延迟：整数部分直接放，小数部分在频域移位。取整的话，距离变化时相邻帧的延迟差 1 个采样，
                # 交叉淡化瞬间相当于 |cos(πf/fs)| 的梳状滤波（16 kHz −6 dB），靠近 / 远离时高频周期性下凹。
                # 先按最近的整数放，再把整段缓冲移剩下的 ±0.5 个采样（保留起始点前的微小预振铃）。
                d0 = int(round(exact))
                out[:, d0 : d0 + n] = hg
                resid = exact - d0
                if abs(resid) > 1e-9:
                    out = _frac_shift(out, resid, 2 * out.shape[1])[:, : out.shape[1]]
        else:
            out = np.zeros((2, h.shape[1] + self.max_delay))
            out[:, : h.shape[1]] = h
        if len(self._cache) > 50000:
            self._cache.clear()
        self._cache[key] = (out, g)
        return out, g


# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #
def _ease(u: np.ndarray, kind: str) -> np.ndarray:
    if kind == "ease":
        return 0.5 - 0.5 * np.cos(np.pi * u)
    if kind == "in":
        return u * u
    if kind == "out":
        return 1 - (1 - u) ** 2
    if kind == "hold":
        return np.zeros_like(u)
    return u


class Path3:
    def __init__(self, obj: dict, defaults: dict | None = None):
        d = {"az": 90.0, "el": 0.0, "dist": None, **(defaults or {})}
        keys = []
        for k in obj.get("keys") or []:
            keys.append({
                "t": float(k.get("t", 0)),
                "az": float(k.get("az", d["az"])),
                "el": float(k.get("el", d["el"])),
                "dist": None if k.get("dist", d["dist"]) is None else float(k.get("dist", d["dist"])),
                "ease": k.get("ease", "ease") if k.get("ease", "ease") in EASES else "linear",
            })
        if not keys:
            raise ValueError("路径没有关键帧")
        keys.sort(key=lambda k: k["t"])
        known = [k["dist"] for k in keys if k["dist"] is not None]
        if known and len(known) < len(keys):   # 有的帧写了距离、有的没写：没写的沿用上一帧（开头没写的用第一个写了的）。核查 R7
            last = known[0]
            for k in keys:
                last = k["dist"] = k["dist"] if k["dist"] is not None else last
        self.keys = keys
        self.time = "ratio" if obj.get("time") == "ratio" else "sec"
        self.label = str(obj.get("label") or "")

    def to_json(self) -> dict:
        return {"time": self.time, "label": self.label, "keys": self.keys}

    def eval(self, t: np.ndarray, duration: float) -> dict:
        t = np.asarray(t, dtype=np.float64)
        kt = np.array([k["t"] for k in self.keys]) * (duration if self.time == "ratio" else 1.0)
        out = {}
        for p in ("az", "el", "dist"):
            vals = np.array([np.nan if k[p] is None else k[p] for k in self.keys], dtype=np.float64)
            if p == "dist" and np.all(np.isnan(vals)):
                out[p] = None
                continue
            y = np.full_like(t, vals[0])
            for i in range(len(kt) - 1):
                a, b = kt[i], kt[i + 1]
                m = (t >= a) & (t < b)
                if not m.any() or b <= a:
                    continue
                u = _ease((t[m] - a) / (b - a), self.keys[i]["ease"])
                y[m] = vals[i] + (vals[i + 1] - vals[i]) * u
            y[t >= kt[-1]] = vals[-1]
            out[p] = y
        return out

    def is_static(self) -> bool:
        k0 = self.keys[0]
        return all(abs(k["az"] - k0["az"]) < 1e-9 and abs(k["el"] - k0["el"]) < 1e-9 and k["dist"] == k0["dist"] for k in self.keys)


def static_path(az: float, el: float = 0.0, dist: float | None = None) -> Path3:
    return Path3({"keys": [{"t": 0, "az": az, "el": el, "dist": dist, "ease": "hold"}]})


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render(x: np.ndarray, sr: int, field: Field, path: Path3, hop: int = 256, chunk: int = 256,
           atten: float = 1.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """单声道 x → 双耳 y (n + L, 2)；同时返回逐样本的距离增益 g（room 馈送与响度对齐用）和摘要。
    atten：远近音量差的强度，1 = 物理值（数据给出的距离增益），0 = 不随距离变小声（只保留音色、耳间差、房间声比例），
    中间按 dB 线性缩放：实际增益 = g^atten。"""
    atten = float(min(max(atten, 0.0), 1.0))
    if sr != field.sr:
        raise ValueError(f"采样率不一致：音频 {sr}，HRTF {field.sr}")
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    dur = n / sr
    if path.is_static():
        k0 = path.keys[0]
        h, g = field.query(k0["az"], k0["el"], k0["dist"])
        if atten < 1.0:
            h, g = h * g ** (atten - 1.0), g ** atten
        nz = np.nonzero(np.any(np.abs(h) > 0, axis=0))[0]
        h = h[:, : (nz[-1] + 1 if len(nz) else 1)]  # 静止时去掉为最远距离预留的空白尾部
        y = np.stack([signal.fftconvolve(x, h[c]) for c in range(2)], axis=1)
        return y, np.full(len(y), g), {"frames": 1, "unique_irs": 1, "static": True, "atten": atten}
    H, W = hop, 2 * hop
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(W) / W)  # 周期升余弦，50 % 重叠和为 1
    K = int(math.ceil(n / H)) + 1
    tc = np.arange(K) * H / sr
    P = path.eval(tc, dur)
    dist = P["dist"] if P["dist"] is not None else [None] * K
    L = field.ir.shape[2] + field.max_delay
    nfft = 1 << int(math.ceil(math.log2(W + L - 1)))
    xp = np.zeros(K * H + W)
    xp[H : H + n] = x
    out = np.zeros(((K + 1) * H + nfft, 2))
    gk = np.ones(K)
    spec_cache: dict = {}
    for c0 in range(0, K, chunk):
        c1 = min(K, c0 + chunk)
        idx = np.arange(c0, c1)
        fr = np.stack([xp[k * H : k * H + W] for k in idx]) * win
        F = np.fft.rfft(fr, nfft, axis=1)
        Hs = np.empty((len(idx), 2, nfft // 2 + 1), complex)
        for j, k in enumerate(idx):
            key = (round(float(_wrap(P["az"][k])), 1), round(float(P["el"][k]), 1), None if dist[k] is None else round(float(dist[k]), 3))
            s = spec_cache.get(key)
            if s is None:
                h, g = field.query(P["az"][k], P["el"][k], dist[k])
                if atten < 1.0:
                    h, g = h * g ** (atten - 1.0), g ** atten
                s = (np.fft.rfft(h, nfft, axis=1), g)
                spec_cache[key] = s
            Hs[j], gk[k] = s
        Y = np.fft.irfft(F[:, None, :] * Hs, nfft, axis=2)  # (c, 2, nfft)
        for j, k in enumerate(idx):
            out[k * H : k * H + nfft] += Y[j].T
    y = out[H : H + n + L]
    g = np.interp(np.arange(len(y)) / sr, tc, gk)
    return y, g, {"frames": K, "unique_irs": len(spec_cache), "static": False, "atten": atten}


def sample_path(path: Path3, duration: float, n: int = 200) -> list[list[float]]:
    """给 JSON/UI 用的抽样轨迹 [[t, az, el, dist], ...]。"""
    t = np.linspace(0, duration, n)
    P = path.eval(t, duration)
    d = P["dist"] if P["dist"] is not None else np.full(n, np.nan)
    return [[round(float(a), 3), round(float(b), 2), round(float(c), 2), None if np.isnan(e) else round(float(e), 3)]
            for a, b, c, e in zip(t, P["az"], P["el"], d)]
