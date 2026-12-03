#!/usr/bin/env python3
r"""
space_chain.py — 空间化后处理链：起音柔化 →（可选）补偿 EQ → HRTF 空间化 → 房间声 → 底噪 → 统一响度

  # HRTF 场（spatial.py）：方位 + 距离 + 仰角，可做动态路径
  uv run python engine\space_chain.py apply <输入> -o out\space --field data\hrir\field_ku100_nf_3d_ext2 --az 45 --dist 0.6 --el 20
  uv run python engine\space_chain.py apply <输入> -o out\space --field data\hrir\field_ku100_nf_3d_ext2 --path 路径.json
  #   路径 JSON：{"time": "sec" | "ratio", "keys": [{"t": 0, "az": -90, "el": 0, "dist": 0.25, "ease": "ease"}, ...]}
  #   --level-by actual：统一响度按实际电平（默认 near = 按最近距离时的电平，保留远近响度差）
  # 用实录房间底噪（同一设备、同一房间录 10 s 左右不说话）
  uv run python engine\space_chain.py apply <输入> -o out\space --field data\hrir\field_ku100_nf_3d_ext2 --room-tone data\room_tone\<文件>.wav
  # 也可以用单个双耳 IR（--ir，左右两声道）或多方位 IR 库（--irbank，目录里放 az_<角度>.wav）代替 HRTF 场
  # 生成 HRTF 场：sofa_to_field.py（KU100 近场用 --gains ku100，KEMAR 近场用 --gains phys）

步骤说明
  1 起音柔化：检测"静音 ≥ 150 ms 之后"的短句起点，做 --attack-ms 的升余弦淡入；句尾 --release-ms 淡出；
    停顿处原有的残余噪声（如参考 A 的底噪）一并清掉，由第 4 步的统一底噪接管。
  2 补偿 EQ：近耳 IR 幅频响应的反向曲线（1/3 倍频程平滑、限幅 ±4 dB）× --comp。
    用途：参考本身是双耳录音时，输出已带近耳染色，再过 HRIR 会重复染色。
    （界面里已不用这一步，改为音色 EQ 的「按参考匹配」：直接比较贴耳渲染结果和参考录音，见 eq_match.py。）
  2b 库均衡（--df-eq，仅 HRTF 场）：按库的扩散场曲线（field_df.py 算好存在 field_info.json）取反、限幅 ±--df-max-db、× 强度。
    去掉的是不随方向变化的染色（人头模型的耳道 / 传声器），方向线索不变；与第 2 步的用途不同，可以同时用。
  3 HRIR：与 FIR 卷积（左右耳各一条，单声道输入 → 立体声输出）。
  4 房间底噪：不过 HRIR（环境声是弥散的），左右去相关；电平 = 语音段电平（响度前 5% 帧）− --bed-db；首尾 200 ms 淡入淡出。
  用 HRTF 场时，第 3 步换成 spatial.render（静止 = 普通卷积；动态路径 = 分帧时变卷积），
    空间量的房间声与第 4 步、统一响度都按"去掉距离衰减"的信号计算：声源远去时直达声变小、房间声不变。
依赖：numpy、scipy、soundfile（无 soundfile 时用 scipy 读写 wav）；同目录的 eq.py、spatial.py（engine\）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import signal

if __package__ in (None, ""):   # 直接运行（python engine\space_chain.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import eq as peq  # noqa: E402
from engine import spatial as sp  # noqa: E402

EXTS = (".wav", ".flac")


def log(m: str) -> None:
    print(m, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def read(p: Path) -> tuple[np.ndarray, int]:
    """返回 (样本数, 声道) 的 float64，满幅 = 1。"""
    try:
        import soundfile as sf

        x, sr = sf.read(str(p), dtype="float64", always_2d=True)
        return x, int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, x = wavfile.read(str(p))
        if x.dtype.kind == "i":
            x = x.astype(np.float64) / float(2 ** (8 * x.dtype.itemsize - 1))
        elif x.dtype.kind == "u":
            x = (x.astype(np.float64) - 128) / 128
        x = np.asarray(x, dtype=np.float64)
        return (x[:, None] if x.ndim == 1 else x), int(sr)


def require_finite(y: np.ndarray, what: str) -> None:
    """有 NaN / 无穷大就报错（音频核查 P1-7：写成整数 WAV 时会变成满幅的样本）。"""
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{what}里有无效的采样值（NaN 或无穷大），文件可能坏了")


def write(p: Path, y: np.ndarray, sr: int) -> None:
    require_finite(y, f"要写出的 {p.name} ")   # 最后一道：任何结果都不会带着无效值写进 WAV
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(p), y, sr, subtype="PCM_24")
    except ImportError:
        from scipy.io import wavfile

        wavfile.write(str(p), sr, y.astype(np.float32))


def check_outputs(inputs: list[Path], outputs: list[Path], sources: list[Path] | None = None,
                  ours=None, overwrite: bool = False) -> None:
    """命令行写文件之前的检查（核查 B02、20261202e）：
    - 不写到任何输入文件上（inputs 要包括所有读的文件：主输入、底噪、IR、路径 JSON……）；
    - 同一批里不能有两个输出重名；
    - 已经存在的同名文件：ours(输出, 第几个) 认得出是这个工具上次给同一个输入生成的才覆盖；认不出就停下，除非 overwrite。
    sources[i] = 生成 outputs[i] 的输入（报冲突时用）。有冲突就整批不写、列出冲突。"""
    key = lambda p: os.path.normcase(str(Path(p).resolve()))   # noqa: E731
    ins = {key(p): p for p in inputs if p}
    seen: dict[str, Path] = {}
    bad: list[str] = []
    for i, o in enumerate(outputs):
        for q in (o, o.with_suffix(".json")):
            if key(q) in ins:
                bad.append(f"{q} 是输入文件，不能被覆盖")
        if not overwrite and o.exists() and key(o) not in ins and not (ours and ours(o, i)):
            bad.append(f"{o} 已经存在，而且不是这个工具上次给同一个输入生成的结果（要覆盖请加 --overwrite，或换 -o / --suffix）")
        k = key(o)
        src = sources[i] if sources else o
        if k in seen:
            bad.append(f"{seen[k]} 和 {src} 都会写成 {o}（文件名相同；请分开处理，或换 -o / --suffix）")
        else:
            seen[k] = src
    if bad:
        raise SystemExit("没有写任何文件：\n  " + "\n  ".join(dict.fromkeys(bad)))


def collect(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS)
        elif any(ch in it for ch in "*?"):
            out += sorted(f for f in Path(".").glob(it) if f.suffix.lower() in EXTS)
        elif p.is_file():
            out.append(p)
        else:
            raise SystemExit(f"找不到: {it}")
    return out


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from math import gcd

    g = gcd(sr, target)
    return signal.resample_poly(x, target // g, sr // g, axis=0)


# --------------------------------------------------------------------------- #
# 1 起音柔化
# --------------------------------------------------------------------------- #
def soften(x: np.ndarray, sr: int, attack_ms: float, release_ms: float, rel_db: float = -45.0,
           min_gap_ms: float = 150.0, hang_ms: float = 80.0) -> tuple[np.ndarray, int]:
    h = int(0.005 * sr)
    n = len(x) // h
    e = 10 * np.log10(np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) + 1e-20)
    if n == 0:   # 不到 5 ms：没法判断起音，原样返回
        return x.copy(), 0
    act = e > e.max() + rel_db
    k = int(hang_ms / 5)
    # 前后延 hang。用 full 再取中间 n 个：mode="same" 在音频比核短（< 165 ms）时返回的是核的长度（核查 R1）
    act = np.convolve(act.astype(float), np.ones(2 * k + 1))[k : k + n] > 0
    # 合并短于 min_gap 的停顿
    gap = int(min_gap_ms / 5)
    i = 0
    while i < n:
        if not act[i]:
            j = i
            while j < n and not act[j]:
                j += 1
            if 0 < i and j < n and (j - i) < gap:
                act[i:j] = True
            i = j
        else:
            i += 1
    g = np.repeat(act.astype(float), h)
    g = np.r_[g, np.full(len(x) - len(g), g[-1] if len(g) else 1.0)]
    # 非对称平滑：上升沿 attack，下降沿 release（升余弦）
    out = np.empty_like(g)
    a_n, r_n = max(1, int(attack_ms * sr / 1000)), max(1, int(release_ms * sr / 1000))
    out[:] = g
    d = np.diff(np.r_[0.0, g, 0.0])
    ups, downs = np.nonzero(d > 0)[0], np.nonzero(d < 0)[0]
    for u in ups:
        L = min(a_n, len(x) - u)
        out[u : u + L] = 0.5 - 0.5 * np.cos(np.pi * np.arange(L) / a_n)
    for dn in downs:
        s = max(0, dn - r_n)
        L = dn - s
        if L > 0:
            out[s:dn] = np.minimum(out[s:dn], 0.5 + 0.5 * np.cos(np.pi * np.arange(L) / r_n))
    return x * out[:, None] if x.ndim == 2 else x * out, len(ups)


# --------------------------------------------------------------------------- #
# 2 补偿 EQ
# --------------------------------------------------------------------------- #
def comp_fir(ir_near: np.ndarray, sr: int, strength: float, max_db: float = 4.0, ntaps: int = 2047) -> np.ndarray:
    nfft = 8192
    f = np.fft.rfftfreq(nfft, 1 / sr)
    m = 20 * np.log10(np.abs(np.fft.rfft(ir_near, nfft)) + 1e-12)
    m -= np.interp(1000, f, m)  # 以 1 kHz 为 0 dB，只补形状不补总增益
    sm = np.empty_like(m)
    for i, fi in enumerate(f):  # 1/3 倍频程平滑
        if fi < 20:
            sm[i] = m[i]
            continue
        sel = (f >= fi / 2 ** (1 / 6)) & (f <= fi * 2 ** (1 / 6))
        sm[i] = m[sel].mean()
    inv = np.clip(-sm, -max_db, max_db) * strength
    inv[f < 40] = 0
    gains = 10 ** (inv / 20)
    return signal.firwin2(ntaps, f / (sr / 2), gains)


def df_fir(freqs: np.ndarray, curve_db: np.ndarray, sr: int, strength: float, max_db: float = 12.0, ntaps: int = 2047) -> np.ndarray:
    """库均衡：扩散场响应取反（限幅 ±max_db）× 强度 → 线性相位 FIR。curve_db 已在 300 Hz 以下 / 16 kHz 以上置平。"""
    f = np.linspace(0, sr / 2, 1025)
    c = np.interp(f, freqs, curve_db, left=curve_db[0], right=curve_db[-1])
    gains = 10 ** (np.clip(-c, -max_db, max_db) * strength / 20)
    return signal.firwin2(ntaps, f / (sr / 2), gains)


# --------------------------------------------------------------------------- #
# 4 房间底噪
# --------------------------------------------------------------------------- #
def synth_bed(n: int, sr: int, seed: int = 0) -> np.ndarray:
    """合成环境底噪：粉红噪声，约 120 Hz–7 kHz 带通（2 阶），左右部分去相关。"""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, 3))
    b, a = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
    p = signal.lfilter(b, a, w, axis=0)  # 粉红
    sos = signal.butter(2, [120, 7000], "band", fs=sr, output="sos")
    p = signal.sosfilt(sos, p, axis=0)
    st = np.stack([0.6 * p[:, 0] + 0.4 * p[:, 2], 0.6 * p[:, 1] + 0.4 * p[:, 2]], axis=1)
    return st / (np.sqrt(np.mean(st**2, axis=0, keepdims=True)) + 1e-12)  # 每声道 RMS = 1


def loop_bed(tone: np.ndarray, n: int, sr: int, normalize: bool = True) -> np.ndarray:
    """底噪素材不够长时首尾交叉淡化（0.3 s）循环到 n 个采样。
    交叉段最多取素材的一半：素材不到 0.6 s 时也能每轮往前推进（音频核查 P1-2：以前 0.3 s 以内的素材报错、
    恰好 0.3 s 的永远停不下来）。预先分配整段，不再每轮复制前面的内容。0.6 s 以上的素材结果和以前逐位相同。"""
    if tone.ndim == 1:
        tone = tone[:, None]
    if len(tone) == 0:
        raise ValueError("实录底噪是空的（没有采样）")
    if tone.shape[1] == 1:
        tone = np.repeat(tone, 2, axis=1)
    tone = tone[:, :2]
    L = len(tone)
    if L >= n:
        out = tone[:n].astype(np.float64)
    else:
        xf = min(int(0.3 * sr), L // 2)
        fade = np.linspace(0, 1, xf)[:, None]
        out = np.empty((n, 2))
        out[:L] = tone
        pos = L
        while pos < n:
            if xf:
                out[pos - xf:pos] = out[pos - xf:pos] * (1 - fade) + tone[:xf] * fade
            k = min(L - xf, n - pos)
            out[pos:pos + k] = tone[xf:xf + k]
            pos += k
    return out / (np.sqrt(np.mean(out**2, axis=0, keepdims=True)) + 1e-12) if normalize else out


def speech_level_db(y: np.ndarray, sr: int) -> float:
    h = int(0.02 * sr)
    ys = y if y.ndim == 2 else y[:, None]
    lv = []
    for c in range(ys.shape[1]):  # 取较响的声道（近耳）
        m = ys[:, c]
        n = len(m) // h
        if n == 0:   # 不到 20 ms：整段算一个电平
            lv.append(float(10 * np.log10(np.mean(m ** 2) + 1e-20)) if len(m) else -200.0)
            continue
        e = 10 * np.log10(np.mean(m[: n * h].reshape(n, h) ** 2, axis=1) + 1e-20)
        lv.append(float(np.percentile(e, 95)))
    return max(lv)


# --------------------------------------------------------------------------- #
# 近耳小房间混响（「空间量」一个旋钮）
#   干声直通、音量与声像不变；湿声 = 4 个弱早期反射 + 短扩散尾声，
#   湿声 EQ（高通 180 Hz、低通 6 kHz），少量扩散到另一侧；湿声电平按整段 RMS 校准一次。
# --------------------------------------------------------------------------- #
ROOM_ER_MS = (9.0, 14.0, 22.0, 29.0)
ROOM_ER_GAIN = (1.0, 0.75, 0.55, 0.4)
ROOM_ER_CROSS = (0.4, 1.0, 0.6, 1.0)  # 各反射漏到另一耳的相对比例（乘以宽度）
ROOM_WIDTH = 0.35  # 窄到中等
ROOM_SEED = 7  # 房间尾声噪声的默认种子（配方里每句可以单独记）
RENDERER_VERSION = 3  # 渲染器版本：改动会改变声音的处理时递增，并在 script.py 的 RENDERERS 里登记

# 房间声（「空间量」）：默认用实测房间尾声（data/room_ir/<id>.wav，第 0 个采样 = 直达声到达时刻，已去掉直达声）；"synth" = 原来的合成小房间
ROOM_IR_DIR = Path(__file__).resolve().parents[1] / "data" / "room_ir"
ROOM_IR_DEFAULT = "air_office"
ROOM_IR_CHOICES = ("air_office", "synth")
# 近距离自动减少房间声：比 ROOM_NEAR_REF 近时，送进房间的信号 × (d / ROOM_NEAR_REF) ^ ROOM_NEAR_EXP。
# 两个方案（0.25 m 处都是约 −12 dB）：1.0 m / 1.0（默认）或 0.6 m / 1.58（0.6 m 以外不减）。只改这里
ROOM_NEAR_REF = 1.0
ROOM_NEAR_EXP = 1.0
ROOM_NEAR_SMOOTH_MS = 20.0


def room_params(amount: float) -> dict | None:
    """空间量 0–1 → 湿声电平与 RT60。0 = 关；0.5 = 默认（-24 dB、0.18 s）；1 = 高档（-18 dB、0.30 s）。"""
    t = float(np.clip(amount, 0.0, 1.0))
    if t <= 0:
        return None
    wet_db = -30.0 + 12.0 * t
    rt60 = 0.12 + 0.12 * t if t <= 0.5 else 0.18 + 0.24 * (t - 0.5)
    k = 0.4 + 1.2 * t if t <= 0.5 else 1.0 + 0.6 * (t - 0.5)   # 实测尾声的长度系数：0.25 → 0.7，0.5 → 1.0，1 → 1.3
    return {"amount": round(t, 3), "wet_db": round(wet_db, 2), "rt60": round(rt60, 3), "rt_scale": round(k, 4),
            "er_ms": list(ROOM_ER_MS), "width": ROOM_WIDTH, "hp_hz": 180, "lp_hz": 6000}


def room_irs(sr: int, rt60: float, width: float = ROOM_WIDTH, seed: int = 7) -> np.ndarray:
    """2×2 冲激响应 h[from, to, n]：同侧 = 反射 + 尾声，异侧 = 宽度 ×（反射 + 独立尾声）。"""
    rng = np.random.default_rng(seed)
    n = int((0.035 + 1.1 * rt60) * sr)
    t = np.arange(n) / sr
    h = np.zeros((2, 2, n))
    for d, g, c in zip(ROOM_ER_MS, ROOM_ER_GAIN, ROOM_ER_CROSS):
        k = int(round(d / 1000 * sr))
        kx = k + int(round(0.0003 * sr))  # 异侧多一点到达时差
        for i in range(2):
            h[i, i, k] += g
            h[i, 1 - i, kx] += g * c * width
    er_e = float(np.sum(h[0, 0] ** 2))
    env = np.exp(-6.9078 * np.maximum(t - 0.025, 0) / rt60) * np.clip((t - 0.025) / 0.010, 0, 1)
    for i in range(2):
        for j in range(2):
            tail = rng.standard_normal(n) * env
            tail *= np.sqrt(er_e / (np.sum(tail**2) + 1e-20))  # 尾声能量 ≈ 早期反射能量
            h[i, j] += tail * (1.0 if i == j else width)
    return h


_TAILS: dict = {}


def load_room_tail(ir_id: str, sr: int) -> tuple[np.ndarray, float, dict] | None:
    """实测房间尾声 → (tail (2, n)，衰减时间 T（T30，缺了用 T20），说明)。
    文件不存在返回 None（调用方回退成合成房间）；文件在但读不了、有 NaN / 无穷大、说明 .json 坏了 → 报错写明文件，
    不当成「没有文件」（Codex 20261203 F04）。按 (id, 采样率, 文件的修改时间和大小) 缓存：同一个后台里文件被换了会重读。"""
    f = ROOM_IR_DIR / f"{ir_id}.wav"
    js = f.with_suffix(".json")
    st = lambda p: (p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None   # noqa: E731
    key = (str(ir_id), int(sr), str(ROOM_IR_DIR), st(f), st(js))
    if key in _TAILS:
        return _TAILS[key]
    out = None
    if f.is_file():
        try:
            t, s = read(f)
        except Exception as e:
            raise ValueError(f"房间尾声 {f.name} 读不了：{e}") from e
        require_finite(t, f"房间尾声 {f.name} ")
        if s != sr:
            t = resample(t, s, sr)
        try:
            info = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {}
            T = float(info.get("T30_s") or info.get("T20_s") or 0.5)
        except Exception as e:
            raise ValueError(f"房间尾声的说明 {js.name} 读不了：{e}") from e
        if not np.isfinite(T) or T <= 0:
            raise ValueError(f"房间尾声的说明 {js.name} 里的衰减时间不对：{T}")
        tail = np.ascontiguousarray((t if t.shape[1] == 2 else np.repeat(t[:, :1], 2, axis=1)).T)
        out = (tail, T, info)
    _TAILS[key] = out
    return out


def scale_tail(tail: np.ndarray, sr: int, T: float, k: float) -> np.ndarray:
    """按系数 k 缩放尾声的衰减时间（T → k·T），保留实测质感：乘一条指数包络。k = 1 原样返回（逐位相同）。
    k > 1 时包络是增长的：最多 +12 dB，长度不超过原尾声，末尾 30 ms 淡出。"""
    if abs(k - 1.0) < 1e-12:
        return tail
    n = tail.shape[1]
    t = np.arange(n) / sr
    env = np.exp(-6.9078 * t * (1.0 / (k * T) - 1.0 / T))
    if k > 1:
        env = np.minimum(env, 10 ** (12 / 20))
        m = min(n, int(0.030 * sr))
        if m > 1:
            env[n - m:] *= np.linspace(1.0, 0.0, m)
    return tail * env[None, :]


def near_weight(n: int, sr: int, dist: np.ndarray | float | None) -> tuple[np.ndarray | float, dict] | tuple[None, dict]:
    """近距离自动减少房间声的幅度权重：w = (min(d, d0) / d0) ^ p。dist：逐 hop 的距离（数组，已插值到逐样本）或常数；None = 不知道距离。"""
    d0, p = float(ROOM_NEAR_REF), float(ROOM_NEAR_EXP)
    info = {"near_ref": d0, "near_exp": p}
    if dist is None:
        return None, {**info, "w_min": 1.0, "w_max": 1.0}
    if np.isscalar(dist):
        w = (min(float(dist), d0) / d0) ** p
        return float(w), {**info, "w_min": round(w, 4), "w_max": round(w, 4)}
    w = (np.minimum(np.asarray(dist, float), d0) / d0) ** p
    k = max(1, int(ROOM_NEAR_SMOOTH_MS / 1000 * sr))   # 约 20 ms 平滑，避免权重阶跃产生咔嗒声
    if k > 1 and len(w) > k:
        ker = np.ones(k) / k
        w = signal.filtfilt(ker, [1.0], w, padlen=min(len(w) - 1, 3 * k)) if len(w) > 3 * k else w
    w = w[:n] if len(w) >= n else np.concatenate([w, np.full(n - len(w), w[-1] if len(w) else 1.0)])
    return w, {**info, "w_min": round(float(np.min(w)), 4), "w_max": round(float(np.max(w)), 4)}


def room_distance(n: int, sr: int, field=None, path=None, dist_default: float | None = None) -> np.ndarray | float | None:
    """声源距离（逐样本或常数），给近距离权重用。有 HRTF 场：按路径（hop 256 取值再插值），缺的距离用场的参考距离；
    单距离方位库：dist_default（bank_info.json 的 distance_m）；都没有 = None。"""
    if field is None or path is None:
        return dist_default
    lo, hi = (field.dists[0], field.dists[-1]) if field.dists[0] is not None else (None, None)
    clip = (lambda d: float(np.clip(d, lo, hi))) if lo is not None else (lambda d: float(d))
    ref = field.r_ref if field.dists[0] is not None else (field.info.get("distance_m") or dist_default)
    if path.is_static():
        d = path.keys[0]["dist"]
        return clip(d) if d is not None else (float(ref) if ref is not None else None)
    dur = n / sr
    H = 256
    tc = np.arange(int(np.ceil(n / H)) + 1) * H / sr
    P = path.eval(tc, dur)
    if P["dist"] is None:
        return float(ref) if ref is not None else None
    dd = np.where(np.isnan(P["dist"]), ref if ref is not None else np.nan, P["dist"])
    if np.any(np.isnan(dd)):
        return None
    if lo is not None:
        dd = np.clip(dd, lo, hi)
    return np.interp(np.arange(n) / sr, tc, dd)


def add_room(y: np.ndarray, sr: int, amount: float, feed: np.ndarray | None = None, seed: int = 7, *,
             mono: np.ndarray | None = None, ir_id: str = ROOM_IR_DEFAULT, w=None) -> tuple[np.ndarray, dict | None]:
    """y：双耳干声（n, 2）。返回加了湿声、并在末尾留出尾声长度的信号。
    feed：校准用的参考（默认 = y）。距离可调时传"去掉距离衰减"的版本：房间声电平不随声源远近变化，
    直达声变小时直混比自然下降——这是距离感最重要的线索之一。
    ir_id：实测房间尾声的 id（默认 air_office）；"synth" = 合成小房间。实测房间：湿声 = 单声道 mono（送进 HRTF 之前的信号）
    分别卷积左右两条尾声（尾声里没有直达声），高通 80 Hz；合成房间：feed 过 2×2 小房间，高通 180 Hz、低通 6 kHz。
    w：近距离权重（常数或逐样本，见 near_weight），只作用在送进房间的信号上。校准系数先用不加权的输入按整段 RMS 算，
    再乘到加权的结果上（先加权再校准会把距离减量抵消掉）。"""
    prm = room_params(amount)
    if prm is None:
        return y, None
    prm = dict(prm)
    warn = None
    tl = None
    if ir_id != "synth":
        tl = load_room_tail(ir_id, sr)
        if tl is None:
            warn = f"缺房间尾声 data/room_ir/{ir_id}.wav，改用合成房间"
    if tl is None:   # 合成房间（原逻辑）
        h = room_irs(sr, prm["rt60"], seed=seed)
        pad = h.shape[2]
        yd = np.vstack([y, np.zeros((pad, 2))])
        fd = yd if feed is None else np.vstack([feed, np.zeros((pad, 2))])
        sos = np.vstack([peq.biquad("highpass", prm["hp_hz"], 0, 0.71, sr), peq.biquad("lowpass", prm["lp_hz"], 0, 0.71, sr)])

        def wet_of(src):
            out = np.zeros_like(yd)
            for i in range(2):
                for j in range(2):
                    out[:, j] += signal.fftconvolve(src[:, i], h[i, j])[: len(yd)]
            return signal.sosfilt(sos, out, axis=0)
        wet = wet_of(fd)
        c = np.sqrt(np.mean(fd**2)) * 10 ** (prm["wet_db"] / 20) / (np.sqrt(np.mean(wet**2)) + 1e-20)   # 整段校准一次，不逐帧自动增益
        if w is not None:
            wv = w if np.isscalar(w) else np.concatenate([w, np.full(len(fd) - len(w), w[-1])])[: len(fd), None]
            wet = wet_of(fd * wv)
        wet *= c
        prm.update({"ir": "synth"})
    else:
        tail, T, info = tl
        k = prm["rt_scale"]
        tk = scale_tail(tail, sr, T, k)
        pad = tk.shape[1]
        yd = np.vstack([y, np.zeros((pad, 2))])
        fd = yd if feed is None else np.vstack([feed, np.zeros((pad, 2))])
        m = np.asarray(mono if mono is not None else fd[: len(y)].mean(axis=1), np.float64)
        m = m[: len(y)] if len(m) >= len(y) else np.concatenate([m, np.zeros(len(y) - len(m))])
        hp = peq.biquad("highpass", 80, 0, 0.71, sr)[None, :]

        def wet_of(src):
            out = np.zeros_like(yd)
            for c in range(2):
                v = signal.fftconvolve(src, tk[c])
                nn = min(len(v), len(yd))
                out[:nn, c] = v[:nn]
            return signal.sosfilt(hp, out, axis=0)
        wet = wet_of(m)
        c = np.sqrt(np.mean(fd**2)) * 10 ** (prm["wet_db"] / 20) / (np.sqrt(np.mean(wet**2)) + 1e-20)
        if w is not None:
            wv = w if np.isscalar(w) else (np.asarray(w)[: len(m)] if len(w) >= len(m) else np.concatenate([w, np.full(len(m) - len(w), w[-1])]))
            wet = wet_of(m * wv)
        wet *= c
        prm.update({"ir": ir_id, "rt_scale": k, "T": round(T, 3), "hp_hz": 80, "lp_hz": None})
        prm.pop("er_ms", None)
        prm.pop("width", None)
    if warn:
        prm["warning"] = warn
        prm["missing"] = [f"data/room_ir/{ir_id}.wav"]
    return yd + wet, prm


# --------------------------------------------------------------------------- #
# 命令
# --------------------------------------------------------------------------- #
def load_ir(p: str) -> tuple[np.ndarray, int]:
    ir, sr = read(Path(p))
    require_finite(ir, f"IR {Path(p).name} ")
    if ir.shape[1] != 2:
        raise SystemExit("IR 必须是双声道（左耳, 右耳）")
    return ir.T, sr  # (2, taps)


def _onset(h: np.ndarray) -> int:
    pk = np.max(np.abs(h))
    return int(np.argmax(np.abs(h) > 0.2 * pk)) if pk > 0 else 0


def interp_bank(bank: str, az: float) -> tuple[np.ndarray, int, str]:
    """IR 库：目录下 az_<角度>.wav（角度 -180..180，负 = 左，如 az_-90.wav、az_+45.wav、az_0.wav；±180 视为同一点）。
    正好是实测方位时原样使用；介于两个实测方位之间时，每耳按主峰对齐混合波形形状，电平在 dB 域插值，到达时间线性插值。"""
    import re

    items = []
    for f in Path(bank).glob("az_*.wav"):
        m = re.match(r"az_([+-]?\d+(?:\.\d+)?)$", f.stem)
        if m:
            items.append((float(m.group(1)), f))
    if not items:
        raise SystemExit(f"{bank} 里没有 az_<角度>.wav")
    have = {a for a, _ in items}
    if 180.0 in have and -180.0 not in have:  # 方位是环形的：+180 同时当作 -180
        items.append((-180.0, dict(items)[180.0]))
    elif -180.0 in have and 180.0 not in have:
        items.append((180.0, dict(items)[-180.0]))
    items.sort()
    angs = [x[0] for x in items]
    if az <= angs[0] or az >= angs[-1] or len(items) == 1:
        f = min(items, key=lambda x: abs(x[0] - az))[1]
        ir, sr = load_ir(str(f))
        return ir, sr, f.name
    for ang, f in items:  # 正好是实测方位：原样使用
        if abs(ang - az) < 1e-6:
            ir, sr = load_ir(str(f))
            return ir, sr, f.name
    k = int(np.searchsorted(angs, az))
    (a0, f0), (a1, f1) = items[k - 1], items[k]
    w = (az - a0) / (a1 - a0)
    i0, sr = load_ir(str(f0))
    i1, _ = load_ir(str(f1))
    L = max(i0.shape[1], i1.shape[1])
    out = np.zeros((2, L))
    for c in range(2):
        h0 = np.r_[i0[c], np.zeros(L - i0.shape[1])]
        h1 = np.r_[i1[c], np.zeros(L - i1.shape[1])]
        # 按主峰对齐后混合波形形状（保留插件自身的相位与细节），
        # 电平在 dB 域插值（耳间级差平滑过渡），到达时间线性插值
        p0, p1 = int(np.argmax(np.abs(h0))), int(np.argmax(np.abs(h1)))
        n0, n1 = np.linalg.norm(h0) + 1e-12, np.linalg.norm(h1) + 1e-12
        shape = (1 - w) * np.roll(h0, -p0) / n0 + w * np.roll(h1, -p1) / n1
        shape /= np.linalg.norm(shape) + 1e-12
        lvl = np.exp((1 - w) * np.log(n0) + w * np.log(n1))
        out[c] = np.roll(shape * lvl, int(round((1 - w) * p0 + w * p1)))
    fade = min(256, L // 4)
    out[:, -fade:] *= np.hanning(2 * fade)[fade:]
    return out, sr, f"{f0.name}×{1 - w:.2f} + {f1.name}×{w:.2f}"


def _load_path(spec: str | dict | None) -> sp.Path3 | None:
    if not spec:
        return None
    if isinstance(spec, dict):
        return sp.Path3(spec)
    t = spec.strip()
    return sp.Path3(json.loads(t if t.startswith("{") else Path(t).read_text(encoding="utf-8")))


def setup(a) -> dict:
    """设置 → 这次用哪个 HRTF 场 / 方位库 / 单个 IR、什么路径、哪一耳是近耳、实录底噪。
    命令行（cmd_apply）和界面后台（script_service.render_a）共用这一段，保证同一套设置选到同一个库。
    返回 {field, path, ir, sr_ir, near, tone, desc}。找不到库或 IR 时抛 ValueError。"""
    field = path = None
    if getattr(a, "field", None) or getattr(a, "path", None):  # HRTF 场：可调距离 / 仰角 / 动态路径
        if getattr(a, "field", None):
            field = getattr(a, "field_obj", None) or sp.Field.load(a.field)  # 界面后台可传入已载入的场（省去每次读盘，且保留查询缓存）
        elif getattr(a, "irbank", None):
            field = sp.Field.from_bank(a.irbank)
        else:
            raise ValueError("--path 需要配合 --field 或 --irbank")
        path = _load_path(getattr(a, "path", None)) or sp.static_path(a.az, getattr(a, "el", 0.0) or 0.0, getattr(a, "dist", None))
        sr_ir = field.sr
        ir = field.query(90.0, 0.0, field.r_ref)[0]  # 补偿 EQ 的参考：右耳侧、最近距离
        k0 = path.keys[0]
        desc = (f"{field.name}：路径 {len(path.keys)} 个关键帧" if not path.is_static()
                else f"{field.name}：方位 {k0['az']:g}°" + (f"、仰角 {k0['el']:g}°" if field.has_el else "")
                + (f"、距离 {k0['dist']:g} m" if k0["dist"] is not None and field.describe()["dist_adjustable"] else ""))
    elif getattr(a, "irbank", None):
        ir, sr_ir, desc = interp_bank(a.irbank, a.az)
        if getattr(a, "room_dist", None) is None:   # 单距离方位库：近距离权重用库的测量距离
            try:
                a.room_dist = json.loads((Path(a.irbank) / "bank_info.json").read_text(encoding="utf-8")).get("distance_m")
            except Exception:
                a.room_dist = None
    else:
        if not Path(a.ir).is_file():
            raise ValueError(f"没有 {a.ir}（这个文件不随公开版提供）。请改用开源 HRTF 库，例如："
                             f"--field data\\hrir\\field_ku100_nf_3d --az 90 --dist 0.25")
        ir, sr_ir = load_ir(a.ir)
        desc = a.ir
    if getattr(a, "side", "R") == "L" and field is None:  # 镜像：左右耳交换
        ir = ir[::-1].copy()
    near = int(np.argmax(np.sum(ir**2, axis=1)))  # 能量大的一耳为近耳
    tone = None
    if getattr(a, "room_tone", None):
        t, srt = read(Path(a.room_tone))
        require_finite(t, f"实录底噪 {Path(a.room_tone).name} ")
        tone = resample(t, srt, sr_ir)
    return {"field": field, "path": path, "ir": ir, "sr_ir": sr_ir, "near": near, "tone": tone, "desc": desc}


def cmd_apply(a) -> int:
    try:
        st = setup(a)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    field, path, ir, sr_ir, near, tone, ir_desc = (st[k] for k in ("field", "path", "ir", "sr_ir", "near", "tone", "desc"))
    out_dir = Path(a.out)
    files = collect(a.inputs)
    aux = [Path(x) for x in (getattr(a, "room_tone", None), a.ir if not (a.field or a.irbank) else None,
                             a.path if a.path and Path(a.path).suffix.lower() == ".json" else None) if x]
    if a.irbank:
        aux += sorted(Path(a.irbank).glob("az_*.wav"))
    if a.room and a.room_ir and a.room_ir != "synth":
        aux.append(ROOM_IR_DIR / f"{a.room_ir}.wav")
    outs = [out_dir / f"{f.stem}{a.suffix}.wav" for f in files]

    def ours(o: Path, i: int) -> bool:   # 旁边的 .json 记着同一个输入：是上次的结果
        try:
            j = json.loads(o.with_suffix(".json").read_text(encoding="utf-8"))
            return os.path.normcase(str(Path(j.get("input", "")).resolve())) == os.path.normcase(str(files[i].resolve()))
        except Exception:   # noqa: BLE001
            return False
    check_outputs(files + aux, outs, files, ours, getattr(a, "overwrite", False))   # 先核对整批要写的路径（核查 B02）
    for f in files:
        x, sr = read(f)
        x = x.mean(axis=1) if a.channel == "mix" else x[:, 0 if a.channel == "L" else 1] if x.shape[1] > 1 else x[:, 0]
        ya, sr, meta = chain(x, sr, a, field=field, path=path, ir=ir, sr_ir=sr_ir, near=near, tone=tone,
                             bed_seed=zlib.crc32(f.stem.encode("utf-8")), room_seed=ROOM_SEED)  # 稳定种子：同一文件每次结果相同
        y, pk_db = finish(ya, sr, getattr(a, "vol", None))
        o = out_dir / f"{f.stem}{a.suffix}.wav"
        write(o, y, sr)
        o.with_suffix(".json").write_text(json.dumps({
            "input": str(f), "ir": ir_desc, "side": a.side, "az": a.az if a.irbank else None, "attack_ms": a.attack_ms, "release_ms": a.release_ms, "onsets": meta["onsets"],
            "field": field.name if field is not None else None,
            "path": path.to_json() if path is not None else None,
            "duration": meta["duration"],
            "render": meta["render"],
            "eq": meta["eq"], "room": meta["room"], "comp": a.comp, "comp_max_db": a.comp_max_db, "df_eq": meta["df_eq"], "room_ir": getattr(a, "room_ir", ROOM_IR_DEFAULT), "bed_db": a.bed_db, "room_tone": a.room_tone, "level_db": a.level_db, "level_by": getattr(a, "level_by", "near") if field is not None else None, "dist_atten": getattr(a, "dist_atten", 1.0) if field is not None else None,
            "renderer": RENDERER_VERSION, "seeds": {"bed": meta["bed_seed"], "room": ROOM_SEED}, "input_sha": _sha(f),
            **({"options": a.options} if getattr(a, "options", None) is not None else {}),
            "peak_scaled": pk_db > 0, "peak_scaled_db": pk_db}, ensure_ascii=False, indent=2), encoding="utf-8")
        room = meta["room"]
        room_txt = (f"  空间量 {room['amount']:g}（{room.get('ir')}，湿 {room['wet_db']:g} dB"
                    + (f"，尾声 ×{room['rt_scale']:g}" if room.get("ir") != "synth" else f"，RT60 {room['rt60']:g} s")
                    + (f"，近距离 ×{room['w_min']:g}–{room['w_max']:g}" if room.get("w_min") is not None else "") + "）"
                    + (f"  ⚠ {room['warning']}" if room.get("warning") else "")) if room else ""
        log(f"{f.name} → {o.name}  IR {ir_desc}{' 镜像到左' if a.side == 'L' else ''}{'  EQ ' + peq.label(meta['eq']) if meta['eq'] else ''}{room_txt}  起音 {meta['onsets']} 处  补偿 {a.comp}  底噪 {'关' if a.bed_db is None else f'-{a.bed_db} dB'}")
    return 0


def _sha(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


QUIET_DB = -70.0   # 语音电平低于这个就不做统一响度（核查 R6）
MAX_BOOST_DB = 30.0   # 统一响度最多往上补这么多（12-03 用户定，参考 Pro-Q 等增益的上限）；往下调不限
BOOST_RAMP_DB = 10.0  # 从 QUIET_DB 往上这 10 dB 里，允许补的量从 0 连续升到 MAX_BOOST_DB，门限两边不会断崖（音频核查 P1-5）


def max_boost_db(lv: float) -> float:
    """语音电平为 lv 时统一响度最多补多少 dB。"""
    return float(min(MAX_BOOST_DB, max(0.0, (lv - QUIET_DB) * MAX_BOOST_DB / BOOST_RAMP_DB)))


def chain(x: np.ndarray, sr: int, a, *, field=None, path=None, ir=None, sr_ir: int = 48000, near: int = 1,
          tone: np.ndarray | None = None, bed_seed: int = 0, room_seed: int = ROOM_SEED) -> tuple[np.ndarray, int, dict]:
    """单声道干声 → 统一响度之后、音量轨道和削波保护之前的双耳信号（A 级）。
    同样的输入、参数和种子，每次结果逐位相同；音量轨道和削波保护由 finish() 完成，改音量不必重跑这里。"""
    if not np.all(np.isfinite(x)):   # 核查 R6：一个 NaN 会让整句都是 NaN，还会写进缓存
        raise ValueError("这条音频里有无效的采样值（NaN 或无穷大），文件可能坏了")
    if len(x) == 0:
        raise ValueError("这条音频是空的（0 个采样）")
    x = resample(x, sr, sr_ir)
    sr = sr_ir
    eq_bands = peq.clean(getattr(a, "eq", None))
    if eq_bands:  # 音色 EQ：在空间化之前（相当于 DAW 里音轨的第一个插件）
        x = peq.apply(x, sr, eq_bands)
    n_on = 0
    if a.attack_ms > 0:
        x, n_on = soften(x, sr, a.attack_ms, a.release_ms)
    if a.comp > 0:
        x = signal.fftconvolve(x, comp_fir(ir[near], sr, a.comp, a.comp_max_db), mode="same")
    df_used = None
    if field is not None and getattr(a, "df_eq", 0) > 0:
        dk = [k["dist"] for k in path.keys if k.get("dist") is not None]
        d_df = float(np.median(dk)) if dk else None  # 扩散场曲线随距离变化很小（1–2 dB），按路径距离的中位数取一条
        cur = field.df_curve(d_df)
        if cur is not None:
            x = signal.fftconvolve(x, df_fir(cur[0], cur[1], sr, a.df_eq, a.df_max_db), mode="same")
            df_used = {"strength": a.df_eq, "max_db": a.df_max_db, "dist": d_df if d_df is not None else field.r_ref}
    feed = None
    rinfo = None
    if field is not None:
        y, g, rinfo = sp.render(x, sr, field, path, atten=getattr(a, "dist_atten", 1.0))
        feed = y / np.maximum(g, 1e-6)[:, None]  # 去掉距离衰减 = 声源放在参考距离时的直达声
    else:
        y = np.stack([signal.fftconvolve(x, ir[c])[: len(x) + ir.shape[1]] for c in range(2)], axis=1)
    n0 = len(y)   # 加房间声之前的长度：统一响度和底噪电平只看这一段（尾声补的静音不算进去）
    amount = getattr(a, "room", 0.0) or 0.0
    room_ir = str(getattr(a, "room_ir", None) or ROOM_IR_DEFAULT)
    w = winfo = None
    if room_params(amount) is not None:
        d = room_distance(len(x), sr, field, path, getattr(a, "room_dist", None))
        w, winfo = near_weight(len(y), sr, d)
        if w is not None and not np.isscalar(w) and len(w) < len(y):
            w = np.concatenate([w, np.full(len(y) - len(w), w[-1])])
    y, room = add_room(y, sr, amount, feed, seed=room_seed, mono=x, ir_id=room_ir, w=w)
    if room is not None and winfo:
        room.update(winfo)
    if feed is not None and len(feed) < len(y):
        feed = np.vstack([feed, np.zeros((len(y) - len(feed), 2))])
    # 底噪与统一响度默认按参考距离（场内最近距离）的电平计算：远近带来的响度变化保留下来。
    # --level-by actual：按处理后的实际电平对齐（远处不会变小声，只保留音色和直混比上的距离感）
    ref = (y if (feed is None or getattr(a, "level_by", "near") == "actual") else feed)[:n0]
    if a.bed_db is not None:   # 底噪一律按「比语音低 bed_db」：和语音的比例固定，统一响度不会把它单独抬高
        # （「按文件原电平叠加」12-03 移除：加在统一响度之前会跟着语音的补偿增益一起放大，音频核查 P1-6；以后另行设计）
        bed = loop_bed(tone, len(y), sr) if tone is not None else synth_bed(len(y), sr, seed=bed_seed)
        lvl = 10 ** ((speech_level_db(ref, sr) - a.bed_db) / 20)
        fade = np.ones(len(y))
        k = min(int(0.2 * sr), len(y) // 2)   # 短音频：淡入淡出各不超过一半长度（核查 R1）
        if k > 0:
            fade[:k] = np.linspace(0, 1, k)
            fade[len(y) - k:] = np.linspace(1, 0, k)
        y = y + bed * lvl * fade[:, None]
    lg = None
    quiet = False
    short = None
    if a.level_db is not None:  # 统一响度：近耳语音段（前 5% 帧）对齐到 level_db dBFS，便于拼接不同来源
        lv = speech_level_db(ref, sr)
        if lv < QUIET_DB:   # 几乎没有声音（比如生成失败的空文件）：不放大，免得变成一段正常音量的嘶声（核查 R6）
            quiet = True
        else:
            need = a.level_db - lv
            lg = min(need, max_boost_db(lv))   # 往上补有上限、门限附近连续（音频核查 P1-5）；往下调不限
            if need - lg > 0.05:
                short = round(float(need - lg), 2)   # 还差多少 dB 没补：网页和导出前提示
            y *= 10 ** (lg / 20)
    return y, sr, {"onsets": n_on, "duration": round(len(x) / sr, 3), "render": rinfo, "eq": eq_bands, "room": room,
                   "df_eq": df_used, "bed_seed": int(bed_seed), "room_seed": int(room_seed),
                   "level_gain_db": None if lg is None else round(float(lg), 6), "too_quiet": quiet, "level_short_db": short}


# --------------------------------------------------------------------------- #
# 音量轨道与削波保护（统一响度之后）。浏览器里画曲线用的是同一个公式（index.html 的 volGainAt）。
# --------------------------------------------------------------------------- #
CLIP_DB = -1.0


def vol_shape(u: np.ndarray, c: float) -> np.ndarray:
    """线段弯曲：c ∈ [−1, 1]，0 = 直线；c > 0 前快后慢（上凸），c < 0 前慢后快。"""
    c = float(np.clip(c or 0.0, -1.0, 1.0))
    return u if abs(c) < 1e-9 else u ** (4.0 ** (-c))


def vol_db(points: list | None, t: np.ndarray) -> np.ndarray:
    """音量轨道在时刻 t（秒）的 dB。点按 t 排序；两点之间按 dB 走（可弯曲）；第一个点之前、最后一个点之后保持；没有点 = 0 dB。"""
    pts = sorted(({"t": float(p["t"]), "db": float(p["db"]), "c": float(p.get("c") or 0.0)} for p in (points or [])), key=lambda p: p["t"])
    out = np.zeros(len(t))
    if not pts:
        return out
    out[:] = pts[0]["db"]
    for p0, p1 in zip(pts, pts[1:]):
        sel = (t >= p0["t"]) & (t < p1["t"])
        if p1["t"] > p0["t"] and np.any(sel):
            u = (t[sel] - p0["t"]) / (p1["t"] - p0["t"])
            out[sel] = p0["db"] + (p1["db"] - p0["db"]) * vol_shape(u, p0["c"])
    out[t >= pts[-1]["t"]] = pts[-1]["db"]
    return out


def finish(ya: np.ndarray, sr: int, vol: list | None) -> tuple[np.ndarray, float]:
    """A 级 → 成品：乘音量轨道，峰值超过 −1 dBFS 时整句等比压下（单句的削波保护）。
    返回 (成品, 整句压低了多少 dB)；没压 = 0.0（> 0 就是动过声音，要让用户看得到）。"""
    y = ya
    if vol:
        y = ya * (10 ** (vol_db(vol, np.arange(len(ya)) / sr) / 20))[:, None]
    pk = float(np.max(np.abs(y))) if len(y) else 0.0
    lim = 10 ** (CLIP_DB / 20)
    if pk > lim:
        return y * (lim / pk), round(float(20 * np.log10(pk / lim)), 2)
    return (y.copy() if y is ya else y), 0.0


def bus_limit(y: np.ndarray, sr: int, ceiling_db: float = CLIP_DB, look_ms: float = 5.0, smooth_ms: float = 10.0) -> tuple[np.ndarray, list]:
    """整段总线的削波保护：只在峰值超过 ceiling 的地方压，其他地方增益 = 1。
    增益 = 「前后 look+smooth 内所需增益的最小值」再做 ±smooth 的滑动平均：平均窗口里每一点都不大于该处所需，
    所以结果处处不超过上限，且升降各约 2×smooth_ms 平滑过渡。全程向量化、确定性。
    返回 (信号, 动作过的时间段 [[起, 止] 秒])。"""
    from scipy.ndimage import minimum_filter1d

    lim = 10 ** (ceiling_db / 20)
    pk = np.max(np.abs(y), axis=1) if y.ndim == 2 else np.abs(y)
    need = np.minimum(1.0, lim / np.maximum(pk, 1e-12))
    if np.all(need >= 1.0):
        return y, []
    la, L = max(1, int(look_ms * sr / 1000)), max(1, int(smooth_ms * sr / 1000))
    g1 = minimum_filter1d(need, size=2 * (la + L) + 1, mode="nearest")
    cs = np.cumsum(np.r_[0.0, np.pad(g1, (L, L), mode="edge")])
    out = (cs[2 * L + 1:] - cs[: -2 * L - 1]) / (2 * L + 1)
    out = np.minimum(out, need)  # 保证不超过上限
    act = out < 0.999
    spans = []
    if np.any(act):
        d = np.diff(np.r_[0, act.astype(np.int8), 0])
        for s0, s1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            spans.append([round(float(s0) / sr, 3), round(float(s1) / sr, 3)])
    return (y * out[:, None] if y.ndim == 2 else y * out), spans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="空间化后处理链")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("apply")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--out", default="out/space")
    p.add_argument("--ir", default="data/hrir/hrir_sim_ir.wav")
    p.add_argument("--side", choices=["L", "R"], default="R", help="L = 把 IR 左右镜像（声源移到左耳侧）")
    p.add_argument("--irbank", default=None, help="多方位 IR 库目录（az_<角度>.wav）；给了就按 --az 插值，忽略 --ir")
    p.add_argument("--az", type=float, default=90.0, help="方位角（度），负 = 左，0 = 正前，±90 = 正侧")
    p.add_argument("--field", default=None, help="HRTF 场目录（field.npz）；可调距离、仰角，支持 --path")
    p.add_argument("--dist", type=float, default=None, help="距离（m），HRTF 场支持时有效，如 0.25–1.5")
    p.add_argument("--el", type=float, default=0.0, help="仰角（度），正 = 上；HRTF 场有全球面数据时有效")
    p.add_argument("--path", default=None, help="运动路径：JSON 文件，或直接写 JSON 字符串（关键帧 t/az/el/dist/ease）")
    p.add_argument("--channel", choices=["mix", "L", "R"], default="mix", help="输入为立体声时的取法")
    p.add_argument("--attack-ms", type=float, default=10.0, help="短句起音淡入；0 = 不柔化")
    p.add_argument("--release-ms", type=float, default=40.0)
    p.add_argument("--comp", type=float, default=0.0, help="补偿 EQ 强度 0–1")
    p.add_argument("--comp-max-db", type=float, default=4.0)
    p.add_argument("--df-eq", type=float, default=0.0, help="库均衡强度 0–1（HRTF 场：按库的扩散场曲线去掉人头模型自身的染色）")
    p.add_argument("--df-max-db", type=float, default=12.0, help="库均衡单个频率最多改多少 dB")
    p.add_argument("--bed-db", type=float, default=55.0, help="底噪比语音段低多少 dB；给负数以外的值；--no-bed 关闭")
    p.add_argument("--no-bed", dest="bed_db", action="store_const", const=None)
    p.add_argument("--room-tone", default=None, help="实录房间底噪 wav（推荐）；不给则合成")
    p.add_argument("--level-db", type=float, default=None, help="把近耳语音电平统一到该 dBFS（如 -20）；不给则保持原电平")
    p.add_argument("--dist-atten", type=float, default=1.0,
                   help="HRTF 场：远近音量差的强度 0–1（1 = 物理值；0.5 = 一半的 dB；0 = 不随距离变小声）")
    p.add_argument("--level-by", choices=["near", "actual"], default="near",
                   help="HRTF 场：near = 按声源在最近距离时的电平对齐（保留远近响度差，默认）；actual = 按实际电平对齐")
    p.add_argument("--eq", type=peq.parse, default=None,
                   help="空间化之前的参数 EQ，如 bell:325.6:2.37:1.66,highshelf:4100:3.2:0.71（类型 bell/lowshelf/highshelf/highpass/lowpass）")
    p.add_argument("--room", type=float, default=0.0,
                   help="房间混响的空间量 0–1：0 关，0.5 默认（湿 -24 dB、实测尾声 ×1.0），1 高档（-18 dB、×1.3）；"
                        "声源越近房间声越少（ROOM_NEAR_REF / ROOM_NEAR_EXP）")
    p.add_argument("--room-ir", default=ROOM_IR_DEFAULT,
                   help=f"空间量用的房间：实测尾声 id（data/room_ir/<id>.wav，默认 {ROOM_IR_DEFAULT}）或 synth（合成小房间）")
    p.add_argument("--suffix", default="_sp")
    p.add_argument("--overwrite", action="store_true", help="输出位置已有不是本工具生成的同名文件时也覆盖（输入文件仍然不会被覆盖）")
    a = ap.parse_args(argv)
    return cmd_apply(a)


if __name__ == "__main__":
    raise SystemExit(main())
