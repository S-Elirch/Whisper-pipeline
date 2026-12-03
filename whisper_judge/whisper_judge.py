#!/usr/bin/env python3
r"""
whisper_judge.py — 耳语判别与比较工具（独立，只依赖 numpy / scipy / soundfile）

对一批音频计算"是不是耳语、像不像目标声音、语调保留多少"的客观指标，输出 CSV 与分组摘要。
F0 用内置的自相关估计（纯 numpy），不依赖 WORLD/Irodori，结果可复现。

  uv run python whisper_judge.py out\probe_ct -o judge_ct.csv ^
      --whisper-ref data\ref\my_whisper --normal-ref data\ref\my_normal ^
      --style-ref data\ref\style --pair-dir data\gen

参数:
  inputs           要判别的 wav/flac 文件或目录（递归）
  --whisper-ref    目标声音的真实耳语录音。用于校准耳语判定与计算音色距离
  --normal-ref     目标声音的正常语音。用于校准判定（"正常"一端）与音色距离
  --style-ref      风格参照（任意想靠近的耳语录音），只用于报告距离
  --pair-dir       原始（正常）音频所在目录：按文件名前缀配对，计算语调保留（F0 相关）
  --channel        立体声取法 mix / L / R（双耳录音请选近耳声道）

主要指标（详见 README）:
  per_*            频带周期性：浊音帧上、基音周期处的归一化自相关中位数。1 = 纯谐波，0 = 纯噪声
  voiced_ratio     有声段中被判为浊音的帧比例
  f0_median        浊音帧 F0 中位数（Hz）
  vw_*             强元音（最响 12 个 150 ms 切片）各频带相对低频谐波峰（80–800 Hz 最高点）的 dB
  share_*          各频带能量占 80 Hz–16 kHz 的比例（dB，有声段）
  dist_*           到参考的谱形距离：频段占比差的 RMS（dB），越小越像
  whisper_score    （有两种参考时）0 = 像正常语音，1 = 像参考耳语，>1 比参考更"耳语"
  verdict          无声耳语（声带不振动）/ 气声（低频仍有浊音）/ 偏气声 / 有声
  f0_corr_pair     与配对原始音频的 log-F0 相关（语调保留，仅时间对齐时有意义）
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import signal

AUDIO_EXTS = (".wav", ".flac")
PER_BANDS = [(80, 600), (600, 1200), (1200, 2500), (2500, 5000), (5000, 10000)]
SHARE_BANDS = [(80, 200), (200, 630), (630, 1250), (1250, 2500), (2500, 5000), (5000, 10000), (10000, 16000)]
VOWEL_BANDS = [(600, 1000), (1000, 2500), (3000, 5000), (6000, 12000)]
# 无参考时的固定阈值（按若干「可接受的耳语」样本定的经验值）
ABS_WHISPER = {"per_1200_2500": 0.70, "per_2500_5000": 0.40}
ABS_BREATHY = {"per_2500_5000": 0.55}
# 无声耳语阈值：无声耳语的有声帧比例和低频周期性都很低，气声耳语两者仍然较高（经验值）
FULL_VR = 0.2
FULL_PER_LOW = 0.5
VERDICTS = ("无声耳语", "气声", "偏气声", "有声")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def read_audio(path: Path, channel: str = "mix") -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    except ImportError:
        from scipy.io import wavfile

        sr, x = wavfile.read(str(path))
        if x.dtype.kind == "i":
            x = x.astype(np.float64) / float(np.iinfo(x.dtype).max)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
    if x.shape[1] == 1:
        y = x[:, 0]
    elif channel == "L":
        y = x[:, 0]
    elif channel == "R":
        y = x[:, 1]
    else:
        y = x.mean(axis=1)
    return np.ascontiguousarray(y), int(sr)


def collect(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            out += sorted(f for f in pp.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        elif pp.is_file():
            out.append(pp)
        else:
            raise SystemExit(f"找不到: {p}")
    return out


# --------------------------------------------------------------------------- #
# F0：自相关（纯 numpy）
# --------------------------------------------------------------------------- #
def track_f0(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 900.0, hop_ms: float = 5.0, thr: float = 0.5):
    hop = sr * hop_ms / 1000.0
    n = int(len(x) / hop) + 1
    t = np.arange(n) * hop_ms / 1000.0
    win = int(0.04 * sr)
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    f0 = np.zeros(n)
    emax = float(np.max(x * x)) + 1e-20
    nf = 1 << (2 * win - 1).bit_length()
    for i, ti in enumerate(t):
        c = int(ti * sr)
        seg = x[max(0, c - win // 2) : c + win // 2]
        if len(seg) < 2 * lag_max or np.mean(seg * seg) < 1e-6 * emax:
            continue
        seg = seg - seg.mean()
        r = np.fft.irfft(np.abs(np.fft.rfft(seg, nf)) ** 2)[: len(seg)]
        if r[0] <= 0:
            continue
        r = r / r[0]
        k = lag_min + int(np.argmax(r[lag_min:lag_max]))
        if r[k] > thr:
            f0[i] = sr / k
    return f0, t


def active_mask(x: np.ndarray, sr: int, times: np.ndarray, rel_db: float = -35.0) -> np.ndarray:
    half = max(1, int(0.0025 * sr))
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    idx = np.clip(np.round(times * sr).astype(np.int64), 0, len(x))
    lo, hi = np.clip(idx - half, 0, len(x)), np.clip(idx + half, 0, len(x))
    e = 10 * np.log10((c[hi] - c[lo]) / np.maximum(hi - lo, 1) + 1e-20)
    return e > e.max() + rel_db


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def band_periodicity(x, sr, f0, t, step=3) -> list[float]:
    out = []
    w = int(0.04 * sr)
    vidx = np.nonzero(f0 > 0)[0][::step]
    for lo, hi in PER_BANDS:
        if hi >= sr / 2:
            out.append(float("nan"))
            continue
        y = signal.sosfiltfilt(signal.butter(4, [lo, hi], "band", fs=sr, output="sos"), x)
        rs = []
        for i in vidx:
            c = int(t[i] * sr)
            seg = y[max(0, c - w // 2) : c + w // 2]
            lag = int(round(sr / f0[i]))
            if len(seg) < w or lag >= len(seg) // 2:
                continue
            s1, s2 = seg[:-lag], seg[lag:]
            d = math.sqrt(float(np.sum(s1 * s1) * np.sum(s2 * s2)))
            if d > 0:
                rs.append(float(np.sum(s1 * s2)) / d)
        out.append(float(np.median(rs)) if rs else float("nan"))
    return out


def active_concat(x, sr, rel_db=-30.0):
    h = int(0.02 * sr)
    n = len(x) // h
    fr = x[: n * h].reshape(n, h)
    e = 10 * np.log10(np.mean(fr**2, axis=1) + 1e-20)
    return np.concatenate(fr[e > e.max() + rel_db])


def band_shares(x, sr) -> list[float]:
    f, P = signal.welch(active_concat(x, sr), sr, nperseg=4096)
    tot = P[(f >= 80) & (f < min(16000, sr / 2))].sum()
    out = []
    for a, b in SHARE_BANDS:
        if a >= sr / 2:
            out.append(float("nan"))
            continue
        out.append(float(10 * np.log10(P[(f >= a) & (f < b)].sum() / tot + 1e-20)))
    return out


def vowel_balance(x, sr, k=12, dur=0.15) -> list[float]:
    h = int(dur * sr)
    hop = h // 2
    idx = np.arange(0, max(1, len(x) - h), hop)
    en = np.array([np.sum(x[i : i + h] ** 2) for i in idx])
    chosen: list[int] = []
    for o in np.argsort(en)[::-1]:
        if all(abs(idx[o] - c) >= h for c in chosen):
            chosen.append(int(idx[o]))
        if len(chosen) >= k:
            break
    rows = []
    for c in chosen:
        seg = x[c : c + h]
        if len(seg) < 512:
            continue
        f, P = signal.welch(seg, sr, nperseg=min(2048, len(seg)))
        L = 10 * np.log10(P + 1e-20)
        pk = L[(f >= 80) & (f < 800)].max()
        rows.append([float(np.median(L[(f >= a) & (f < b)])) - pk if b < sr / 2 else float("nan") for a, b in VOWEL_BANDS])
    return list(np.nanmedian(np.array(rows), axis=0)) if rows else [float("nan")] * len(VOWEL_BANDS)


def hf_ratios(x, sr) -> tuple[float, float]:
    f, P = signal.welch(x, sr, nperseg=4096)
    a = 10 * np.log10(P[(f >= 2000) & (f < 8000)].sum() / P[(f >= 100) & (f < 1000)].sum())
    top = min(16000, 0.95 * sr / 2)
    b = 10 * np.log10(P[(f >= 8000) & (f < top)].sum() / P[(f >= 500) & (f < 2000)].sum()) if top > 9000 else float("nan")
    return float(a), float(b)


def analyze(path: Path, channel: str) -> dict:
    x, sr = read_audio(path, channel)
    f0, t = track_f0(x, sr)
    act = active_mask(x, sr, t)
    per = band_periodicity(x, sr, f0, t)
    sh = band_shares(x, sr)
    vw = vowel_balance(x, sr)
    hf, air = hf_ratios(x, sr)
    fv = f0[act & (f0 > 0)]
    r = {"file": str(path), "sr": sr, "duration_s": round(len(x) / sr, 2)}
    for (a, b), v in zip(PER_BANDS, per):
        r[f"per_{a}_{b}"] = round(v, 3)
    r["voiced_ratio"] = round(float(np.mean(f0[act] > 0)) if np.any(act) else float("nan"), 3)
    r["f0_median"] = round(float(np.median(fv)) if len(fv) else 0.0, 1)
    for (a, b), v in zip(VOWEL_BANDS, vw):
        r[f"vw_{a}_{b}"] = round(v, 1)
    for (a, b), v in zip(SHARE_BANDS, sh):
        r[f"share_{a}_{b}"] = round(v, 1)
    r["hf_2_8k"] = round(hf, 1)
    r["air_8_16k"] = round(air, 1)
    r["_f0"] = f0
    r["_shares"] = np.array(sh)
    return r


def profile_of(paths: list[Path], channel: str) -> dict:
    """多文件参考：周期性与占比取均值。"""
    rs = [analyze(p, channel) for p in paths]
    keys = [f"per_{a}_{b}" for a, b in PER_BANDS]
    import warnings

    warnings.filterwarnings("ignore", message="Mean of empty slice")  # 纯噪声参考无浊音帧
    return {
        "per": {k: float(np.nanmean([r[k] for r in rs])) for k in keys},
        "shares": np.nanmean(np.vstack([r["_shares"] for r in rs]), axis=0),
        "f0_median": float(np.median([r["f0_median"] for r in rs])),
    }


def share_dist(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if np.any(m) else float("nan")


def whisper_score(r: dict, normal: dict, whisper: dict) -> float:
    vals = []
    for k in ("per_1200_2500", "per_2500_5000"):
        den = normal["per"][k] - whisper["per"][k]
        if abs(den) > 0.03 and np.isfinite(r[k]):
            vals.append((normal["per"][k] - r[k]) / den)
    return float(np.mean(vals)) if vals else float("nan")


def is_full_whisper(r: dict) -> bool:
    """无声耳语：声带基本不振动。检出基音的帧很少，或低频（80–600 Hz）也已是噪声。"""
    vr, p0 = r["voiced_ratio"], r["per_80_600"]
    return (not np.isfinite(r["per_1200_2500"])) or (np.isfinite(vr) and vr < FULL_VR) or (np.isfinite(p0) and p0 < FULL_PER_LOW)


def verdict(r: dict) -> str:
    """无声耳语 / 气声 / 偏气声 / 有声。
    气声 = 高频已是气声、低频仍有浊音（多数「气声耳语」的 TTS 输出属于这一类）。"""
    if is_full_whisper(r):
        return "无声耳语"
    s = r.get("whisper_score")
    if s is not None and isinstance(s, float) and np.isfinite(s):
        return "气声" if s >= 0.8 else ("偏气声" if s >= 0.4 else "有声")
    if r["per_1200_2500"] < ABS_WHISPER["per_1200_2500"] and r["per_2500_5000"] < ABS_WHISPER["per_2500_5000"]:
        return "气声"
    return "偏气声" if r["per_2500_5000"] < ABS_BREATHY["per_2500_5000"] else "有声"


def find_pair(path: Path, pair_dir: Path | None) -> Path | None:
    """按文件名前缀配对：v1_t3_c_t045 → v1_t3（逐段去掉末尾的 _xxx 直到找到）。"""
    if pair_dir is None:
        return None
    parts = path.stem.split("_")
    for n in range(len(parts) - 1, 0, -1):
        for ext in AUDIO_EXTS:
            cand = pair_dir / ("_".join(parts[:n]) + ext)
            if cand.is_file() and cand.resolve() != path.resolve():
                return cand
    return None


def f0_corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    m = (a[:n] > 0) & (b[:n] > 0)
    if m.sum() < 20:
        return float("nan")
    return float(np.corrcoef(np.log(a[:n][m]), np.log(b[:n][m]))[0, 1])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="耳语判别与比较")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--out", default="whisper_judge.csv")
    p.add_argument("--whisper-ref", nargs="*", default=[])
    p.add_argument("--normal-ref", nargs="*", default=[])
    p.add_argument("--style-ref", nargs="*", default=[])
    p.add_argument("--pair-dir", default=None)
    p.add_argument("--channel", choices=["mix", "L", "R"], default="mix")
    args = p.parse_args(argv)

    W = profile_of(collect(args.whisper_ref), args.channel) if args.whisper_ref else None
    N = profile_of(collect(args.normal_ref), args.channel) if args.normal_ref else None
    S = profile_of(collect(args.style_ref), args.channel) if args.style_ref else None
    pair_dir = Path(args.pair_dir) if args.pair_dir else None
    if W and N:
        log("判定：按参考校准（0 = 像正常语音，1 = 像参考耳语）")
    else:
        log("判定：未同时给 --whisper-ref 和 --normal-ref，使用固定阈值（经验值）")

    rows = []
    pair_cache: dict[Path, np.ndarray] = {}
    for f in collect(args.inputs):
        r = analyze(f, args.channel)
        if W and N:
            r["whisper_score"] = round(whisper_score(r, N, W), 2)
        if W:
            r["dist_whisper_ref"] = round(share_dist(r["_shares"], W["shares"]), 2)
            r["f0_ratio_whisper_ref"] = round(r["f0_median"] / W["f0_median"], 2) if W["f0_median"] else ""
        if N:
            r["dist_normal_ref"] = round(share_dist(r["_shares"], N["shares"]), 2)
        if S:
            r["dist_style_ref"] = round(share_dist(r["_shares"], S["shares"]), 2)
        pr = find_pair(f, pair_dir)
        if pr is not None:
            if pr not in pair_cache:
                pair_cache[pr] = track_f0(*read_audio(pr, args.channel))[0]
            r["pair"] = pr.name
            r["f0_corr_pair"] = round(f0_corr(pair_cache[pr], r["_f0"]), 2)
        r["verdict"] = verdict(r)
        rows.append(r)
        log(f"{f.name:40} {r['verdict']:5}  per(1.2–2.5k/2.5–5k)={r['per_1200_2500']:.2f}/{r['per_2500_5000']:.2f}"
            + (f"  score={r['whisper_score']}" if "whisper_score" in r else "")
            + (f"  dist_W={r['dist_whisper_ref']}" if "dist_whisper_ref" in r else "")
            + (f"  f0corr={r['f0_corr_pair']}" if "f0_corr_pair" in r else ""))

    keys: list[str] = []
    for r in rows:
        for k in r:
            if not k.startswith("_") and k not in keys:
                keys.append(k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig：Excel 可直接打开中文
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # 按目录分组摘要
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(Path(r["file"]).parent), []).append(r)
    log("\n== 分组摘要（中位数）")
    for g, rs in groups.items():
        cnt = {v: sum(1 for r in rs if r["verdict"] == v) for v in VERDICTS}
        med = lambda k: float(np.nanmedian([r[k] for r in rs if isinstance(r.get(k), (int, float))])) if any(isinstance(r.get(k), (int, float)) for r in rs) else float("nan")  # noqa: E731
        log(f"{g}: n={len(rs)} " + " / ".join(f"{v} {cnt[v]}" for v in VERDICTS) + " | "
            f"per 1.2–2.5k {med('per_1200_2500'):.2f} 2.5–5k {med('per_2500_5000'):.2f} | F0 {med('f0_median'):.0f} Hz"
            + (f" | dist_W {med('dist_whisper_ref'):.2f}" if W else "")
            + (f" | f0corr {med('f0_corr_pair'):.2f}" if pair_dir else ""))
    log(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
