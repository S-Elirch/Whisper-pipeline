#!/usr/bin/env python3
r"""
sequence.py — 把空间化处理好的若干句拼成一整段（拼接导出 / 依次播放的试听）

  uv run python tools\sequence.py plan  out\space_ui\L1_*.wav out\space_ui\L2_*.wav …          # 看建议的空闲时间
  uv run python tools\sequence.py render out\space_ui\L1_….wav … -o out\sequence\趴桌睡着.wav --gaps 1.2,1.5,0.8 --bed 55

做法
  · 每句只取语音部分：第一个短句开头前 pre 秒 到 最后一个短句结尾后 tail 秒（保留房间余音），两端淡入淡出。
  · 「空闲」= 上一句语音结束 到 下一句语音开始 的时间。句尾余音会和下一句重叠相加，不会被截断。
  · 建议空闲 = 基本停顿 + 声源要移动的距离 ÷ 移动速度，并限制在 [最小, 最大] 之内。
    移动距离按处理时记录的运动路径：上一句语音结束时的位置 → 下一句语音开始时的位置（头部坐标里的直线距离）。
  · 底噪：全场只铺一条（合成或实录），电平 = 各句语音电平的中位数 − bed_db；首尾淡入淡出。
    各句处理时最好关掉底噪，否则会叠加两层（会给出提示）。
  · 每句可以单独加减音量（--gains，−18…+18 dB），在拼接前作用于那一句（包括它的余音）。
  · 只在总输出做一次峰值保护（−1 dBFS），不做响度归一，保留各句之间的远近关系。
  · 旁边写同名 .json：每段在整段里的起点、对应的文件、文件内偏移、运动路径——播放时界面据此切换显示的路径。
依赖：numpy、scipy；engine\ 里的 space_chain.py、motion.py、spatial.py。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

if __package__ in (None, ""):   # 直接运行（python tools\sequence.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import motion as mo  # noqa: E402
from engine import space_chain as sc  # noqa: E402
from engine import spatial as sp  # noqa: E402

GAIN_RANGE = (-18.0, 18.0)
DEFAULTS = {"pre": 0.25, "tail": 1.0, "lead": 0.6, "end": 1.5, "base": 0.8, "speed": 0.5, "gap_min": 0.3, "gap_max": 6.0}


def _meta(wav: Path) -> dict:
    js = wav.with_suffix(".json")
    if js.is_file():
        try:
            return json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _xyz(az: float, el: float, d: float | None) -> np.ndarray:
    d = 1.0 if d is None or (isinstance(d, float) and math.isnan(d)) else float(d)
    a, e = math.radians(az), math.radians(el)
    return d * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def _pos(meta: dict, t: float) -> np.ndarray | None:
    p = meta.get("path")
    if not p or not p.get("keys"):
        if meta.get("field") is None and meta.get("side") in ("L", "R"):  # 旧的方位库输出：固定方位，距离按 1 m
            az = meta.get("az")
            az = float(az) if az is not None else 90.0
            return _xyz(-az if meta["side"] == "L" and az > 0 else az, 0.0, None)
        return None
    P = sp.Path3(p)
    dur = float(meta.get("duration") or t or 1.0)
    v = P.eval(np.array([t]), dur)
    d = None if v["dist"] is None else float(v["dist"][0])
    return _xyz(float(v["az"][0]), float(v["el"][0]), d)


def clip_info(path: str | Path) -> dict:
    """语音起止、时长、处理时的设置（路径、底噪）。"""
    p = Path(path)
    x, sr = sc.read(p)
    ph = mo.phrases(x, sr)
    meta = _meta(p)
    a, b = (ph[0][0], ph[-1][1]) if ph else (0.0, len(x) / sr)
    lvl = sc.speech_level_db(x, sr)
    return {"file": str(p), "name": p.name, "sr": sr, "duration": round(len(x) / sr, 3), "speech": [a, b],
            "phrases": ph, "level_db": round(lvl, 2), "path": meta.get("path"), "path_duration": meta.get("duration"),
            "input": meta.get("input"), "bed_db": meta.get("bed_db"), "field": meta.get("field"),
            "pos_start": None if _pos(meta, a) is None else [round(float(v), 3) for v in _pos(meta, a)],
            "pos_end": None if _pos(meta, b) is None else [round(float(v), 3) for v in _pos(meta, b)]}


def plan(paths: list[str], opt: dict | None = None) -> dict:
    o = {**DEFAULTS, **(opt or {})}
    items = [clip_info(p) for p in paths]
    gaps = []
    for i in range(len(items) - 1):
        e, s = items[i]["pos_end"], items[i + 1]["pos_start"]
        move = float(np.linalg.norm(np.array(e) - np.array(s))) if e is not None and s is not None else None
        sug = o["base"] + (move or 0.0) / max(0.05, float(o["speed"]))
        gaps.append({"after": items[i]["name"], "before": items[i + 1]["name"], "move_m": None if move is None else round(move, 2),
                     "suggested": round(min(max(sug, o["gap_min"]), o["gap_max"]), 2), "raw": round(sug, 2)})
    warn = []
    beds = [it["name"] for it in items if it.get("bed_db") is not None]
    if beds:
        warn.append(f"这些文件处理时开着底噪：{'、'.join(beds)}。拼接时若再铺一条会叠加，建议处理时关掉底噪，或这里不加底噪。")
    fields = {it["field"] for it in items if it.get("field")}
    if len(fields) > 1:
        warn.append(f"这些句子用了不同的 HRTF 库（{'、'.join(sorted(fields))}），听起来像换了一个人头")
    srs = {it["sr"] for it in items}
    if len(srs) > 1:
        warn.append(f"采样率不一致：{sorted(srs)}，会统一重采样到 {max(srs)} Hz")
    return {"items": items, "gaps": gaps, "options": o, "warnings": warn}


def render(paths: list[str], gaps: list[float] | None, out: str | Path, opt: dict | None = None,
           bed_db: float | None = None, room_tone: str | None = None, label: str = "", gains: list[float] | None = None) -> dict:
    o = {**DEFAULTS, **(opt or {})}
    def ours(o: Path, i: int) -> bool:   # 旁边的 .json 是这个工具写的拼接记录：是上次的结果
        try:
            return json.loads(o.with_suffix(".json").read_text(encoding="utf-8")).get("kind") == "sequence"
        except Exception:   # noqa: BLE001
            return False
    try:   # 输出不能是任何输入（句子音频、底噪；核查 B02、20261202e）；已有的同名文件认不出时停下
        sc.check_outputs([Path(p) for p in paths] + ([Path(room_tone)] if room_tone else []), [Path(out)], None, ours,
                         bool((opt or {}).get("overwrite")))
    except SystemExit as e:
        raise ValueError(str(e)) from None
    pl = plan(paths, o)
    items = pl["items"]
    if not items:
        raise ValueError("没有要拼接的文件")
    n_gap = len(items) - 1
    if gaps is None:
        gaps = [g["suggested"] for g in pl["gaps"]]
    if len(gaps) != n_gap:
        raise ValueError(f"空闲时间应有 {n_gap} 个，收到 {len(gaps)} 个")
    gaps = [min(max(float(g), o["gap_min"]), o["gap_max"]) for g in gaps]
    if gains is None:
        gains = [0.0] * len(items)
    if len(gains) != len(items):
        raise ValueError(f"音量增益应有 {len(items)} 个，收到 {len(gains)} 个")
    gains = [min(max(float(g), GAIN_RANGE[0]), GAIN_RANGE[1]) for g in gains]  # 每句单独的音量增益（dB）
    sr = max(it["sr"] for it in items)
    pieces, segs = [], []
    t_speech = o["lead"]  # 第一句语音开始的位置
    for i, it in enumerate(items):
        x, s = sc.read(Path(it["file"]))
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        x = sc.resample(x[:, :2], s, sr)
        a, b = it["speech"]
        c0 = max(0.0, a - o["pre"])
        c1 = min(len(x) / sr, b + o["tail"])
        seg = x[int(c0 * sr) : int(c1 * sr)] * 10 ** (gains[i] / 20)
        fi, fo = min(len(seg) // 4, int(0.02 * sr)), min(len(seg) // 3, int(0.25 * sr))  # 起点 20 ms、余音尾 250 ms 淡出
        if fi > 0:
            seg[:fi] *= np.linspace(0, 1, fi)[:, None]
        if fo > 0:
            seg[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 2
        start = t_speech - (a - c0)
        pieces.append((int(round(start * sr)), seg))
        segs.append({"index": i + 1, "file": it["file"], "name": it["name"], "input": it.get("input"),
                     "start": round(start, 3), "offset": round(c0, 3), "length": round(len(seg) / sr, 3),
                     "speech_start": round(t_speech, 3), "speech_end": round(t_speech + (b - a), 3),
                     "gap_after": None if i == n_gap else gaps[i], "gain_db": gains[i],
                     "path": it.get("path"), "path_duration": it.get("path_duration") or it["duration"]})
        if i < n_gap:
            t_speech = t_speech + (b - a) + gaps[i]
    total = max(p0 + len(sg) for p0, sg in pieces) + int(o["end"] * sr)
    y = np.zeros((total, 2))
    for p0, sg in pieces:
        y[p0 : p0 + len(sg)] += sg
    bed_info = None
    if bed_db is not None:
        ref = float(np.median([it["level_db"] + g for it, g in zip(items, gains)]))
        if room_tone:
            t, srt = sc.read(Path(room_tone))
            bed = sc.loop_bed(sc.resample(t, srt, sr), len(y), sr)
        else:
            bed = sc.synth_bed(len(y), sr, seed=zlib.crc32((label or "sequence").encode("utf-8")))
        k = min(len(y) // 4, int(0.5 * sr))
        fade = np.ones(len(y))
        fade[:k] = np.linspace(0, 1, k)
        fade[-k:] = np.linspace(1, 0, k)
        y += bed * 10 ** ((ref - bed_db) / 20) * fade[:, None]
        bed_info = {"bed_db": bed_db, "room_tone": room_tone, "ref_level_db": round(ref, 2)}
    pk = float(np.max(np.abs(y)))
    gain = 1.0
    if pk > 10 ** (-1 / 20):
        gain = 10 ** (-1 / 20) / pk
        y *= gain
    out = Path(out)
    sc.write(out, y, sr)
    meta = {"kind": "sequence", "label": label, "duration": round(len(y) / sr, 3), "sample_rate": sr,
            "gaps": gaps, "gains_db": gains, "options": o, "bed": bed_info, "peak_gain_db": round(20 * math.log10(gain), 2),
            "segments": segs, "warnings": pl["warnings"]}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _files(items: list[str]) -> list[str]:
    out = []
    for it in items:
        out += sorted(glob.glob(it)) if any(c in it for c in "*?") else [it]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="拼接空间化后的句子")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "render"):
        p = sub.add_parser(name)
        p.add_argument("files", nargs="+")
        p.add_argument("--speed", type=float, default=DEFAULTS["speed"], help="声源移动速度 m/s（算建议空闲用）")
        p.add_argument("--base", type=float, default=DEFAULTS["base"], help="不移动时的基本停顿 s")
        p.add_argument("--gap-min", type=float, default=DEFAULTS["gap_min"])
        p.add_argument("--gap-max", type=float, default=DEFAULTS["gap_max"])
        p.add_argument("--tail", type=float, default=DEFAULTS["tail"], help="句尾保留的房间余音 s")
        if name == "render":
            p.add_argument("-o", "--out", required=True)
            p.add_argument("--gaps", default=None, help="每个接缝的空闲秒数，逗号分隔；不给就用建议值")
            p.add_argument("--gains", default=None, help="每句的音量增益 dB，逗号分隔（如 6,0,0,-3,4,2）；不给 = 都不改")
            p.add_argument("--bed", type=float, default=None, help="全场底噪比语音低多少 dB（不给 = 不加）")
            p.add_argument("--room-tone", default=None)
            p.add_argument("--label", default="")
            p.add_argument("--overwrite", action="store_true", help="输出位置已有不是本工具生成的同名文件时也覆盖（输入文件仍然不会被覆盖）")
    a = ap.parse_args(argv)
    opt = {"speed": a.speed, "base": a.base, "gap_min": a.gap_min, "gap_max": a.gap_max, "tail": a.tail,
           "overwrite": getattr(a, "overwrite", False)}
    files = _files(a.files)
    if a.cmd == "plan":
        r = plan(files, opt)
        for it in r["items"]:
            print(f"{it['name']}：语音 {it['speech'][0]:.2f}–{it['speech'][1]:.2f} s / {it['duration']:.2f} s")
        for g in r["gaps"]:
            mv = "位置未知" if g["move_m"] is None else f"移动 {g['move_m']:.2f} m"
            print(f"  {g['after']} → {g['before']}：{mv}，建议空闲 {g['suggested']:.2f} s")
        for w in r["warnings"]:
            print("提示：" + w)
        return 0
    gaps = None if not a.gaps else [float(v) for v in a.gaps.split(",")]
    gains = None if not a.gains else [float(v) for v in a.gains.split(",")]
    try:
        m = render(files, gaps, a.out, opt, a.bed, a.room_tone, a.label, gains)
    except ValueError as e:   # 参数不对、输出会盖掉输入：只报原因，不打出 Python 的调用栈
        raise SystemExit(str(e)) from None
    print(f"→ {a.out}：{m['duration']:.2f} s，{len(m['segments'])} 段，空闲 {m['gaps']}", file=sys.stderr)
    for w in m["warnings"]:
        print("提示：" + w, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
