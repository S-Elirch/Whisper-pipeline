#!/usr/bin/env python3
r"""
motion.py — 运动路径「写作格式」(whisper-pipeline/motion v2；v1 照样能读) → spatial.Path3 关键帧 / 剧本

给人或 LLM 写的格式：位置用词语（右耳、左后、头顶……），距离用词语（贴耳、一臂……），时间可以锚定到
音频里检测到的短句起点（onset:2），还能声明听者姿势（趴在桌上时，现实里的"上方"在听者头部坐标里是"后方"）。
导入时按每个音频文件的实际时长与短句起点编译成普通的关键帧路径（按秒），之后仍可在时间轴上微调。

  uv run python engine\motion.py compile scene.json out\scene_desk\L4_b1.wav --field data\hrir\field_ku100_nf_3d
  uv run python engine\motion.py brief out\scene_desk\*.wav --field data\hrir\field_ku100_nf_3d   # 给 AI 的说明
  uv run python engine\motion.py schema                                                        # JSON Schema

文档结构（只有 keys 字段是必需的；也接受现有的原生路径 {time, keys:[{t, az, el, dist, ease}]}）：
{
  "format": "whisper-pipeline/motion", "version": 1,
  "title": "…", "listener": {"pose": "upright" | "face_down"}, "frame": "world" | "head",
  "clips": [ {"match": "L4", "label": "贴耳", "keys": [ … ], "sway": {"deg": 6, "period": 2.5}} ]
  或者单段： "keys": [ … ], "sway": { … }
}
v2 每段（clip）可选：text 台词；gap 距上一句说完的空闲秒数，或 start 在剧本里的开始秒数（二选一）；
  room 空间量 0–1；dist_atten 远近音量差 0–1；gain 这一句的增益 dB。导入成剧本时一段 = 一句，按顺序排；
  match 对上多个文件（如 L4_b1、L4_b2）时只建一句，用文件名排序的第一个，其余作为备选。
关键帧：
  at      时间：秒数 2.5 | "40%" | "start" | "end" | "onset:2"（第 2 个短句的开头）| "offset:2"（第 2 个短句的结尾）
          锚点后可加偏移："onset:2-0.3"、"end-1"
  where   方位词：front 前 / right-front 右前 / right 右 / right-behind 右后 / behind 后 / left-behind 左后 /
          left 左 / left-front 左前 / right-ear 右耳 / left-ear 左耳（耳边：方位 ±90°，没写的高度、距离按平视、贴耳）；或数字 az（度，正 = 右）
  height  above 上方(+40°) / overhead 头顶(+80°) / level 平视(0) / below 下方(−35°)；或数字 el
  dist    ear 贴耳(0.25) / close 很近(0.4) / near 近(0.6) / arm 一臂(0.9) / far 远(1.5)；或米数
  ease    到下一帧的过渡：ease 缓入缓出 / linear 匀速 / in 渐快 / out 渐慢 / hold 停住
  via     到这一帧时从哪边绕：front / behind / left / right / shortest（默认最短；按听者听到的方向）；
          overhead = 从头顶正上方越过（先升到头顶再落到这一帧；需要有 90° 仰角数据的库，按头部方向）
  没写的字段沿用上一帧。
姿势：frame = world（默认，有姿势时）表示 where/height/az/el 描述的是现实中相对听者身体的方向，再按姿势换算到
  头部坐标；face_down = 趴在桌上（脸朝下、头顶朝前）：现实的上方 → 头部的后方，现实的后方 → 头部的下方（脖子方向）。
依赖：numpy；读音频用 space_chain.read。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):   # 直接运行（python engine\motion.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FORMAT = "whisper-pipeline/motion"
WHERE = {
    "front": 0, "前": 0, "正前": 0, "前方": 0,
    "right-front": 45, "右前": 45, "前右": 45,
    "right": 90, "右": 90, "右侧": 90, "右边": 90,
    "right-behind": 135, "right-back": 135, "右后": 135, "后右": 135,
    "behind": 180, "back": 180, "后": 180, "后方": 180, "背后": 180, "正后": 180, "身后": 180,
    "left-behind": -135, "left-back": -135, "左后": -135, "后左": -135,
    "left": -90, "左": -90, "左侧": -90, "左边": -90,
    "left-front": -45, "左前": -45, "前左": -45,
    "right-ear": 90, "右耳": 90, "left-ear": -90, "左耳": -90,
}
EAR_WORDS = {"right-ear", "右耳", "left-ear", "左耳"}
HEIGHT = {"overhead": 80, "头顶": 80, "正上方": 80, "above": 40, "上方": 40, "上": 40, "高": 40,
          "level": 0, "平视": 0, "同高": 0, "耳高": 0, "below": -35, "下方": -35, "下": -35, "低": -35}
DIST = {"ear": 0.25, "贴耳": 0.25, "耳边": 0.25, "close": 0.4, "很近": 0.4, "near": 0.6, "近": 0.6,
        "arm": 0.9, "一臂": 0.9, "一臂远": 0.9, "far": 1.5, "远": 1.5, "很远": 1.5}
EASE = {"ease": "ease", "缓入缓出": "ease", "linear": "linear", "匀速": "linear", "in": "in", "渐快": "in", "加速": "in",
        "out": "out", "渐慢": "out", "减速": "out", "hold": "hold", "停住": "hold", "保持": "hold"}
VIA = {"front": 0, "前": 0, "behind": 180, "back": 180, "后": 180, "right": 90, "右": 90, "left": -90, "左": -90,
       "shortest": None, "最短": None, "overhead": "top", "over": "top", "头顶": "top", "越过头顶": "top"}
POSES = ("upright", "face_down")
CLIP_EXTRA = ("text", "gap", "start", "room", "dist_atten", "gain")  # v2：剧本用的按句字段


class MotionError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# 解析文本（LLM 的回答常带 ```json 代码块或前后说明文字）
# --------------------------------------------------------------------------- #
def parse_text(text: str) -> dict:
    """从回答里取出写作格式（见 extract_doc）。"""
    return extract_doc(text)[0]


# --------------------------------------------------------------------------- #
# 音频信息：时长与短句起止（与 space_chain.soften 的检测参数一致）
# --------------------------------------------------------------------------- #
def phrases(x: np.ndarray, sr: int, rel_db: float = -45.0, min_gap_ms: float = 150.0, hang_ms: float = 80.0,
            min_len_ms: float = 120.0) -> list[tuple[float, float]]:
    x = x.mean(axis=1) if x.ndim == 2 else x
    h = max(1, int(0.005 * sr))
    n = len(x) // h
    if n == 0:
        return []
    e = 10 * np.log10(np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) + 1e-20)
    act = e > e.max() + rel_db
    k = int(hang_ms / 5)
    act = np.convolve(act.astype(float), np.ones(2 * k + 1))[k : k + n] > 0   # 不用 mode="same"：音频比核短时长度不对（核查 M7 / R1）
    gap = int(min_gap_ms / 5)
    runs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = [((a + k) * h / sr, max(a + k + 1, b - k) * h / sr) for a, b in merged]  # 去掉 hang 的外延
    return [(round(a, 3), round(b, 3)) for a, b in out if (b - a) * 1000 >= min_len_ms]


def audio_info(path: str | Path) -> dict:
    from engine import space_chain as sc

    x, sr = sc.read(Path(path))
    return {"file": Path(path).name, "stem": Path(path).stem, "duration": round(len(x) / sr, 3), "phrases": phrases(x, sr)}


# --------------------------------------------------------------------------- #
# 编译
# --------------------------------------------------------------------------- #
def _num(v, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise MotionError(f"{what} 应是数字或词语，收到 {v!r}") from None
    if not math.isfinite(f):
        raise MotionError(f"{what} 不是有限数字")
    return f


def resolve_time(at, info: dict, warn: list) -> float:
    dur = float(info.get("duration") or 10.0)
    ph = info.get("phrases") or []
    if at is None:
        raise MotionError("关键帧缺少 at（时间）")
    if isinstance(at, (int, float)):
        if isinstance(at, bool) or not math.isfinite(float(at)):   # 核查 M7：NaN 会一路进到路径里
            raise MotionError(f"时间应是有限的秒数，收到 {at!r}")
        return float(at)
    s = str(at).strip().lower().replace("：", ":").replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)%", s)   # 只认一个小数点：「1.2.3%」以前抛的是 Python 的原始错误（核查 M7）
    if m:
        return dur * float(m.group(1)) / 100
    m = re.fullmatch(r"(start|开头|end|结尾|onset:(\d+)|offset:(\d+))([+-]\d+(?:\.\d+)?)?", s)
    if not m:
        try:
            return float(s)
        except ValueError:
            raise MotionError(f"看不懂的时间 {at!r}（可用：秒数、40%、start、end、onset:2、offset:2，可加 ±秒）") from None
    base, on, off, d = m.group(1), m.group(2), m.group(3), m.group(4)
    if base in ("start", "开头"):
        t = 0.0
    elif base in ("end", "结尾"):
        t = dur
    else:
        idx = int(on or off)
        if not ph:
            warn.append(f"{info.get('file', '音频')} 没检测到短句，{at} 按 0 秒处理")
            t = 0.0
        elif idx < 1 or idx > len(ph):
            warn.append(f"{info.get('file', '音频')} 只有 {len(ph)} 个短句，{at} 改用最后一个")
            t = ph[-1][0 if on else 1]
        else:
            t = ph[idx - 1][0 if on else 1]
    return t + (float(d) if d else 0.0)


def to_head(az: float, el: float, pose: str) -> tuple[float, float]:
    """现实中相对听者身体的方向 → 听者头部坐标。"""
    if pose == "upright":
        return az, el
    a, e = math.radians(az), math.radians(el)
    wx, wy, wz = math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)  # 右、前、上
    if pose == "face_down":  # 头前 = 现实下，头上 = 现实前，头右 = 现实右
        right, front, up = wx, -wz, wy
    else:
        raise MotionError(f"不认识的姿势 {pose!r}（可用：{'、'.join(POSES)}）")
    up = max(-1.0, min(1.0, up))
    return math.degrees(math.atan2(right, front)), math.degrees(math.asin(up))


def to_world(az: float, el: float, pose: str) -> tuple[float, float]:
    """to_head 的逆变换：听者头部坐标 → 现实中相对听者身体的方向（导出写作格式时用）。"""
    if pose == "upright":
        return az, el
    a, e = math.radians(az), math.radians(el)
    right, front, up = math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)
    if pose == "face_down":
        wx, wy, wz = right, up, -front
    else:
        raise MotionError(f"不认识的姿势 {pose!r}（可用：{'、'.join(POSES)}）")
    wz = max(-1.0, min(1.0, wz))
    return math.degrees(math.atan2(wx, wy)), math.degrees(math.asin(wz))


def _word(table: dict, v, what: str):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower().replace("_", "-").replace(" ", "")
    if s in table:
        return table[s]
    try:
        return float(s.rstrip("m°度"))
    except ValueError:
        raise MotionError(f"不认识的{what} {v!r}（可用：{'、'.join(k for k in table if re.match(r'^[a-z-]+$', k))}，或数字）") from None


def _unwrap(target: float, prev: float, via) -> float:
    """选一个与 target 同向（差 360° 的整数倍）的数，使从 prev 过去的路线经过 via（None = 最短）。"""
    base = target + 360 * round((prev - target) / 360)  # 最短
    if via is None:
        return base
    best = None
    for c in (base - 360, base, base + 360):
        lo, hi = sorted((prev, c))
        hit = any(lo <= via + 360 * k <= hi for k in range(-3, 4))
        if hit and (best is None or abs(c - prev) < abs(best - prev)):
            best = c
    return base if best is None else best


OVER_SPLIT = {"ease": ("in", "out"), "linear": ("linear", "linear"), "in": ("in", "linear"), "out": ("linear", "out")}


def _overhead(out: list, r: dict, az: float, el: float, top: float, field, warn: list, n: int) -> bool:
    """via overhead：在上一帧和这一帧之间插入头顶的两帧——先沿上一帧的方位升到正上方，在头顶换到这一帧的方位（停住即换，
    同一个点听不出跳变），再沿这一帧的方位落下来。时间按两段的角度分配，整段速度连续。"""
    if not out:
        warn.append(f"第 {n} 帧：via overhead 要有上一帧才能越过，已忽略")
        return False
    if field is not None and not field.get("has_el"):
        warn.append(f"第 {n} 帧：这个库没有仰角数据，via overhead 按最短路线")
        return False
    if top < 89:
        warn.append(f"第 {n} 帧：这个库的仰角最高 {top:g}°，没有头顶数据，via overhead 按最短路线")
        return False
    p = out[-1]
    if p["ease"] == "hold":
        warn.append(f"第 {n} 帧：上一帧是 hold（停住再跳），via overhead 不起作用")
        return False
    t0, t1 = float(p["t"]), float(r["t"])
    if t1 - t0 < 0.1:
        warn.append(f"第 {n} 帧：离上一帧不到 0.1 s，来不及越过头顶，按最短路线")
        return False
    up, down = max(top - p["el"], 1.0), max(top - el, 1.0)
    tm = t0 + (t1 - t0) * up / (up + down)
    tm = min(max(tm, t0 + 0.03), t1 - 0.04)
    e1, e2 = OVER_SPLIT.get(p["ease"], ("in", "out"))
    p["ease"] = e1
    dm = p["dist"] if p["dist"] == r["dist"] or p["dist"] is None or r["dist"] is None else p["dist"] + (r["dist"] - p["dist"]) * up / (up + down)
    out.append({"t": round(tm, 3), "az": round(p["az"], 1), "el": round(top, 1), "dist": dm, "ease": "hold"})
    out.append({"t": round(tm + 0.01, 3), "az": round(az, 1), "el": round(top, 1), "dist": dm, "ease": e2})
    return True


def compile_clip(keys: list, info: dict, pose: str, frame: str, field: dict | None, sway: dict | None,
                 label: str = "", explain: list | None = None) -> tuple[dict, list[str]]:
    """explain：给一个空列表时，按输出的每一帧填一条说明（给 Agent 核对用，不进剧本、不影响结果）：
    src = 第几个输入帧，at = 原来写的时间（不是数字时），imp = 没写、由工具补的项（inh 沿用上一帧 / def 起始默认 / ear 耳边补的），
    tclamp = 超出音频长度前的时间，clamp = 超出库范围前的值，ins = 工具插入的帧（overhead 越过头顶 / sway 轻轻晃）。"""
    warn: list[str] = []
    if not isinstance(keys, list) or not keys:
        raise MotionError("keys 应是非空列表")
    dur = float(info.get("duration") or 10.0)
    cur = {"az": 90.0, "el": 0.0, "dist": 0.6}
    origin = {"az": "def", "el": "def", "dist": "def"}   # 当前值从哪来（给 explain）
    raw = []
    for i, k in enumerate(keys, 1):
        if not isinstance(k, dict):
            raise MotionError(f"第 {i} 个关键帧不是对象")
        t = resolve_time(k.get("at", k.get("t")), info, warn)
        ear: set = set()
        where = k.get("where")
        if where is not None:
            cur["az"] = _word(WHERE, where, "方位")
            if str(where).strip().lower().replace("_", "-") in EAR_WORDS:   # 耳边 = 快捷位置：没写的高度、距离按平视、贴耳（和词表的「右耳边」一致）
                if "dist" not in k:
                    cur["dist"] = DIST["ear"]
                    ear.add("dist")
                if "height" not in k and "el" not in k:
                    cur["el"] = HEIGHT["level"]
                    ear.add("el")
        if "az" in k:
            cur["az"] = _num(k["az"], "az")
        if "height" in k:
            cur["el"] = _word(HEIGHT, k["height"], "高度")
        if "el" in k:
            cur["el"] = _num(k["el"], "el")
        if "dist" in k:
            cur["dist"] = _word(DIST, k["dist"], "距离")
        wrote = {f for f, ks in (("az", ("where", "az")), ("el", ("height", "el")), ("dist", ("dist",))) if any(k.get(x) is not None for x in ks)}
        imp = {}
        for f in ("az", "el", "dist"):
            if f in ear:
                origin[f] = imp[f] = "ear"
            elif f in wrote:
                origin[f] = "set"
            else:
                imp[f] = "def" if origin[f] == "def" else "inh"
        at_raw = k.get("at", k.get("t"))
        ease = EASE.get(str(k.get("ease", "ease")).strip().lower(), None)
        if ease is None:
            warn.append(f"第 {i} 帧：不认识的过渡 {k.get('ease')!r}，按缓入缓出")
            ease = "ease"
        via = k.get("via")
        via = VIA.get(str(via).strip().lower(), "bad") if via is not None else None
        if via == "bad":
            warn.append(f"第 {i} 帧：不认识的 via {k.get('via')!r}，按最短路线")
            via = None
        raw.append({"t": t, "az": cur["az"], "el": cur["el"], "dist": cur["dist"], "ease": ease, "via": via,
                    "_m": {"src": i, "at": at_raw if isinstance(at_raw, str) else None, "imp": imp}})
    # 时间：排序、夹到 [0, 时长]
    for r in raw:
        if r["t"] < 0 or r["t"] > dur + 1e-6:
            warn.append(f"时间 {r['t']:.2f}s 超出音频长度 {dur:.2f}s，已夹到范围内")
            r["_m"]["tclamp"] = round(r["t"], 3)
            r["t"] = min(max(r["t"], 0.0), dur)
    raw.sort(key=lambda r: r["t"])
    # 姿势换算 + 方位连续（按听者听到的方向选绕行）
    heads = [to_head(r["az"], r["el"], pose) if frame == "world" else (r["az"], r["el"]) for r in raw]
    # 正上/正下（|仰角| > 85°）时方位没有意义：沿用相邻帧的方位，免得插值时无端扫过一侧
    for i, (az, el) in enumerate(heads):
        if abs(el) > 85:
            nb = next((heads[j][0] for j in list(range(i + 1, len(heads))) + list(range(i - 1, -1, -1)) if abs(heads[j][1]) <= 85), az)
            heads[i] = (nb, el)
    top = 90.0
    if field and field.get("has_el"):
        top = min(90.0, float((field.get("el_range") or [0, 0])[1]))
    out, prev, meta = [], None, []
    for i, (r, (az, el)) in enumerate(zip(raw, heads)):
        over = r["via"] == "top"
        az = az if prev is None else _unwrap(az, prev, None if over else r["via"])
        if over:
            n0 = len(out)
            over = _overhead(out, r, az, el, top, field, warn, i + 1)
            meta += [{"ins": "overhead"} for _ in range(len(out) - n0)]
        prev = az
        out.append({"t": round(r["t"], 3), "az": round(az, 1), "el": round(el, 1), "dist": r["dist"], "ease": r["ease"]})
        meta.append(dict(r["_m"]))
    # 库的范围
    if field:
        lo, hi = (field.get("dists") or [None, None])[0], (field.get("dists") or [None, None])[-1]
        er = field.get("el_range") or [0, 0]
        for j, o in enumerate(out):
            mj = meta[j].setdefault("clamp", {})
            if field.get("dist_adjustable") and lo is not None:
                if not (lo - 1e-6 <= o["dist"] <= hi + 1e-6):
                    warn.append(f"{o['t']:.2f}s：距离 {o['dist']:g} m 超出这个库的 {lo:g}–{hi:g} m，已限制")
                    mj["dist"] = o["dist"]
                    o["dist"] = min(max(o["dist"], lo), hi)
            if not field.get("has_el"):
                if abs(o["el"]) > 0.5:
                    warn.append(f"{o['t']:.2f}s：这个库没有仰角数据，仰角 {o['el']:g}° 按 0° 处理")
                    mj["el"] = o["el"]
                    o["el"] = 0.0
            elif not (er[0] - 1e-6 <= o["el"] <= er[1] + 1e-6):
                warn.append(f"{o['t']:.2f}s：仰角 {o['el']:g}° 超出这个库的 {er[0]:g}…{er[1]:g}°，已限制")
                mj["el"] = o["el"]
                o["el"] = min(max(o["el"], er[0]), er[1])
            md = field.get("el_min_dist")
            if field.get("has_el") and md and o["dist"] < md - 1e-6 and abs(o["el"]) > 10:
                warn.append(f"{o['t']:.2f}s：{o['dist']:g} m 比 {md:g} m 近，这个库在那里只有水平面数据，仰角会减弱")
    # 合并同一时刻的帧（后写的覆盖）
    ded: list[dict] = []
    dmeta: list[dict] = []
    for o, m in zip(out, meta):
        if ded and abs(ded[-1]["t"] - o["t"]) < 1e-3:
            ded[-1], dmeta[-1] = o, m
        else:
            ded.append(o)
            dmeta.append(m)
    out, meta = ded, dmeta
    if sway:
        base = [(o["t"], m) for o, m in zip(out, meta)]
        out = add_sway(out, sway, info, warn)
        meta = [next((m for t0, m in base if abs(t0 - o["t"]) < 1e-3), {"ins": "sway"}) for o in out]
    if explain is not None:
        explain[:] = [{k: v for k, v in m.items() if v not in (None, {}, "")} for m in meta]
    return {"time": "sec", "label": label, "keys": out}, warn


def add_sway(keys: list[dict], sw: dict, info: dict, warn: list) -> list[dict]:
    """在 [from, to] 区间内叠加左右轻晃：每半个周期一个晃动节点，偏移交替 ±deg（两端为 0），距离可选 ±cm。
    原来的关键帧全部保留（位置 + 该时刻的晃动偏移），晃动节点放在原路径上的位置 + 偏移。以前区间里原来的关键帧
    会被丢掉，移动的路径会变形、hold 变成平滑过渡（核查 M3）。静止的路径（词表的「轻轻晃」）结果和以前相同。"""
    from engine import spatial as sp

    deg = float(sw.get("deg", 5))
    per = float(sw.get("period", 2.5))
    dcm = float(sw.get("dist_cm", 0)) / 100
    # 人轻轻晃没那么快（12-03 用户）：周期不短于 SWAY_MIN_PERIOD，幅度不超过 SWAY_MAX_DEG，最快的转动不超过 SWAY_MAX_DPS。
    # 晃动在两个节点之间缓入缓出，最快的角速度 = 2π·deg / 周期。超出的夹到上限并提示，不报错
    if per < SWAY_MIN_PERIOD:
        warn.append(f"晃动周期 {per:g} s 太快，人轻轻晃不了那么快，按 {SWAY_MIN_PERIOD:g} s")
        per = SWAY_MIN_PERIOD
    lim = min(SWAY_MAX_DEG, SWAY_MAX_DPS * per / (2 * np.pi))
    if abs(deg) > lim + 1e-9:
        warn.append(f"晃动幅度 {deg:g}° 太大（周期 {per:g} s 时最多 {lim:.1f}°，最快约 {SWAY_MAX_DPS:g}°/s），按 {lim:.1f}°")
        deg = float(np.sign(deg) * lim)
    dur = float(info.get("duration") or 10.0)
    t0 = resolve_time(sw.get("from", "start"), info, warn)
    t1 = resolve_time(sw.get("to", "end"), info, warn)
    if t1 - t0 < per / 2:
        return keys
    base = sp.Path3({"time": "sec", "keys": keys})
    nodes = list(np.arange(t0, t1, per / 2)) + [t1]
    if len(nodes) > 2 and nodes[-1] - nodes[-2] < per * 0.375:   # 最后一段太短：去掉倒数第二个节点，晃动在更长的一段里收回 0（以前会在 0.1 s 内跳回）
        nodes.pop(-2)
    sgn = [0 if i in (0, len(nodes) - 1) else (1 if i % 2 else -1) for i in range(len(nodes))]

    def offset(t: float) -> float:   # 晃动偏移的形状：节点之间缓入缓出，区间外为 0
        if t <= nodes[0] or t >= nodes[-1]:
            return 0.0
        j = int(np.searchsorted(nodes, t, side="right")) - 1
        u = (t - nodes[j]) / (nodes[j + 1] - nodes[j])
        return sgn[j] + (sgn[j + 1] - sgn[j]) * (0.5 - 0.5 * np.cos(np.pi * u))

    kt = [float(k["t"]) for k in keys]
    inside = lambda t: t0 - 1e-3 <= t <= t1 + 1e-3   # noqa: E731

    def moving(i: int) -> bool:   # 原来第 i 段（关键帧 i → i+1）在动吗；hold 段在下一帧之前是静止的
        if i + 1 >= len(keys) or keys[i].get("ease") == "hold":
            return False
        a, b = keys[i], keys[i + 1]
        return any(abs(float(a.get(q) or 0) - float(b.get(q) or 0)) > 1e-6 for q in ("az", "el", "dist"))

    def seg_of(t: float) -> int:   # t 落在原来第几段；第一帧之前算 -1
        return int(np.searchsorted(kt, t + 1e-9, side="right")) - 1

    step = per / DENSE_PER_PERIOD   # 在动的段上取点的间隔按晃动周期算（以前固定 0.12 s，16 s 一句上百个点）
    near_key = lambda t: any(abs(t - x) < 0.02 for x in kt)   # noqa: E731  离原关键帧 20 ms 以内的点不另加
    pts = set(kt)
    for t in nodes:   # 静止的段：晃动节点（和以前一样）
        i = seg_of(t)
        if not (0 <= i < len(keys) and moving(i)) and not near_key(t):
            pts.add(float(t))
    for i in range(len(keys) - 1):   # 在动的段：沿原路径取点，保证加晃动后仍贴着原路径
        if moving(i):
            a, b = max(kt[i], t0), min(kt[i + 1], t1)
            if a >= b:
                continue
            # 点数：每个晃动周期 DENSE_PER_PERIOD 个；原路径本身移动得多（快速换边等）时再加密，每一小段原路径最多移动 DENSE_MAX_DEG
            mv = max(abs(float(keys[i].get(q) or 0) - float(keys[i + 1].get(q) or 0)) * (100 if q == "dist" else 1) for q in ("az", "el", "dist"))
            n = max(int(np.ceil((b - a) / step)), int(np.ceil(mv * (b - a) / max(kt[i + 1] - kt[i], 1e-6) / DENSE_MAX_DEG)), 1)
            for t in np.linspace(a, b, n + 1)[1:-1]:
                if not near_key(t):
                    pts.add(float(t))
    if t0 > kt[0] and not near_key(t0):
        pts.add(float(t0))
    if t1 < kt[-1] and not near_key(t1):
        pts.add(float(t1))
    ts = sorted(pts)
    P = base.eval(np.array(ts), dur)

    new = []
    for j, t in enumerate(ts):
        orig = next((k for k in keys if abs(k["t"] - t) < 1e-9), None)
        if orig is not None and not inside(t):
            new.append(dict(orig))   # 区间外的原关键帧：原样
            continue
        o = offset(t) if inside(t) else 0.0
        d = None if P["dist"] is None else float(P["dist"][j]) + o * dcm
        i = seg_of(t)
        nxt = ts[j + 1] if j + 1 < len(ts) else None
        if 0 <= i < len(keys) and moving(i):
            ease = "linear"   # 密的点之间走直线
        elif 0 <= i < len(keys) and keys[i].get("ease") == "hold" and nxt is not None and any(abs(nxt - x) < 1e-9 for x in kt):
            ease = "hold"     # 原来停住再跳：到下一帧之前的最后一小段保持 hold
        else:
            ease = "ease"     # 静止段里的晃动
        new.append({"t": round(float(t), 3), "az": round(float(P["az"][j]) + o * deg, 1), "el": round(float(P["el"][j]), 1),
                    "dist": None if d is None else round(d, 3), "ease": ease})
    return new


DENSE_PER_PERIOD = 8   # 给在动的段加晃动时，每个晃动周期取几个点（2.5 s 的周期 → 约 0.31 s 一个点）
DENSE_MAX_DEG = 12.0   # 原路径移动得快时再加密：相邻两点之间原路径最多移动这么多（度；距离按 1 cm ≈ 1°）
SWAY_MIN_PERIOD = 2.0  # 晃动周期下限（秒）
SWAY_MAX_DEG = 15.0    # 晃动幅度上限（度，单侧）
SWAY_MAX_DPS = 20.0    # 晃动最快的转动（度 / 秒）：远低于说话时点头、转头的速度，是「轻轻晃」


def _match(pattern: str, stem: str) -> bool:
    p = str(pattern).strip()
    if p in ("", "*"):
        return True
    if any(ch in p for ch in "*?["):
        import fnmatch

        return fnmatch.fnmatch(stem.lower(), p.lower())
    return re.search(rf"(^|[_\-. ]){re.escape(p.lower())}($|[_\-. ])", stem.lower()) is not None


def compile_doc(doc: dict, infos: list[dict], field: dict | None = None, default_duration: float = 10.0) -> dict:
    """返回 {"results": [{file, clip, path, warnings}], "unmatched": [file], "native": bool, "title": str}。"""
    if not isinstance(doc, dict):
        raise MotionError("顶层应是 JSON 对象")
    if not infos:
        infos = [{"file": "", "stem": "", "duration": default_duration, "phrases": []}]
    # 原生路径：{time, keys:[{t, az, …}]}
    if is_native(doc):
        from engine import spatial as sp

        p = sp.Path3(doc)
        return {"native": True, "title": doc.get("label", ""), "unmatched": [],
                "results": [{"file": i["file"], "clip": doc.get("label", ""), "path": p.to_json(), "warnings": []} for i in infos]}
    if doc.get("format") not in (None, FORMAT):
        raise MotionError(f"format 应为 {FORMAT}")
    if doc.get("version") not in (None, 1, 2):
        raise MotionError("version 应为 1 或 2")
    pose = str((doc.get("listener") or {}).get("pose", "upright")).strip().lower()
    if pose not in POSES:
        raise MotionError(f"不认识的姿势 {pose!r}（可用：{'、'.join(POSES)}）")
    frame = str(doc.get("frame") or ("world" if pose != "upright" else "head")).strip().lower()
    if frame not in ("world", "head"):
        raise MotionError("frame 应为 world 或 head")
    clips = doc.get("clips")
    if clips is None:
        clips = [{"match": "*", "label": doc.get("title", ""), "keys": doc.get("keys"), "sway": doc.get("sway")}]
    if not isinstance(clips, list) or not clips:
        raise MotionError("clips 应是非空列表")
    res, unmatched = [], []
    for info in infos:
        clip = next((c for c in clips if _match(c.get("match", "*"), info.get("stem", ""))), None)
        if clip is None and len(infos) == 1 and len(clips) == 1:
            clip = clips[0]
        if clip is None:
            unmatched.append(info["file"])
            continue
        label = str(clip.get("label") or clip.get("match") or doc.get("title") or "")
        path, warn = compile_clip(clip.get("keys"), info, pose, frame, field, clip.get("sway"), label)
        res.append({"file": info["file"], "clip": label, "path": path, "warnings": warn,
                    **{k: clip[k] for k in CLIP_EXTRA if clip.get(k) is not None}})
    return {"native": False, "title": doc.get("title", ""), "results": res, "unmatched": unmatched}


# --------------------------------------------------------------------------- #
# 从 AI 的回答里找出 JSON；导入前的完整校验（有错就整份不导入，一次列出所有错误）
# --------------------------------------------------------------------------- #
KNOWN_TOP = {"format", "version", "title", "listener", "frame", "clips", "keys", "sway", "note", "label", "time"}
KNOWN_CLIP = {"match", "label", "keys", "sway"} | set(CLIP_EXTRA)
KNOWN_KEY = {"at", "t", "where", "az", "height", "el", "dist", "ease", "via"}
KNOWN_SWAY = {"deg", "period", "dist_cm", "from", "to"}
_JSON_MSG = [("Illegal trailing comma", "末尾多了一个逗号"), ("Expecting property name enclosed in double quotes", "这里应是用英文双引号括起来的键名（常见原因：多了一个逗号，或用了中文引号）"),
             ("Expecting ',' delimiter", "这里缺少逗号"), ("Expecting ':' delimiter", "这里缺少英文冒号 :"), ("Expecting value", "这里缺少值"),
             ("Unterminated string", "字符串没有结束（缺少英文双引号）"), ("Extra data", "JSON 结束后还有多余内容"),
             ("Invalid control character", "字符串里有换行等控制字符"), ("Invalid \\escape", "字符串里有错误的反斜杠转义")]


def _json_diag(t: str, e: json.JSONDecodeError) -> str:
    msg = next((zh for en, zh in _JSON_MSG if e.msg.startswith(en)), e.msg)
    lines = t.splitlines() or [""]
    ln = lines[e.lineno - 1] if 0 < e.lineno <= len(lines) else ""
    a = max(0, e.colno - 30)
    near = ln[a: e.colno + 20]
    import unicodedata

    pad = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in ln[a: e.colno - 1])
    out = [f"JSON 格式错误：第 {e.lineno} 行第 {e.colno} 列，{msg}", f"  附近：{near!s}", f"        {' ' * pad}↑"]
    why = []
    if re.search(r",\s*[}\]]", t):
        why.append("有对象或列表末尾多了逗号（如 {\"a\": 1,}）")
    if re.search(r"(^|\s)//", t) or "/*" in t:
        why.append("有 // 或 /* */ 注释，JSON 不允许注释")
    if re.search(r"[“”‘’]", t):
        why.append("有中文引号 “ ” ‘ ’，JSON 只认英文双引号")
    if re.search(r"\"\s*[：，]|[：，]\s*\"", t):
        why.append("有全角冒号或逗号（： ，），JSON 只认英文的 : 和 ,")
    depth, ins, esc = 0, False, False
    for ch in t:
        if ins:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                ins = False
            continue
        if ch == '"':
            ins = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    if depth > 0 or ins:
        n = len(re.findall(r'"match"\s*:', t))
        cut = (f"回答被截断了：写到第 {n} 段就停了，括号没有闭合。请让 AI 重新输出完整的 JSON（不要省略任何一段）" if n
               else "回答被截断了，括号没有闭合。请让 AI 重新输出完整的 JSON")
        return "\n".join([cut] + out[1:] + (["  另外：" + "；".join(why)] if why else []))
    if why:
        out.append("  可能的原因：" + "；".join(why))
    return "\n".join(out)


def extract_doc(text: str) -> tuple[dict, list[str]]:
    """从 AI 的回答里找出写作格式：先找 ```json 代码块，再从每个 { 开始试，取第一个能完整解析、带 clips 或 keys 的对象。
    只接受标准 JSON，不自动修正；找不到就报错，写明位置和常见原因。返回 (文档, 提示)。"""
    t = str(text).strip().lstrip("﻿")
    notes: list[str] = []
    blocks = [m.group(1) for m in re.finditer(r"```[ \t]*(?:json|JSON|jsonc|javascript|js)?[ \t]*\n?(.*?)```", t, re.S)]
    good = []
    for b in blocks:
        try:
            d = json.loads(b)
        except json.JSONDecodeError:
            continue
        if _is_doc(d):
            good.append(d)
    if good:
        if len(good) > 1:
            notes.append(f"回答里有 {len(good)} 份 JSON，用了第一份")
        return good[0], notes
    dec = json.JSONDecoder()
    multi = bool(re.search(r'"clips"\s*:', t))   # 多段的回答只接受带 clips 的整份，不会拿某一段冒充
    for m in re.finditer(r"\{", t):
        try:
            d, _ = dec.raw_decode(t, m.start())
        except json.JSONDecodeError:
            continue
        if _is_doc(d) and (not multi or "clips" in d):
            return d, notes
    # 找不到能解析的：挑最像的一段报告错误
    cand = next((b for b in blocks if '"clips"' in b), None) or next((b for b in blocks if '"keys"' in b), None)
    if cand is None:
        hits = [x for x in (t.find('"format"'), t.find('"clips"'), t.find('"keys"')) if x >= 0]
        if not hits:
            raise MotionError("回答里没有找到写作格式的 JSON（应包含 \"clips\" 或 \"keys\"）")
        i = min(hits)
        j = t.rfind("{", 0, i)
        cand = t[j:] if j >= 0 else t[i:]
        k = cand.rfind("}")
        cand = cand[: k + 1] if k > 0 else cand
    try:
        json.loads(cand)
    except json.JSONDecodeError as e:
        raise MotionError(_json_diag(cand, e)) from None
    raise MotionError("找到了 JSON，但顶层不是带 clips 或 keys 的对象")


def is_native(doc) -> bool:
    """原生路径：{time, keys:[{t, az, …}]}（处理结果旁 .json 里的那种），不是写作格式。"""
    keys0 = doc.get("keys") if isinstance(doc, dict) else None
    return (doc.get("format") != FORMAT and "clips" not in doc and isinstance(keys0, list) and bool(keys0)
            and all(isinstance(k, dict) and "t" in k and "at" not in k for k in keys0))


def _clips_or_single(doc: dict) -> list:
    return doc["clips"] if isinstance(doc.get("clips"), list) else [doc]


def _is_doc(d) -> bool:
    """整份写作格式：带 clips，或只有一段时顶层带 keys（不带 match，免得把某一段当成整份）。"""
    return isinstance(d, dict) and ("clips" in d or ("keys" in d and "match" not in d))


def _near(k: str, known: set) -> str | None:
    import difflib

    m = difflib.get_close_matches(str(k).lower(), sorted(known), n=1, cutoff=0.75)
    return m[0] if m else None


def _norm_word(v) -> str:
    return str(v).strip().lower().replace("_", "-").replace(" ", "")


def _time_strict(at, info: dict | None) -> tuple[float | None, str | None]:
    """严格的时间：(秒, 错误)。没有音频信息时只检查写法。"""
    if at is None:
        return None, "缺少 at（时间）"
    if isinstance(at, bool):
        return None, f"时间应是秒数或 start / end / 40% / onset:2 这类写法，收到 {at!r}"
    dur = float(info["duration"]) if info else None
    ph = (info or {}).get("phrases") or []
    if isinstance(at, (int, float)):
        t = float(at)
        if not math.isfinite(t):
            return None, f"时间应是有限的秒数，收到 {at!r}"
    else:
        s = str(at).strip().lower().replace(" ", "")
        m = re.fullmatch(r"(\d+(?:\.\d+)?)%", s)
        m2 = re.fullmatch(r"(start|end|onset:(\d+)|offset:(\d+))([+-]\d+(?:\.\d+)?)?", s)
        if m:
            p = float(m.group(1))
            if p > 100:
                return None, f"百分比超过 100%：{at!r}"
            t = None if dur is None else dur * p / 100
        elif m2:
            base, on, off, d = m2.group(1), m2.group(2), m2.group(3), m2.group(4)
            if base == "start":
                t = 0.0
            elif base == "end":
                t = dur
            else:
                idx = int(on or off)
                if info is not None:
                    if not ph:
                        return None, f"{info.get('file', '音频')} 没检测到短句，不能用 {at!r}；请改用秒数或百分比"
                    if idx < 1 or idx > len(ph):
                        return None, f"{info.get('file', '音频')} 只有 {len(ph)} 个短句，没有第 {idx} 个（{at!r}）"
                    t = ph[idx - 1][0 if on else 1]
                else:
                    t = None
            if t is not None and d:
                t += float(d)
        else:
            try:
                t = float(s.rstrip("s秒"))
            except ValueError:
                return None, f"看不懂的时间 {at!r}（可用：秒数、40%、start、end、onset:2、offset:2，可加 ±秒，如 onset:2-0.3）"
    if t is not None and dur is not None and (t < -0.01 or t > dur + 0.01):
        return None, f"时间 {t:.2f} s 超出这段音频的 0–{dur:.2f} s（{at!r}）"
    return t, None


def validate_doc(doc, info_for=None, field: dict | None = None) -> dict:
    """导入前的完整校验。info_for(i, clip) → 这一段对应的音频信息（{file, duration, phrases}）或 None。
    返回 {"errors": [{loc, msg}], "warnings": [...], "ignored": [...]}；errors 非空就整份不导入。"""
    E, W, I0 = [], [], []
    err = lambda loc, msg: E.append({"loc": loc.lstrip(".") or "（顶层）", "msg": msg})   # noqa: E731
    if not isinstance(doc, dict):
        return {"errors": [{"loc": "（顶层）", "msg": "顶层应是 JSON 对象 {…}"}], "warnings": [], "ignored": []}
    for k in doc:
        if k not in KNOWN_TOP:
            n = _near(k, KNOWN_TOP)
            (err(k, f"不认识的字段 {k!r}，是不是 {n!r}？") if n else I0.append(k))
    if doc.get("format") not in (None, FORMAT):
        err("format", f"应为 {FORMAT!r}，收到 {doc.get('format')!r}")
    if doc.get("version") not in (None, 1, 2):
        err("version", f"应为 1 或 2，收到 {doc.get('version')!r}")
    lis = doc.get("listener")
    pose = "upright"
    if lis is not None:
        if not isinstance(lis, dict):
            err("listener", "应是对象，如 {\"pose\": \"upright\"}")
        else:
            for k in lis:
                if k != "pose":
                    n = _near(k, {"pose"})
                    (err(f"listener.{k}", f"不认识的字段 {k!r}，是不是 'pose'？") if n else I0.append(f"listener.{k}"))
            pose = str(lis.get("pose", "upright")).strip().lower()
            if pose not in POSES:
                err("listener.pose", f"不认识的姿势 {lis.get('pose')!r}（可用：{'、'.join(POSES)}）")
    if doc.get("frame") is not None and str(doc["frame"]).strip().lower() not in ("world", "head"):
        err("frame", f"应为 world 或 head，收到 {doc['frame']!r}")
    clips = doc.get("clips")
    if clips is None:
        if not isinstance(doc.get("keys"), list):
            err("clips", "缺少 clips（每段一句的列表）")
            return {"errors": E, "warnings": W, "ignored": I0}
        clips = [{"match": "*", "keys": doc.get("keys"), "sway": doc.get("sway")}]
        base = ""
    else:
        base = "clips"
        if not isinstance(clips, list) or not clips:
            err("clips", "应是非空列表")
            return {"errors": E, "warnings": W, "ignored": I0}
    seen = {}
    for i, c in enumerate(clips):
        L = f"{base}[{i}]" if base else ""
        if not isinstance(c, dict):
            err(L, "每一段应是对象 {…}")
            continue
        for k in c:
            if k not in KNOWN_CLIP:
                n = _near(k, KNOWN_CLIP)
                (err(f"{L}.{k}", f"不认识的字段 {k!r}，是不是 {n!r}？") if n else I0.append(f"{L}.{k}"))
        m = c.get("match")
        if base and len(clips) > 1 and (m is None or not str(m).strip()):
            err(f"{L}.match", "缺少 match（文件名里的编号，如 K1）")
        elif m is not None:
            key = str(m).strip().lower()
            if key in seen:
                err(f"{L}.match", f"和 clips[{seen[key]}] 的 match 相同（{m!r}）；每段的 match 要不同")
            seen.setdefault(key, i)
        for k in ("text", "label"):
            if k in c and not isinstance(c[k], str):
                err(f"{L}.{k}", "应是文字")
        if "gap" in c and "start" in c:
            err(f"{L}", "gap 和 start 只能写一个")
        for k, lo, hi in (("gap", 0, 60), ("start", 0, 36000), ("room", 0, 1), ("dist_atten", 0, 1), ("gain", -18, 18)):
            if k in c:
                v = c[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    err(f"{L}.{k}", f"应是数字，收到 {v!r}")
                elif not (lo <= v <= hi):
                    err(f"{L}.{k}", f"应在 {lo}–{hi} 之间，收到 {v!r}")
        info = info_for(i, c) if info_for else None
        keys = c.get("keys")
        if not isinstance(keys, list) or not keys:
            err(f"{L}.keys", "缺少 keys（关键帧列表），至少要有一帧")
            keys = []
        prev = None
        for j, k in enumerate(keys):
            K = f"{L}.keys[{j}]"
            if not isinstance(k, dict):
                err(K, "每个关键帧应是对象 {…}")
                continue
            for f in k:
                if f not in KNOWN_KEY:
                    n = _near(f, KNOWN_KEY)
                    (err(f"{K}.{f}", f"不认识的字段 {f!r}，是不是 {n!r}？") if n else I0.append(f"{K}.{f}"))
            t, e = _time_strict(k.get("at", k.get("t")), info)
            if e:
                err(f"{K}.at", e)
            elif t is not None and prev is not None:
                if t < prev[0] - 1e-3:
                    err(f"{K}.at", f"时间倒序：这一帧在 {t:.2f} s（{k.get('at')!r}），比上一帧的 {prev[0]:.2f} s（{prev[1]!r}）早；关键帧要按时间先后写")
                elif abs(t - prev[0]) < 1e-3:
                    err(f"{K}.at", f"和上一帧同一时刻 {t:.2f} s（{k.get('at')!r} 与 {prev[1]!r}）")
            if t is not None:
                prev = (t, k.get("at", k.get("t")))
            for f, table, what in (("where", WHERE, "方位"), ("height", HEIGHT, "高度"), ("dist", DIST, "距离")):
                if f in k:
                    v = k[f]
                    if isinstance(v, bool):
                        err(f"{K}.{f}", f"{what}应是词语或数字，收到 {v!r}")
                    elif isinstance(v, (int, float)):
                        if f == "where":
                            err(f"{K}.where", "where 只能写方位词；数字角度请写在 az 里")
                        elif f == "dist" and not (0 < v <= 5):
                            err(f"{K}.dist", f"距离应在 0–5 m 之间，收到 {v!r}")
                    elif _norm_word(v) not in table:
                        try:
                            float(_norm_word(v).rstrip("m°度"))
                            if f == "where":
                                raise ValueError
                        except ValueError:
                            ws = [w for w in table if re.match(r"^[a-z-]+$", w)]
                            n = _near(_norm_word(v), set(ws))
                            err(f"{K}.{f}", f"不认识的{what} {v!r}" + (f"，是不是 {n!r}？" if n else "") + f"（可用：{'、'.join(ws)}{'' if f == 'where' else '，或数字'}）")
            for f in ("az", "el"):
                if f in k and (isinstance(k[f], bool) or not isinstance(k[f], (int, float))):
                    err(f"{K}.{f}", f"应是数字（度），收到 {k[f]!r}")
            if isinstance(k.get("el"), (int, float)) and not isinstance(k.get("el"), bool) and not (-90 <= k["el"] <= 90):
                err(f"{K}.el", f"仰角应在 −90…90° 之间，收到 {k['el']!r}")
            if "ease" in k and str(k["ease"]).strip().lower() not in EASE:
                n = _near(str(k["ease"]).strip().lower(), set(EASE))
                err(f"{K}.ease", f"不认识的过渡 {k['ease']!r}" + (f"，是不是 {n!r}？" if n else "") + "（可用：ease、linear、in、out、hold）")
            if "via" in k and str(k["via"]).strip().lower() not in VIA:
                n = _near(str(k["via"]).strip().lower(), set(VIA))
                err(f"{K}.via", f"不认识的 via {k['via']!r}" + (f"，是不是 {n!r}？" if n else "") + "（可用：front、behind、left、right、shortest、overhead）")
        sw = c.get("sway")
        if sw is not None:
            if not isinstance(sw, dict):
                err(f"{L}.sway", "应是对象，如 {\"deg\": 5, \"period\": 2.5}")
            else:
                for f in sw:
                    if f not in KNOWN_SWAY:
                        n = _near(f, KNOWN_SWAY)
                        (err(f"{L}.sway.{f}", f"不认识的字段 {f!r}，是不是 {n!r}？") if n else I0.append(f"{L}.sway.{f}"))
                for f in ("deg", "period", "dist_cm"):
                    if f in sw and (isinstance(sw[f], bool) or not isinstance(sw[f], (int, float))):
                        err(f"{L}.sway.{f}", f"应是数字，收到 {sw[f]!r}")
                ts = {}
                for f in ("from", "to"):
                    if f in sw:
                        t, e = _time_strict(sw[f], info)
                        if e:
                            err(f"{L}.sway.{f}", e)
                        ts[f] = t
                if ts.get("from") is not None and ts.get("to") is not None and ts["to"] <= ts["from"]:
                    err(f"{L}.sway", f"to（{ts['to']:.2f} s）应晚于 from（{ts['from']:.2f} s）")
        if info is None and base and info_for is not None:
            W.append(f"{L}（{m}）没有对上音频：会留一个空位；短句锚点和时长等对上音频后再检查")
    if not E and info_for is not None:   # 没有格式错误时实际编译一遍：库范围等只作提示
        for i, c in enumerate(clips):
            info = info_for(i, c)
            if info is None:
                continue
            try:
                _, w = compile_clip(c.get("keys"), info, pose, str(doc.get("frame") or ("world" if pose != "upright" else "head")).lower(),
                                    field, c.get("sway"), str(c.get("label") or ""))
                W += [f"{(base + f'[{i}]') if base else '（单段）'}（{c.get('match')}）：{x}" for x in w]
            except MotionError as e:
                err(f"{base}[{i}]" if base else "（单段）", str(e))
    return {"errors": E, "warnings": W, "ignored": [x.lstrip(".") for x in I0]}


def feedback_for_ai(check: dict) -> str:
    """出错后发给 AI 的修改说明：位置、写了什么、允许的值；只改这些地方，输出完整 JSON。"""
    L = ["你上一次给的写作格式 JSON 在导入时没有通过检查，问题如下（位置按 JSON 路径写，clips[0] 是第 1 段，keys[0] 是第 1 帧）：", ""]
    for n, e in enumerate(check.get("errors") or [], 1):
        L.append(f"{n}. {e['loc']}：{e['msg']}")
    if check.get("ignored"):
        L += ["", "另外这些字段格式里没有，导入时会忽略（可以删掉）：" + "、".join(check["ignored"])]
    L += ["", "请只修改上面列出的地方，其余内容（包括每段的 match、text、gap 和其他关键帧）保持不变，"
          "输出修改后的完整 JSON，放在一个 ```json 代码块里，不要省略任何一段。"]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# 给 AI 的说明 与 JSON Schema
# --------------------------------------------------------------------------- #
EXAMPLE = {
    "format": FORMAT, "version": 2,
    "title": "趴桌睡着：走近 → 贴耳 → 离开",
    "listener": {"pose": "face_down"},
    "clips": [
        {"match": "L1", "label": "走近", "text": "……还没睡着吗？", "keys": [
            {"at": "start", "where": "behind", "height": "above", "dist": "far"},
            {"at": "end", "where": "left-behind", "height": "above", "dist": "arm", "ease": "out"}]},
        {"match": "L4", "label": "贴耳", "text": "晚安。", "gap": 1.5, "room": 0.3, "keys": [
            {"at": "start", "where": "right-ear", "height": "above", "dist": "ear"},
            {"at": "end", "where": "right-ear", "height": "above", "dist": "ear"}],
         "sway": {"deg": 6, "period": 2.5}},
    ],
}


def brief(infos: list[dict], field: dict | None) -> str:
    L = [
        "# Whisper Pipeline 运动路径 · 给 AI 的写作说明",
        "",
        "请根据下面的「我的场景」和「音频信息」，写一个 JSON 文档（只输出 JSON，不要解释），格式为 "
        f"`{FORMAT}` 版本 2。工具会把它编译成双耳空间化的运动路径，并按片段顺序建成剧本（一段 = 一句）。",
        "",
        "## 结构",
        "- 顶层：`format`、`version`、`title`、`listener.pose`（`upright` 坐着/站着，`face_down` 趴在桌上）、`clips`。",
        "- `clips`：每个元素对应一句或一组音频，`match` 填文件名里的编号（如 `L4` 会匹配 `L4_b1`、`L4_b2`），"
        "`label` 是简短说明，`keys` 是关键帧，可选 `sway`（轻微左右晃动：`deg` 幅度、`period` 周期秒、可选 `from`/`to`；按人轻轻晃的范围：周期不短于 2 秒、幅度不超过 15°、最快约 20°/s，超出会被夹到上限）。",
        "- 每段还可以写（都可选）：`text` 台词；`gap` 距上一句说完的空闲秒数（留给走动、俯身），或 `start` 在整段里的开始秒数（二选一，"
        "不写就是 0.8 秒）；`room` 空间量 0–1；`dist_atten` 远近音量差 0–1；`gain` 这一句的增益 dB。不要写「与上一句重叠」。",
        "- `gap` 要留够两句之间的走动：约 0.8 秒 + 上一句结尾到这一句开头声源要移动的距离 ÷ 0.5 m/s"
        "（例如从左前方一臂远换到右前方近处约 0.9 m → 约 2.5 秒；原地不动就是 0.8 秒）。场景里写了具体秒数就照写。",
        "- 关键帧字段（没写的沿用上一帧）：",
        "  - `at` 时间：秒数、`\"40%\"`、`\"start\"`、`\"end\"`、`\"onset:2\"`（第 2 个短句开头）、`\"offset:2\"`（第 2 个短句结尾），"
        "可加偏移如 `\"onset:2-0.3\"`。",
        "    短句锚点（onset / offset）只对**这一个音频**成立：同一句的其他版本断句可能不同。同一段里不要让百分比和短句锚点在相邻的帧上交替"
        "（换个版本就可能时间倒序）；拿不准就用百分比。",
        "  - `where` 方位：front、right-front、right、right-behind、behind、left-behind、left、left-front、"
        "right-ear、left-ear（耳边：方位 ±90°，这一帧没写的高度、距离按平视、贴耳）；也可写数字 `az`（度，正 = 右，0 = 正前）。",
        "  - `height` 高度：overhead(+80°)、above(+40°)、level(0)、below(−35°)；也可写数字 `el`。",
        "  - `dist` 距离：ear 0.25 m、close 0.4 m、near 0.6 m、arm 0.9 m、far 1.5 m；也可写米数。",
        "  - `ease` 到下一帧的过渡：ease 缓入缓出、linear 匀速、in 渐快、out 渐慢、hold 停住到下一帧。",
        "  - `via` 到这一帧时从哪边绕：front、behind、left、right（默认最短路线）；`overhead` = 从头顶正上方越过"
        "（例如左耳 → 右耳经过头顶、前 → 后经过头顶；只在仰角能到 90° 的库里有效，按头部方向）。",
        "- 方位和高度按**现实中相对听者身体**来写；听者趴着时（face_down）工具会自动换算成头部方向，"
        "例如现实里的「上方」听起来在后脑方向。",
        "- 一句话内声源移动要自然：人走动约 0.5–1 m/s，俯身贴近用 1–2 秒，贴耳时只做小幅晃动。",
        "",
        "## 例子",
        "```json",
        json.dumps(EXAMPLE, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 当前 HRTF 库",
    ]
    if field:
        ds = field.get("dists") or []
        L.append(f"- {field.get('label', '')}：距离 {ds[0]:g}–{ds[-1]:g} m" if ds else f"- {field.get('label', '')}：距离固定")
        if field.get("has_el"):
            er = field.get("el_range") or [0, 0]
            md = field.get("el_min_dist")
            L.append(f"- 仰角 {er[0]:g}…{er[1]:g}°" + (f"；{md:g} m 以内只有水平面数据" if md and ds and md > ds[0] else ""))
        else:
            L.append("- 没有仰角数据（height 会按 0° 处理）")
    else:
        L.append("- （未选）")
    L += ["", "## 音频信息（文件名、时长、检测到的短句起止，单位秒）"]
    if infos:
        for i in infos:
            if i.get("missing"):   # 剧本里这一句的音频找不到（改名、搬走了）
                L.append(f"- `{i['file']}`（{i.get('match') or ''}）：音频找不到，不知道时长和断句；这一句的时间只用 `start`、`end` 和百分比")
                continue
            ph = "，".join(f"{n}: {a:.2f}–{b:.2f}" for n, (a, b) in enumerate(i.get("phrases") or [], 1)) or "未检测到"
            L.append(f"- `{i['file']}`：{i['duration']:.2f} s；短句 {ph}")
    else:
        L.append("- （还没有音频：时长和断句都不知道。时间**只用** `start`、`end` 和百分比，不要写 onset / offset 或秒数；"
                 "有了音频后可以在工具里再生成一份带断句的说明，让 AI 把时间改准。）")
    L += ["", "## 我的场景", "（在这里用自己的话描述：谁、从哪里来、每句话时在哪、怎么动、最后去哪。）", ""]
    return "\n".join(L)


def has_motion(doc: dict) -> bool:
    """剧本里写过走位没有：有一段不止一个关键帧、有晃动，或位置不是默认的（右侧 90°、水平、默认距离）。"""
    for c in doc.get("clips") or []:
        ks = c.get("keys") or []
        if len(ks) > 1 or c.get("sway"):
            return True
        if ks and (abs(float(ks[0].get("az", 90)) - 90) > 0.5 or abs(float(ks[0].get("el") or 0)) > 0.5 or ks[0].get("dist") is not None):
            return True
    return False


def brief_edit(infos: list[dict], field: dict | None, doc: dict, notes: list[str] | None = None) -> str:
    """「复制给 AI」（修改已有剧本）：写作说明 + 每句音频的时长与断句 + 当前剧本（写作格式）。
    剧本还没写过走位时（都在默认位置不动），最后一节是「我的场景」；已经有走位了才是「我想改的地方」，开头那句跟着换。"""
    moved = has_motion(doc)
    head = brief(infos, field).rpartition("## 我的场景")[0].rstrip()
    if moved:
        head = head.replace("请根据下面的「我的场景」和「音频信息」，写一个 JSON 文档",
                            "请按最后「我想改的地方」修改下面的「当前剧本」（参考「音频信息」），输出修改后的 JSON 文档", 1)
    else:
        head = head.replace("请根据下面的「我的场景」和「音频信息」，写一个 JSON 文档",
                            "请根据最后「我的场景」和「音频信息」，在下面的「当前剧本」上写好每一段的走位，输出 JSON 文档", 1)
    L = [head, "", "## 当前剧本（请在这份上修改）",
         "下面是剧本现在的样子，**以这一份为准**：它可能和你在这个对话里之前写过的不同（我在工具里改过、或别的 AI 写的），"
         "不要沿用之前的版本。修改时：",
         "- 每段的 `match` 保持不变——工具按它找到对应的句子并逐项对照；",
         "- 要加一句，就加一段新的 clip，`match` 写新音频文件名里的编号；",
         "- 去掉某段只会在导入时列出来，不会自动删除那一句；",
         "- **不要改 `text`（台词）**，除非我在下面明确说要改；台词是我自己的，保持原文（包括语言）；",
         "- 只改需要改的地方，输出修改后的**完整** JSON（一个 ```json 代码块，不要省略任何一段）。",
         "", "```json", json.dumps(doc, ensure_ascii=False, indent=2), "```"]
    if notes:
        L += ["", "（导出时的说明：" + "；".join(notes) + "）"]
    if moved:
        L += ["", "## 我想改的地方", "（在这里用自己的话写要怎么改。）", ""]
    else:
        L += ["", "## 我的场景", "（在这里用自己的话描述：谁、从哪里来、每句话时在哪、怎么动、最后去哪。）", ""]
    return "\n".join(L)


def schema() -> dict:
    words = lambda d: sorted(k for k in d if re.match(r"^[a-z-]+$", k))  # noqa: E731
    num_or = lambda ws: {"oneOf": [{"type": "number"}, {"type": "string", "enum": ws}]}  # noqa: E731
    key = {
        "type": "object",
        "required": ["at"],
        "properties": {
            "at": {"oneOf": [{"type": "number"}, {"type": "string", "pattern": r"^((start|end|onset:\d+|offset:\d+)([+-]\d+(\.\d+)?)?|\d+(\.\d+)?%)$"}]},
            "where": {"type": "string", "enum": words(WHERE)},
            "az": {"type": "number"}, "el": {"type": "number"},
            "height": num_or(words(HEIGHT)),
            "dist": num_or(words(DIST)),
            "ease": {"type": "string", "enum": ["ease", "linear", "in", "out", "hold"]},
            "via": {"type": "string", "enum": ["front", "behind", "left", "right", "shortest", "overhead"]},
        },
        "additionalProperties": False,
    }
    sway = {"type": "object", "properties": {"deg": {"type": "number", "maximum": 15}, "period": {"type": "number", "minimum": 2}, "dist_cm": {"type": "number"},
                                             "from": {}, "to": {}}, "additionalProperties": False}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Whisper Pipeline motion v2",
        "type": "object",
        "required": ["format", "version"],
        "properties": {
            "format": {"const": FORMAT}, "version": {"enum": [1, 2]}, "title": {"type": "string"},
            "listener": {"type": "object", "properties": {"pose": {"type": "string", "enum": list(POSES)}}},
            "frame": {"type": "string", "enum": ["world", "head"]},
            "keys": {"type": "array", "items": key, "minItems": 1}, "sway": sway,
            "clips": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["keys"], "properties": {
                "match": {"type": "string"}, "label": {"type": "string"},
                "keys": {"type": "array", "items": key, "minItems": 1}, "sway": sway,
                "text": {"type": "string"}, "gap": {"type": "number", "minimum": 0}, "start": {"type": "number", "minimum": 0},
                "room": {"type": "number", "minimum": 0, "maximum": 1}, "dist_atten": {"type": "number", "minimum": 0, "maximum": 1},
                "gain": {"type": "number", "minimum": -18, "maximum": 18}}}},
        },
    }


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #
def _field_desc(d: str | None) -> dict | None:
    if not d:
        return None
    from engine import spatial as sp

    return sp.Field.load(d).describe()


def _files(items: list[str]) -> list[str]:
    out = []
    for it in items:
        out += sorted(glob.glob(it)) if any(c in it for c in "*?") else [it]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="运动路径写作格式")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("doc")
    c.add_argument("audio", nargs="*")
    c.add_argument("--field", default=None)
    c.add_argument("-o", "--out", default=None, help="把每个文件的路径写成 <输出目录>/<文件名>.path.json")
    b = sub.add_parser("brief")
    b.add_argument("audio", nargs="*")
    b.add_argument("--field", default=None)
    sub.add_parser("schema")
    a = ap.parse_args(argv)
    if a.cmd == "schema":
        print(json.dumps(schema(), ensure_ascii=False, indent=2))
        return 0
    field = _field_desc(a.field)
    infos = [audio_info(f) for f in _files(a.audio)]
    if a.cmd == "brief":
        print(brief(infos, field))
        return 0
    r = compile_doc(parse_text(Path(a.doc).read_text(encoding="utf-8")), infos, field)
    for x in r["results"]:
        print(f"{x['file'] or '(无音频)'} ← {x['clip']}：{len(x['path']['keys'])} 帧", file=sys.stderr)
        for w in x["warnings"]:
            print(f"   提示：{w}", file=sys.stderr)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"{Path(x['file']).stem or 'path'}.path.json").write_text(
                json.dumps(x["path"], ensure_ascii=False, indent=2), encoding="utf-8")
    for f in r["unmatched"]:
        print(f"{f}：没有匹配的片段", file=sys.stderr)
    if not a.out:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
