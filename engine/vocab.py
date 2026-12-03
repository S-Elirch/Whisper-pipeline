#!/usr/bin/env python3
r"""
vocab.py — 词表动作：「在哪」+「怎么动」+「快慢」→ 写作格式的一段（clip）或静止位置。

简易模式的按钮和 Agent（MCP）的词表层工具都用这里，一套实现：
  在哪   方向（正前 右前 右 右后 身后 左后 左 左前；快捷：右耳边 / 左耳边）、高度（下方 平视 上方 头顶）、
         距离（贴耳 很近 近 一臂 远）；也接受写作格式里的同义词和数字（度 / 米）
  怎么动 不动 / 轻轻晃 / 靠近再离开 / 绕圈 / 走到（要给目标 to）/ 越过头顶（默认到对侧）/ 螺旋远去
  快慢   慢 / 正常 / 快：单程的动作 = 铺满整段 / 约 60% / 约 1 秒（往返约 2 秒）；重复的动作 = 圈数或晃动周期
动态的动作生成写作格式的一段（按百分比写时间），由 motion.compile_clip 按每个音频编译；换音频时照样重新编译。

  uv run python engine\vocab.py demo        # 打印几个例子生成的写作格式
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import sys

if __package__ in (None, ""):   # 直接运行（python engine\vocab.py）时，把项目根目录加进 import 路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import motion as mo

DIRS = ["正前", "右前", "右", "右后", "身后", "左后", "左", "左前"]          # 每 45°，正 = 右
# 词 → 数只有一份：取自写作格式（motion.py 的 WHERE / HEIGHT / DIST），这里只决定界面上列哪些词、按什么顺序
DIR_AZ = {w: mo.WHERE[w] for w in DIRS}
HEIGHTS = {w: mo.HEIGHT[w] for w in ("下方", "平视", "上方", "头顶")}
DISTS = {w: mo.DIST[w] for w in ("贴耳", "很近", "近", "一臂", "远")}
# 快捷位置「耳边」= 右或左 · 平视 · 贴耳；写作格式的 right-ear / 右耳 等（motion.EAR_WORDS）是同一个意思，见 quick_name()
QUICK = {"右耳边": {"where": "右", "height": "平视", "dist": "贴耳"}, "左耳边": {"where": "左", "height": "平视", "dist": "贴耳"}}
ACTIONS = ["不动", "轻轻晃", "靠近再离开", "绕圈", "走到", "越过头顶", "螺旋远去"]
STUDIO_ACTIONS = ["耳间来回", "贴耳换边"]          # 只在 Studio 的预设下拉里出现（Agent 也能用）；生成同样在这里
ALL_ACTIONS = ACTIONS + STUDIO_ACTIONS
COUNTED = {"绕圈": "圈", "螺旋远去": "圈", "耳间来回": "次", "贴耳换边": "次"}   # 「次数」能和快慢互相换算的动作（慢 / 正常 / 快 = 1 / 2 / 3）
TIMES_MAX = 16
DIRS_ROT = {"顺时针": 1, "逆时针": -1, "cw": 1, "ccw": -1}   # 绕圈 / 螺旋的方向（俯视；正前 → 右 为顺时针）
VIAS = {"前方": "front", "后方": "back", "front": "front", "back": "back"}
ACTION_ALIAS = {"静止": "不动", "static": "不动", "still": "不动", "晃": "轻轻晃", "sway": "轻轻晃", "靠近再远离": "靠近再离开", "靠近": "靠近再离开",
                "approach": "靠近再离开", "绕一圈": "绕圈", "绕头": "绕圈", "绕着转": "绕圈", "circle": "绕圈", "orbit": "绕圈",
                "走到…": "走到", "移到": "走到", "move": "走到", "move_to": "走到", "越过": "越过头顶", "overhead": "越过头顶",
                "螺旋": "螺旋远去", "spiral": "螺旋远去", "左右来回": "耳间来回", "左右耳来回": "耳间来回", "swing": "耳间来回",
                "换边": "贴耳换边", "ear_to_ear": "贴耳换边"}
SPEEDS = ["慢", "正常", "快"]
SPEED_ALIAS = {"slow": "慢", "normal": "正常", "中": "正常", "fast": "快"}
SPEED_X = {"慢": 0.0, "正常": 0.5, "快": 1.0}       # 快慢也可以写 0–1 的数（0 = 慢，0.5 = 正常，1 = 快），中间连续
ONE_WAY_PCT = {"慢": 100.0, "正常": 60.0}       # 单程：铺满 / 约 60%；快 = 约 1 秒
FAST_SEC = 1.0
NEAR_FAR_MIN = 0.6   # 「靠近再离开」的起点至少这么远；写的距离更近时从一臂开始
FAST_MAX_OF_NORMAL = 0.8   # 「快」最多用「正常」的 80% 的时间，保证 慢 > 正常 > 快
TURNS = {"慢": 1, "正常": 2, "快": 3}              # 绕圈、螺旋的圈数
SWAY_PERIOD = {"慢": 3.5, "正常": 2.5, "快": 2.0}  # 轻轻晃的周期（秒）；「快」以前 1.5 s，人轻轻晃没那么快（12-03 用户：按人的动作定），下限见 motion.SWAY_MIN_PERIOD
SWAY_DEG = 6


class VocabError(ValueError):
    pass


def quick_name(v) -> str | None:
    """快捷位置的规范名（右耳边 / 左耳边），不是快捷位置时 None。写作格式的 right-ear、右耳、left-ear、左耳 也算：
    耳边在两层是同一个意思（方位 ±90°，没写的高度、距离按平视、贴耳）；只要方向请写 右 / 左 / 度数。"""
    if v is None or isinstance(v, (int, float)):
        return None
    s = str(v).strip()
    if s in QUICK:
        return s
    n = s.lower().replace("_", "-").replace(" ", "")
    if n in mo.EAR_WORDS:
        return "右耳边" if mo.WHERE[n] > 0 else "左耳边"
    return None


# --------------------------------------------------------------------------- #
# 词 ↔ 数
# --------------------------------------------------------------------------- #
def _close(word: str, table) -> str:
    import difflib
    m = difflib.get_close_matches(word, list(table), n=1, cutoff=0.4)
    return f"（是不是「{m[0]}」？）" if m else ""


def _az(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s in DIR_AZ:
        return float(DIR_AZ[s])
    try:
        return float(mo._word(mo.WHERE, s, "方向"))
    except mo.MotionError:
        raise VocabError(f"不认识的方向「{s}」{_close(s, DIRS)}；可用：{'、'.join(DIRS)}，或度数（正 = 右）") from None


def _el(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s in HEIGHTS:
        return float(HEIGHTS[s])
    try:
        return float(mo._word(mo.HEIGHT, s, "高度"))
    except mo.MotionError:
        raise VocabError(f"不认识的高度「{s}」{_close(s, HEIGHTS)}；可用：{'、'.join(HEIGHTS)}，或度数") from None


def _dist(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s in DISTS:
        return float(DISTS[s])
    try:
        return float(mo._word(mo.DIST, s, "距离"))
    except mo.MotionError:
        raise VocabError(f"不认识的距离「{s}」{_close(s, DISTS)}；可用：{'、'.join(DISTS)}，或米数") from None


NUM_RANGE = {"where": (-720.0, 720.0, "方向", "°"), "height": (-90.0, 90.0, "高度", "°"), "dist": (0.1, 3.0, "距离", " m")}   # 同 set_params 的 pos


def _in_range(k: str, x: float) -> float:
    """词表里写数字时的范围和有限性检查（核查 M5：以前 dist: 100 会存进剧本、渲染时悄悄夹到库的范围）。"""
    lo, hi, name, unit = NUM_RANGE[k]
    if not math.isfinite(x) or not lo <= x <= hi:
        raise VocabError(f"{name}应在 {lo:g}–{hi:g}{unit} 之间，收到 {x!r}")
    return x


def canon(k: str, v):
    """在哪的一项 → 规范写法：同义词（right、后方、一臂远……）换成规范词（右、身后、一臂），
    写成字符串的数字（\"30°\"、\"0.5m\"）换成数字；对不上规范词的存数字。规范词是剧本里的内部 ID（见 docs/术语表.md 附：内部约定）。"""
    if isinstance(v, bool):
        raise VocabError(f"{NUM_RANGE[k][2]}不能是 true / false")
    if isinstance(v, (int, float)):
        _in_range(k, float(v))
        return v
    f, table = {"where": (_az, DIR_AZ), "height": (_el, HEIGHTS), "dist": (_dist, DISTS)}[k]
    x = _in_range(k, f(v))   # 不认识时抛 VocabError
    for w, y in table.items():
        if (abs(wrap(x - y)) < 1e-6) if k == "where" else abs(x - y) < 1e-6:
            return w
    return x


def wrap(a: float) -> float:
    a = ((float(a) + 180.0) % 360.0) - 180.0
    return 180.0 if a == -180.0 else a


def words_for(az: float | None, el: float | None, dist: float | None) -> dict:
    """数字 → 最近的词（简易模式卡片、Agent 读剧本时用）。偏得多时带上数字。"""
    out = {}
    if az is not None:
        a = wrap(az)
        i = int(round(a / 45.0)) % 8
        w = DIRS[i]
        off = wrap(a - DIR_AZ[w])
        out["where"] = w if abs(off) < 8 else f"{w}（{a:.0f}°）"
    if el is not None:
        e = float(el)
        w = min(HEIGHTS, key=lambda k: abs(HEIGHTS[k] - e))
        out["height"] = w if abs(HEIGHTS[w] - e) < 10 else f"{w}（{e:.0f}°）"
    if dist is not None:
        d = float(dist)
        w = min(DISTS, key=lambda k: abs(math.log(DISTS[k] / max(d, 1e-3))))
        out["dist"] = w if abs(DISTS[w] - d) / DISTS[w] < 0.15 else f"{w}（{d:.2f} m）"
    return out


def place_text(p: dict) -> str:
    """词照写；数字（如拖动声源得到的度数、米数）写成「最近的词（数字）」。"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    w = words_for(*[float(p[k]) if num(p.get(k)) else None for k in ("where", "height", "dist")])
    return " · ".join(str(w.get(k) if num(p[k]) else p[k]) for k in ("where", "height", "dist") if p.get(k) is not None)


# --------------------------------------------------------------------------- #
# 规范化
# --------------------------------------------------------------------------- #
def normalize(spec: dict, base: dict | None = None) -> dict:
    """{where, height, dist, action, speed, to} → 规范写法（词或数字）。没写的「在哪」沿用 base（当前位置的词）。
    快捷位置（右耳边 / 左耳边；right-ear、右耳 等同义）可写在 where 或 place 里，会同时设高度和距离（另写的 height / dist 优先）。"""
    if not isinstance(spec, dict):
        raise VocabError("应是对象，如 {\"where\": \"右\", \"dist\": \"贴耳\", \"action\": \"不动\"}")
    known = {"where", "height", "dist", "action", "speed", "to", "place", "dir", "via", "times"}
    extra = [k for k in spec if k not in known]
    if extra:
        raise VocabError(f"不认识的字段 {extra}{_close(extra[0], known)}；可用：{'、'.join(sorted(known))}")
    s = {**(base or {})}
    q = spec.get("place") or (spec.get("where") if quick_name(spec.get("where")) else None)
    if q is not None:
        if quick_name(q) is None:
            raise VocabError(f"不认识的快捷位置「{q}」；可用：{'、'.join(QUICK)}")
        s.update(QUICK[quick_name(q)])
    for k in ("where", "height", "dist"):
        if k in spec and spec[k] is not None and not (k == "where" and quick_name(spec[k])):
            s[k] = spec[k]
    s.setdefault("where", "右")
    s.setdefault("height", "平视")
    s.setdefault("dist", "贴耳")
    for k, f in (("where", _az), ("height", _el), ("dist", _dist)):
        s[k] = canon(k, s[k])   # 校验并换成规范写法
    a = str(spec.get("action", s.get("action") or "不动")).strip()
    a = ACTION_ALIAS.get(a, ACTION_ALIAS.get(a.lower(), a))
    if a not in ALL_ACTIONS:
        raise VocabError(f"不认识的动作「{a}」{_close(a, ALL_ACTIONS)}；可用：{'、'.join(ALL_ACTIONS)}")
    s["action"] = a
    s["speed"] = norm_speed(spec.get("speed", s.get("speed") or "正常"))
    s.pop("times", None)
    if spec.get("times") is not None:   # 次数：在 1–3 之间就换算成快慢（仍是词表动作）；超出就留下 times（之后按自定义路径保存）
        if a not in COUNTED:
            raise VocabError(f"「{a}」没有次数；有次数的动作：{'、'.join(COUNTED)}")
        try:
            n = float(spec["times"])
        except (TypeError, ValueError):
            raise VocabError(f"次数应是数字，收到 {spec['times']!r}") from None
        if not 1 <= n <= TIMES_MAX:
            raise VocabError(f"次数应在 1–{TIMES_MAX} 之间，收到 {n:g}")
        if n <= TURNS["快"]:
            s["speed"] = norm_speed(round((n - 1) / 2, 2))   # 1 / 2 / 3 ↔ 0 / 0.5 / 1，中间连续
        else:
            s["times"] = n
    rot = spec.get("dir", s.get("dir") if a in ("绕圈", "螺旋远去") else None)
    if a in ("绕圈", "螺旋远去") and rot is not None:
        if str(rot).strip().lower() not in DIRS_ROT:
            raise VocabError(f"不认识的方向「{rot}」；可用：顺时针、逆时针")
        s["dir"] = "逆时针" if DIRS_ROT[str(rot).strip().lower()] < 0 else "顺时针"
    else:
        s.pop("dir", None)
    via = spec.get("via", s.get("via") if a == "耳间来回" else None)
    if a == "耳间来回" and via is not None:
        if str(via).strip().lower() not in VIAS:
            raise VocabError(f"不认识的经过方向「{via}」；可用：前方、后方")
        s["via"] = "后方" if VIAS[str(via).strip().lower()] == "back" else "前方"
    else:
        s.pop("via", None)
    to = spec.get("to", s.get("to") if a in ("走到", "越过头顶") else None)
    if a == "走到":
        if not isinstance(to, dict) or not any(to.get(k) is not None for k in ("where", "height", "dist", "place")):
            raise VocabError("「走到」要给目标，如 to: {\"where\": \"左\", \"dist\": \"一臂\"}")
    if to is not None:
        if not isinstance(to, dict):
            raise VocabError("to 应是对象，如 {\"where\": \"左\"}")
        t = {}
        tq = to.get("place") or (to.get("where") if quick_name(to.get("where")) else None)
        if tq is not None:
            if quick_name(tq) is None:
                raise VocabError(f"不认识的快捷位置「{tq}」；可用：{'、'.join(QUICK)}")
            t.update(QUICK[quick_name(tq)])
        for k, f in (("where", _az), ("height", _el), ("dist", _dist)):
            if to.get(k) is not None and not (k == "where" and quick_name(to[k])):
                t[k] = canon(k, to[k])
        s["to"] = t
    else:
        s.pop("to", None)
    return s


def norm_speed(v) -> str | float:
    """快慢 → 词（慢 / 正常 / 快）或 0–1 之间的数（恰好在三档上时写成词）。"""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        x = float(v)
    else:
        t = str(v).strip()
        t = SPEED_ALIAS.get(t.lower(), t)
        if t in SPEEDS:
            return t
        try:
            x = float(t)
        except ValueError:
            raise VocabError(f"不认识的快慢「{v}」；可用：{'、'.join(SPEEDS)}，或 0–1 之间的数（0 = 慢，0.5 = 正常，1 = 快）")
    if not 0.0 <= x <= 1.0:
        raise VocabError(f"快慢的数应在 0–1 之间（0 = 慢，0.5 = 正常，1 = 快），收到 {x}")
    x = round(x, 2)
    for w, sx in SPEED_X.items():
        if abs(x - sx) < 0.005:
            return w
    return x


def speed_x(sp) -> float:
    return SPEED_X[sp] if sp in SPEED_X else float(sp)


def _lerp3(sp, slow: float, normal: float, fast: float) -> float:
    """按快慢在三档之间连续取值。"""
    x = speed_x(sp)
    return slow + (normal - slow) * x / 0.5 if x <= 0.5 else normal + (fast - normal) * (x - 0.5) / 0.5


def turns(sp) -> float:
    return round(_lerp3(sp, TURNS["慢"], TURNS["正常"], TURNS["快"]), 2)


def sway_period(sp) -> float:
    return round(_lerp3(sp, SWAY_PERIOD["慢"], SWAY_PERIOD["正常"], SWAY_PERIOD["快"]), 2)


def count_of(s: dict) -> float:
    """有次数的动作：这次的圈数 / 次数（times 优先，否则按快慢）。"""
    return float(s["times"]) if s.get("times") is not None else turns(s.get("speed", "正常"))


def speed_of_times(n: float):
    """次数 → 快慢（1–3 之内）；超出返回 None。"""
    n = float(n)
    return norm_speed(round((n - 1) / 2, 2)) if 1 <= n <= TURNS["快"] else None


def speed_text(sp) -> str:
    """快慢的说法：三档写词，中间的数写「偏慢 / 偏快（数）」。"""
    if sp in SPEED_X:
        return sp
    x = float(sp)
    return f"{'偏慢' if x < 0.5 else '偏快'}（{x:.2f}）"


# --------------------------------------------------------------------------- #
# 生成
# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{max(0.0, min(100.0, x)):.1f}%"


def _one_way(speed, dur: float, sec: float = FAST_SEC) -> float:
    """单程动作用掉整段的百分比：慢 = 铺满，正常 = 约 60%，快 = 约 sec 秒；中间连续。
    快 不超过 正常 的 FAST_MAX_OF_NORMAL 倍：句子短时 sec 秒换成的百分比会超过 60%，以前「快」反而比「正常」慢（核查 M1）。"""
    fast = min(100.0 * sec / max(dur, 0.1), ONE_WAY_PCT["正常"] * FAST_MAX_OF_NORMAL)
    fast = max(5.0, fast)
    return _lerp3(speed, ONE_WAY_PCT["慢"], ONE_WAY_PCT["正常"], fast)


def build(spec: dict, duration: float | None) -> dict:
    """规范后的 spec → {"static": {az, el, dist}} 或 {"clip": 写作格式的一段}。duration 只用于「快」的百分比
    （没有音频时按 4 秒估）。"""
    s = normalize(spec)
    dur = float(duration or 4.0)
    az, el, d = _az(s["where"]), _el(s["height"]), _dist(s["dist"])
    a, sp = s["action"], s["speed"]
    lab = describe(s)
    if a == "不动":
        return {"static": {"az": wrap(az), "el": el, "dist": d}, "label": lab}
    k0 = {"at": "start", "az": az, "el": el, "dist": d}
    if a == "轻轻晃":
        return {"clip": {"label": lab, "keys": [k0], "sway": {"deg": SWAY_DEG, "period": sway_period(sp)}}, "label": lab}
    if a == "靠近再离开":
        far = d if d >= NEAR_FAR_MIN else DISTS["一臂"]   # 写的距离比「近」更近时从一臂开始，否则就从写的距离开始
        p = _one_way(sp, dur, 2 * FAST_SEC)
        return {"clip": {"label": lab, "keys": [{**k0, "dist": far}, {"at": _pct(p / 2), "dist": DISTS["贴耳"]},
                                                {"at": _pct(p), "dist": far}]}, "label": lab}
    if a == "耳间来回":   # 在两耳之间来回（经前方或后方）；次数 = 来回几次
        n = count_of(s)
        a0 = wrap(az)
        if abs(a0) < 20 or abs(a0) > 160:   # 起点离正前或正后 20° 以内：两耳之间没有可走的距离，按右耳
            a0 = 90.0
        via = "front" if s.get("via", "前方") == "前方" else "behind"
        # 每一帧都写 via：编译器按它选绕行方向。以前只写方位数字，编译时一律走最短路线，
        # 起点不在正左 / 正右时「经前方 / 经后方」不起作用，从身后开始还会完全不动（核查 M2）
        m = max(1, int(round(2 * n)))
        keys = [{"at": _pct(100 * i / m), "az": round(a0 if i % 2 == 0 else -a0, 2), "el": el, "dist": d, "ease": "ease",
                 **({"via": via} if i else {})} for i in range(m + 1)]
        return {"clip": {"label": lab, "keys": keys}, "label": lab}
    if a == "贴耳换边":   # 停在一侧耳边，换边时约 0.35 秒很快地经前方移过去；次数 = 换几次
        n = max(1, int(round(count_of(s))))
        side = 90.0 if wrap(az) >= 0 else -90.0
        ear = min(d, DISTS["很近"])
        keys = []
        for i in range(n + 1):
            sd, t0 = (side if i % 2 == 0 else -side), 100.0 * i / (n + 1)
            keys.append({"at": _pct(t0), "az": sd, "el": el, "dist": ear, "ease": "hold" if i < n else "ease"})
            if i < n:
                t1 = max(t0 + 1.0, 100.0 * (i + 1) / (n + 1) - 100.0 * 0.35 / max(dur, 0.5))
                keys.append({"at": _pct(t1), "az": sd, "el": el, "dist": ear, "ease": "ease"})
        return {"clip": {"label": lab, "keys": keys}, "label": lab}
    if a in ("绕圈", "螺旋远去"):
        n = count_of(s)
        sgn = -1 if s.get("dir") == "逆时针" else 1
        steps = max(1, math.ceil(4 * n - 1e-6))
        keys = []
        for i in range(steps + 1):
            f = i / steps
            k = {"at": _pct(100 * f), "az": round(az + sgn * 360 * n * f, 2), "ease": "linear"}
            if a == "螺旋远去":
                k["dist"] = round(d + (DISTS["远"] - d) * f, 3) if d < DISTS["远"] else d
                k["el"] = round(el + 30 * f, 1)
            keys.append(k)
        keys[0].update({"el": el, "dist": d})
        return {"clip": {"label": lab, "keys": keys}, "label": lab}
    # 单程：走到 / 越过头顶
    t = s.get("to") or {}
    if a == "越过头顶":
        taz = _az(t["where"]) if t.get("where") is not None else wrap(az + 180)
        tel = _el(t["height"]) if t.get("height") is not None else 0.0
    else:
        taz = _az(t["where"]) if t.get("where") is not None else az
        tel = _el(t["height"]) if t.get("height") is not None else el
    td = _dist(t["dist"]) if t.get("dist") is not None else d
    p = _one_way(sp, dur)
    k1 = {"at": _pct(p), "az": taz, "el": tel, "dist": td}
    if a == "越过头顶":
        k1["via"] = "overhead"
    return {"clip": {"label": lab, "keys": [k0, k1]}, "label": lab}


def describe(spec: dict) -> str:
    """规范后的 spec → 一句话（剧本条、历史记录、Agent 读剧本时用）。"""
    s = spec
    here = place_text({k: s.get(k) for k in ("where", "height", "dist")})
    a, sp = s.get("action", "不动"), s.get("speed", "正常")
    if a == "不动":
        return here
    if a in ("走到", "越过头顶"):
        t = s.get("to") or {}
        there = place_text(t) or ("对侧" if a == "越过头顶" else "")
        verb = "越过头顶到" if a == "越过头顶" else "走到"
        return f"{here}，{verb} {there}（{speed_text(sp)}）"
    if a == "靠近再离开":   # 起点按 build 的规则：比「近」更近时从一臂开始。描述把起点写出来（核查 M6）
        far = place_text({"dist": s["dist"]}) if _dist(s.get("dist", "贴耳")) >= NEAR_FAR_MIN else "一臂"
        side = place_text({k: s.get(k) for k in ("where", "height")})
        return f"{side}，{a}（{far} ⇄ 贴耳，{speed_text(sp)}）"
    if a in COUNTED:
        extra = ("，" + s["dir"]) if s.get("dir") == "逆时针" else ("，经后方" if s.get("via") == "后方" else "")
        if s.get("times") is not None:
            return f"{here}，{a}（{s['times']:g} {COUNTED[a]}{extra}）"
        return f"{here}，{a}（{speed_text(sp)}，{count_of(s):g} {COUNTED[a]}{extra}）"
    return f"{here}，{a}（{speed_text(sp)}）"


def spec_from_pos(pos: dict | None) -> dict | None:
    """没有词表记录的静止位置 → 最近的词（用来在简易模式里显示，或作为「沿用当前位置」的基础）。"""
    if not pos:
        return None
    m = pos.get("mode")
    if m in ("R", "L"):
        return {"where": "右" if m == "R" else "左", "height": "平视", "dist": "贴耳", "action": "不动", "speed": "正常"}
    if m == "az":
        w = words_for(pos.get("az") if pos.get("az") is not None else 90, pos.get("el") or 0, pos.get("dist") or 0.25)
        return {**w, "action": "不动", "speed": "正常"}
    return None


def path_summary(pos: dict | None) -> str:
    """任意路径 → 简短描述（起止位置的词 + 帧数）。"""
    if not pos:
        return "（默认位置）"
    if pos.get("mode") != "path":
        s = spec_from_pos(pos)
        return place_text(s) if s else "（未知）"
    ks = sorted(((pos.get("path") or {}).get("keys") or []), key=lambda k: k.get("t", 0))
    if not ks:
        return "（空路径）"
    a, b = ks[0], ks[-1]
    wa = place_text(words_for(a.get("az", 0), a.get("el") or 0, a.get("dist")))
    wb = place_text(words_for(b.get("az", 0), b.get("el") or 0, b.get("dist")))
    return f"动态路径 {len(ks)} 帧：{wa} → {wb}"


def menu() -> dict:
    """词表（给 Agent 的说明和前端的按钮）。"""
    return {"where": DIRS, "quick": list(QUICK), "height": list(HEIGHTS), "dist": list(DISTS), "action": ACTIONS, "studio_action": STUDIO_ACTIONS,
            "speed": SPEEDS, "counted": COUNTED, "times_max": TIMES_MAX,
            "notes": {"快慢": "单程（走到、越过头顶）：慢 = 铺满整段，正常 = 约 60%，快 = 约 1 秒；靠近再离开往返约 2 秒；"
                              "绕圈、螺旋远去：慢 / 正常 / 快 = 1 / 2 / 3 圈；轻轻晃：周期 3.5 / 2.5 / 2 秒。"
                              "也可以写 0–1 的数，在三档之间连续（0 = 慢，0.5 = 正常，1 = 快；如 0.75 绕 2.5 圈）",
                      "越过头顶": "不写 to 时到对侧；要有 90° 仰角数据的库，否则按最短路线并提示",
                      "走到": "必须给 to",
                      "次数": f"绕圈、螺旋远去、耳间来回、贴耳换边可以写 times（1–{TIMES_MAX}）：1–3 换算成快慢；超过 3 按这个次数生成，保存为自定义路径",
                      "dir": "绕圈、螺旋远去的方向：顺时针（默认）/ 逆时针",
                      "via": "耳间来回经过哪边：前方（默认）/ 后方",
                      "耳间来回": "从这一侧耳边到另一侧再回来；贴耳换边：停在一侧，很快地换到另一侧"}}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for sp in ({"where": "右耳边", "action": "不动"}, {"where": "左后", "dist": "一臂", "action": "靠近再离开", "speed": "快"},
                   {"where": "左", "action": "越过头顶"}, {"where": "正前", "dist": "近", "action": "绕圈", "speed": "慢"},
                   {"where": "右", "action": "走到", "to": {"where": "身后", "dist": "一臂"}, "speed": "快"}):
            print(json.dumps(build(sp, 5.0), ensure_ascii=False))
    else:
        print(__doc__)
