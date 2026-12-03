#!/usr/bin/env python3
r"""
script.py — 剧本的数据层：剧本文件夹、配方、更改日志（操作组）、缓存。

一个剧本一个文件夹（默认 data\scripts\<剧本名>\）：
  script.json   剧本当前状态（由日志推出；先写临时文件再替换）
  log.jsonl     只追加的更改日志：一行一个改动 {g, i, p, f?, t?}，同组最后一行带 "end": true；
                撤销写成新的一组（undo_of），日志不删除、不分叉。读到不完整的组整组丢弃。
  recipes\<句子 id>.json   这句的版本：每个版本一份完整解析后的配方（冻结快照）+ 缓存 key
  cache\        WAV 缓存（可随时删，按配方重渲）：<key>.a.npy（+ <key>.json）= 统一响度之后、音量轨道之前；<key>.wav = 成品

配方 = 一句话完整解析后的设置（剧本默认 + 这句的按句设置 + 承接的位置）+ 输入指纹 + 种子 + HRTF 库指纹 + 渲染器版本。
缓存 key = 上述内容的哈希；界面上的版本号只是标识，不参与判断。
依赖：numpy；同目录的 space_chain.py（只用到常量）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # 项目根目录（本文件在 engine\ 里）
SCRIPTS_DIR = ROOT / "data" / "scripts"
FORMAT = "whisper-pipeline/script"
VERSION = 1
RECIPE_FORMAT = 1
# 渲染器版本表：改动会改变声音时递增 space_chain.RENDERER_VERSION，并在这里写明。
RENDERERS = {1: {"changes_sound": True, "note": "第一个带配方的渲染器（剧本版）"},
             2: {"changes_sound": True, "note": "房间声默认改用实测尾声（AIR 办公室），空间量同时缩放尾声长度，近距离自动减少房间声；"
                                                 "修正开房间声后统一响度偏 0.3–0.5 dB"},
             3: {"changes_sound": True, "note": "HRTF 插值改用亚采样互相关对齐（移动时不再有音色跳变和 ITD 跳动，高频不再被抵消、整体略亮）；"
                                                 "距离延迟改为分数延迟（靠近 / 远离速度在约 1 m/s 以内时，高频不再周期性下凹）；查询结果不再受缓存历史影响。"
                                                 "12-02 起（没升版本，用户定）：语音电平低于 −70 dBFS 的输入不做统一响度（以前会被放大几十 dB）；"
                                                 "短于约 0.17 s 的音频能渲染了（以前直接失败）；实录底噪素材短于 0.6 s 时改成按一半长度交叉循环（以前报错或卡住）。"
                                                 "12-03 起：统一响度往上最多补 30 dB，门限附近连续（以前 −69 dBFS 的输入会被补 +49 dB，−55 dBFS 补 35 dB 的现在补 30 dB）；"
                                                 "「按文件原电平叠加」移除，旧配方的 bed_native 一律按相对电平。"
                                                 "正常长度、所需增益在这个输入电平能补的范围以内的音频结果不变（兼容边界见开发说明）"}}
KEEP_VERSIONS = 10        # 每句保留选定版 + 最近 10 个版本的配方快照
KEEP_WAV_PRIORITY = 3     # 缓存清理时，选定版和最近 3 个版本的 WAV 最后才删
CACHE_CAP = 2 * 1024**3   # WAV 缓存总量上限（设置里可改）

# 句子里可以按句设置的项（每项整体覆盖剧本默认）
GROUPS = {
    "pos": ["mode", "az", "dist", "el", "path"],
    "vol": ["vol"],
    "eq": ["eq", "eq_on"],
    "room": ["room", "room_ir"],   # 空间量和房间种类作为一组整体覆盖
    "dist_atten": ["dist_atten"],
    "sbed": ["bed", "bed_db", "room_tone", "bed_native"],
}
GROUP_LABEL = {"pos": "位置与路径", "vol": "音量轨道", "eq": "音色 EQ", "room": "空间量", "dist_atten": "远近音量差", "sbed": "单句底噪"}
# 整个剧本统一（只在默认里）
SCRIPT_KEYS = ["bank", "df_eq", "attack_ms", "release_ms", "level_db", "level_by"]
# 新剧本默认的音色 EQ =「柔和」（和网页 index.html 的 EQ_PRESETS.soft 同一组数，改的时候两边一起改）。12-02 用户定。
EQ_SOFT = ({"type": "highpass", "f": 90, "g": 0, "q": 0.71, "on": True}, {"type": "lowshelf", "f": 200, "g": 1.5, "q": 0.71, "on": True},
           {"type": "bell", "f": 3500, "g": -1.5, "q": 1, "on": True}, {"type": "bell", "f": 7000, "g": -2.5, "q": 2, "on": True},
           {"type": "highshelf", "f": 10000, "g": -1.5, "q": 0.71, "on": True})
DEFAULTS = {
    "mode": "az", "az": 90, "dist": None, "el": None, "path": None,
    "bank": "", "df_eq": 0.0, "attack_ms": 10, "release_ms": 40,
    "bed": "off", "bed_db": 55, "room_tone": None, "bed_native": False,   # 单句底噪：剧本里默认关，由剧本底噪接管
    "level_db": -20, "level_by": "near", "eq": [dict(b) for b in EQ_SOFT], "eq_on": True, "room": 0.0, "room_ir": "air_office", "dist_atten": 0.5, "vol": [],
}
INHERIT = ("once", "follow", "start")   # ③ 加入时取一次（默认）/ ② 始终跟上一句结束位置 / ① 一律用起始位置


class ScriptError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _dump(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(o) -> str:
    return hashlib.sha256(_dump(o).encode("utf-8")).hexdigest()


def _write_atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")   # 每个线程自己的临时文件
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def clean_match(name, limit: int = 40):
    """句子的名字（match）：去掉 < > " 和控制字符、去首尾空白、限长；空了就是 None。
    名字要拿来对文件名，所以 ' 和 & 这类文件名里合法的字符留着，显示时由网页转义（核查 N1）。"""
    m = re.sub(r'[<>"\x00-\x1f\x7f]', "", str(name or "")).strip()[:limit]
    return m or None


def safe_name(name: str, limit: int = 60, empty: str = "剧本") -> str:
    """显示名 → 文件夹 / 文件名：Windows 不允许的字符换成 _；控制字符去掉；CON、NUL 这类保留名后面加 _。
    对以前就合法的名字，结果和以前完全一样（已有剧本的文件夹名不变）。"""
    name = re.sub(r'[\\/:*?"<>|\s]+', "_", re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(name))).strip("._")
    name = name[:limit].rstrip("._") if len(name) > limit else name
    if name.split(".")[0].upper() in _WIN_RESERVED:
        name = name[: limit - 1] + "_"
    return name or empty


_FP: dict = {}


def fingerprint(path: Path) -> dict:
    """输入认定：大小 + 修改时间快速判断，变了才重算内容哈希。"""
    st = path.stat()
    k = (str(path), st.st_size, st.st_mtime_ns)
    if k not in _FP:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _FP[k] = h.hexdigest()
    return {"size": st.st_size, "mtime": st.st_mtime_ns // 1_000_000, "sha": _FP[k]}


_BANKFP: dict = {}


def bank_fingerprint(d: Path) -> str:
    """HRTF 库版本 = 库文件的内容哈希（field.npz / field_info.json，或 az_*.wav）。"""
    files = sorted([*d.glob("field.npz"), *d.glob("field_info.json"), *d.glob("az_*.wav")])
    k = tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    if k not in _BANKFP:
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode())
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
        _BANKFP[k] = h.hexdigest()[:16] if files else ""
    return _BANKFP[k]


def _get(o, path):
    for k in path:
        if not isinstance(o, dict) or k not in o:
            return None, False
        o = o[k]
    return o, True


def _set(o, path, has, val):
    for k in path[:-1]:
        o = o.setdefault(k, {})
    if has:
        o[path[-1]] = copy.deepcopy(val)
    else:
        o.pop(path[-1], None)


_ACTOR = threading.local()


class acting:
    """with acting("agent:claude:3f2a"): 这段时间里（这个线程）提交的修改记成这个客户端做的。"""
    def __init__(self, who: str | None):
        self.who = who or None

    def __enter__(self):
        self.prev = getattr(_ACTOR, "who", None)
        _ACTOR.who = self.who
        return self

    def __exit__(self, *a):
        _ACTOR.who = self.prev


def same_app(a, b) -> bool:
    """两个 Agent 客户端名是不是同一个 AI 应用（agent:<应用名>:<连接编号>）。"""
    pa, pb = str(a or "").split(":"), str(b or "").split(":")
    return len(pa) >= 3 and len(pb) >= 3 and pa[0] == pb[0] == "agent" and pa[1] == pb[1]


_PDESC = {"pos": "位置", "level": "音量", "room": "空间感", "tone": "音色", "bed": "底噪", "defaults": "整段设置",
          "start": "开始时间", "gain_db": "增益", "text": "台词", "file": "音频", "ov": "设置", "selected": "选中的版本"}


def _pdesc(p: list) -> str:
    """路径 → 给人看的说明：['sentences','S003','ov','pos'] → S003 的位置。"""
    p = [str(x) for x in p]
    if p[:1] == ["sentences"] and len(p) >= 2:
        rest = [x for x in p[2:] if x != "ov"]
        return p[1] + ("的" + "/".join(_PDESC.get(x, x) for x in rest) if rest else "（整句）")
    return "剧本的" + "/".join(_PDESC.get(x, x) for x in p)


def apply_ops(state: dict, ops: list, reverse: bool = False) -> None:
    seq = reversed(ops) if reverse else ops
    for op in seq:
        if op.get("info"):
            continue
        if reverse:
            _set(state, op["p"], "f" in op, op.get("f"))
        else:
            _set(state, op["p"], "t" in op, op.get("t"))


def _drop_broken(state: dict) -> None:
    """旧版的 star 对不存在的句子取消加星时，会在日志里建出一条没有 id 的句子（核查 N3）。
    读出来时把这种条目略过（只在内存里，不改日志），已经坏掉的剧本也能打开。"""
    ss = state.get("sentences")
    if isinstance(ss, dict):
        for k in [k for k, v in ss.items() if not isinstance(v, dict) or "id" not in v]:
            del ss[k]


def end_pos(settings: dict) -> dict:
    """一句结束时的位置（给下一句承接）：静止 = 这个位置；动态路径 = 最后一帧。"""
    if settings.get("mode") == "path" and settings.get("path") and settings["path"].get("keys"):
        k = sorted(settings["path"]["keys"], key=lambda k: k.get("t", 0))[-1]
        return {"mode": "az", "az": int(round(((float(k.get("az", 0)) + 180) % 360) - 180)) or 0,
                "el": k.get("el"), "dist": k.get("dist"), "path": None}
    return {g: settings.get(g) for g in GROUPS["pos"]}


def wrap_az(a: float) -> float:
    a = ((float(a) + 180.0) % 360.0) - 180.0
    return 180.0 if a == -180.0 else a


# --------------------------------------------------------------------------- #
# 剧本
# --------------------------------------------------------------------------- #
class Script:
    _locks: dict = {}

    def __init__(self, d: Path):
        self.dir = Path(d)
        self.lock = Script._locks.setdefault(str(self.dir.resolve()), threading.RLock())
        self.groups: list[dict] = []    # [{g, kind, label, of, time, by, ops:[...]}]
        self.state: dict = {}
        self.actor: str | None = None   # 这次修改是谁做的（网页 / 哪个 Agent）：服务在每次修改前设置，写进这一组的 by
        self._load()

    # ---------- 文件 ----------
    @property
    def log_path(self) -> Path:
        return self.dir / "log.jsonl"

    @property
    def json_path(self) -> Path:
        return self.dir / "script.json"

    def _load(self) -> None:
        """按字节读日志，逐行解码：一组的行必须同一个 g、i 从 0 连续、最后一行带 end 才算数。
        写到一半的组（崩溃 / 断电）、坏行、半个汉字都只丢那一组，不影响整个剧本。
        最后一个完整组之后还有东西时记下位置（_tail），下一次写入前先备份原文件、截掉残尾再追加，
        免得新的一组接在半行后面、重开时又被当成坏行丢掉。"""
        groups, cur, exp = [], None, 0
        good_end, size = 0, 0
        if self.log_path.is_file():
            data = self.log_path.read_bytes()
            size = len(data)
            pos = 0
            while pos < size:
                nl = data.find(b"\n", pos)
                if nl < 0:   # 最后一行没有换行：一次写入是整组连换行一起写的，所以这是写到一半的残行
                    cur = None
                    break
                raw, nxt = data[pos:nl], nl + 1
                pos = nxt
                if not raw.strip():
                    continue
                try:
                    r = json.loads(raw.decode("utf-8"))
                    if not isinstance(r, dict) or not isinstance(r.get("g"), int) or not isinstance(r.get("i"), int):
                        raise ValueError("缺 g / i")
                except Exception:
                    cur = None   # 坏行：这一组作废
                    continue
                if r["i"] == 0:   # 新的一组（之前没写完的那组作废）
                    cur = {"g": r["g"], "kind": r.get("kind", "edit"), "label": r.get("label", ""), "of": r.get("of"),
                           "time": r.get("time"), "by": r.get("by"), "ops": [], "done": False}
                    exp = 0
                elif cur is None or r["g"] != cur["g"] or r["i"] != exp:
                    cur = None   # 组号对不上或缺了中间的行：这一组作废
                    continue
                exp += 1
                if "p" in r or r.get("info"):
                    cur["ops"].append({k: r[k] for k in ("p", "f", "t", "info", "sid", "key") if k in r})
                if r.get("end"):
                    cur["done"] = True
                    groups.append(cur)
                    cur = None
                    good_end = nxt
        self.groups = groups   # 没有 end 的半组被丢弃
        self._tail = (good_end, size) if size > good_end else None
        st: dict = {}
        for g in groups:
            apply_ops(st, g["ops"])
        _drop_broken(st)
        if not st.get("format") and self.json_path.is_file():   # 日志里没有新建剧本那一组（空了 / 全坏了），快照却还有内容（核查 20261202e）
            try:
                snap = json.loads(self.json_path.read_text(encoding="utf-8"))
            except Exception:   # noqa: BLE001
                snap = None
            if isinstance(snap, dict) and (snap.get("format") or snap.get("sentences")):
                raise ScriptError(f"剧本「{self.dir.name}」的更改日志是空的或读不出来，但快照 script.json 里还有内容。"
                                  "为了不让新的修改覆盖快照，先不打开它；请先备份这个剧本文件夹")
        self.state = st
        if st and (not self.json_path.is_file() or self._json_stale()):
            self._save_json()

    def _repair_tail(self) -> None:
        """最后一个完整组之后有残尾：先把原日志备份成 log.jsonl.broken-<时间>，再截到最后一个完整组的结尾。"""
        if not getattr(self, "_tail", None):
            return
        good_end, size = self._tail
        try:
            cur = self.log_path.stat().st_size
        except OSError:
            cur = -1
        if cur != size:   # 读完之后文件又变了（另一个进程？）：不动它，宁可不写
            raise ScriptError("剧本的更改日志在读取之后被改动过，请重新打开剧本再试")
        bak = self.log_path.with_name(f"log.jsonl.broken-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(self.log_path, bak)
        with open(self.log_path, "r+b") as f:
            f.truncate(good_end)
            f.flush()
            os.fsync(f.fileno())
        self._tail = None

    def _json_stale(self) -> bool:
        try:
            j = json.loads(self.json_path.read_text(encoding="utf-8"))
            return j.get("_g") != (self.groups[-1]["g"] if self.groups else 0)
        except Exception:
            return True

    def _save_json(self) -> None:
        _write_atomic(self.json_path, json.dumps({**self.state, "_g": self.groups[-1]["g"] if self.groups else 0},
                                                 ensure_ascii=False, indent=1))

    # ---------- 写入一组 ----------
    def _append(self, kind: str, label: str, ops: list, of: int | None = None) -> dict:
        real = [o for o in ops if not o.get("info")]
        if not real and kind == "edit":
            return {}
        g = (self.groups[-1]["g"] + 1) if self.groups else 1
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        by = self.actor or getattr(_ACTOR, "who", None)
        lines = []
        for i, op in enumerate(ops):
            r = {"g": g, "i": i, **op}
            if i == 0:
                r.update({"kind": kind, "label": label, "time": now, **({"of": of} if of else {}), **({"by": by} if by else {})})
            if i == len(ops) - 1:
                r["end"] = True
            lines.append(json.dumps(r, ensure_ascii=False, separators=(",", ":")))
        self.dir.mkdir(parents=True, exist_ok=True)
        self._repair_tail()   # 有写到一半的残尾时，先备份再截掉，新的一组才不会接在半行后面
        with open(self.log_path, "a", encoding="utf-8", newline="\n") as f:   # 一次追加整组
            f.write("\n".join(lines) + "\n")
            f.flush()
            os.fsync(f.fileno())
        grp = {"g": g, "kind": kind, "label": label, "of": of, "time": now, "by": by, "ops": ops, "done": True}
        self.groups.append(grp)
        apply_ops(self.state, ops)
        self._save_json()
        return grp

    def commit(self, label: str, changes: list, info: list | None = None) -> dict:
        """changes：[(路径, 新值)] 或 [(路径, None, False)] 表示删除。from 值从当前状态取。"""
        with self.lock:
            ops, made = [], set()
            for ch in changes:
                path, val = list(ch[0]), ch[1]
                has = ch[2] if len(ch) > 2 else True
                if path[:1] == ["sentences"] and len(path) == 2 and has:
                    made.add(path[1])
                elif path[:1] == ["sentences"] and len(path) > 2 and path[1] not in self.sentences and path[1] not in made:
                    raise ScriptError("没有这一句（%s）" % path[1])   # 不然会凭空建出一条没有 id 的句子，剧本从此打不开（核查 N3）
                if has and path[:1] == ["sentences"]:   # 开始时间不能是负数（用户定：按句子开始时间算，不算裁剪）；网页、MCP、导入都经过这里
                    st_v = val.get("start") if len(path) == 2 and isinstance(val, dict) else (val if path[2:] == ["start"] else None)
                    cur = (self.sentences.get(path[1]) or {}).get("start") if len(path) > 1 else None
                    if st_v is not None and _dump(st_v) != _dump(cur):   # 只查改动的值：以前已经存成负数的，改别的字段照常
                        try:
                            ok = float(st_v) >= 0 and math.isfinite(float(st_v))
                        except (TypeError, ValueError):
                            ok = False
                        if not ok:
                            raise ScriptError(f"开始时间不能是负数或无效的数（{st_v}）")
                old, had = _get(self.state, path)
                if had == has and (not has or _dump(old) == _dump(val)):
                    continue
                op = {"p": path}
                if had:
                    op["f"] = copy.deepcopy(old)
                if has:
                    op["t"] = copy.deepcopy(val)
                ops.append(op)
            if not ops:
                return {}
            return self._append("edit", label, ops + list(info or []))

    # ---------- 撤销 / 重做（按组） ----------
    def stacks(self) -> tuple[list[int], list[int]]:
        done, redo = [], []
        first = self.groups[0]["g"] if self.groups else None   # 「新建剧本」那一步不能撤销（撤掉会把剧本设置、空间库都清空）
        for g in self.groups:
            if g["g"] == first and g["kind"] == "edit":
                continue
            if g["kind"] == "edit":
                done.append(g["g"])
                redo.clear()
            elif g["kind"] == "undo":
                if done and done[-1] == g["of"]:
                    done.pop()
                redo.append(g["of"])
            elif g["kind"] == "redo":
                if redo and redo[-1] == g["of"]:
                    redo.pop()
                done.append(g["of"])
        return done, redo

    def _group(self, n: int) -> dict:
        return next(g for g in self.groups if g["g"] == n)

    def undo(self) -> dict:
        with self.lock:
            done, _ = self.stacks()
            if not done:
                return {}
            src = self._group(done[-1])
            inv = [{"p": o["p"], **({"f": o["t"]} if "t" in o else {}), **({"t": o["f"]} if "f" in o else {})}
                   for o in reversed(src["ops"]) if not o.get("info")]
            return self._append("undo", f"撤销：{src['label']}", inv, of=src["g"])

    def redo(self) -> dict:
        with self.lock:
            _, redo = self.stacks()
            if not redo:
                return {}
            src = self._group(redo[-1])
            ops = [dict(o) for o in src["ops"] if not o.get("info")]
            return self._append("redo", f"重做：{src['label']}", ops, of=src["g"])

    def state_at(self, g: int) -> dict:
        st: dict = {}
        for grp in self.groups:
            if grp["g"] > g:
                break
            apply_ops(st, grp["ops"])
        _drop_broken(st)
        return st

    # ---------- 句子 ----------
    @property
    def sentences(self) -> dict:
        return self.state.get("sentences") or {}

    def ordered(self, st: dict | None = None) -> list[dict]:
        st = st if st is not None else self.state
        return sorted((st.get("sentences") or {}).values(), key=lambda s: (float(s.get("start", 0)), s["id"]))

    def resolve(self, sid: str, st: dict | None = None, _depth: int = 0) -> dict:
        """完整解析后的设置：剧本默认 + 按句设置 + 承接的位置。"""
        st = st if st is not None else self.state
        s = (st.get("sentences") or {})[sid]
        d = {**DEFAULTS, **(st.get("defaults") or {})}
        out = {k: copy.deepcopy(d.get(k)) for k in DEFAULTS}
        ov = s.get("ov") or {}
        if "pos" not in ov:
            mode = st.get("inherit") or "once"
            order = self.ordered(st)
            idx = next((i for i, x in enumerate(order) if x["id"] == sid), 0)
            if idx > 0 and mode == "follow" and _depth < 200:
                out.update(end_pos(self.resolve(order[idx - 1]["id"], st, _depth + 1)))
            elif idx > 0 and mode == "once" and s.get("inherit_pos"):
                out.update(s["inherit_pos"])
        for grp, keys in GROUPS.items():
            if grp in ov:
                for k in keys:
                    out[k] = copy.deepcopy(ov[grp].get(k))
        if out.get("mode") == "az" and out.get("az") is not None:
            out["az"] = wrap_az(out["az"])
        if not out.get("room_ir"):   # 旧剧本（整段或某句的空间量里没有房间种类）= 实测办公室
            out["room_ir"] = DEFAULTS["room_ir"]
        return out

    def recipe(self, sid: str, bank_fp: str, renderer: int, input_fp: dict | None) -> dict:
        s = self.sentences[sid]
        return {"format": RECIPE_FORMAT, "renderer": renderer, "input": {"path": s.get("file"), **(input_fp or {})},
                "settings": self.resolve(sid), "seeds": s.get("seeds") or {"bed": 0, "room": 7}, "bank_fp": bank_fp}

    # ---------- 版本（recipes/<sid>.json） ----------
    def vfile(self, sid: str) -> Path:
        return self.dir / "recipes" / f"{sid}.json"

    def versions(self, sid: str) -> dict:
        f = self.vfile(sid)
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"next_n": 1, "versions": []}
        except Exception:
            return {"next_n": 1, "versions": []}

    def save_versions(self, sid: str, vd: dict) -> None:
        sel = (self.sentences.get(sid) or {}).get("selected")
        vs = sorted(vd["versions"], key=lambda v: v["n"])
        keep = {v["n"] for v in vs[-KEEP_VERSIONS:]} | ({sel} if sel else set())
        vd["versions"] = [v for v in vs if v["n"] in keep]
        _write_atomic(self.vfile(sid), json.dumps(vd, ensure_ascii=False, indent=1))

    def add_version(self, sid: str, recipe: dict, key: str, summary: str, seconds: float) -> dict:
        with self.lock:
            vd = self.versions(sid)
            same = next((v for v in vd["versions"] if v["key"] == key), None)
            if same:   # 同一套设置只留一份
                return same
            n = int(vd.get("next_n") or 1)   # 版本号只增不减，删了也不重用
            v = {"n": n, "key": key, "time": time.strftime("%H:%M:%S"), "date": time.strftime("%Y-%m-%d"),
                 "summary": summary[:200], "recipe": recipe, "seconds": round(seconds, 2), "g": self.groups[-1]["g"] if self.groups else 0}
            vd["next_n"] = n + 1
            vd["versions"].append(v)
            self.save_versions(sid, vd)
            return v

    # ---------- 历史（按句） ----------
    def history(self, sid: str) -> list[dict]:
        out = []
        for g in self.groups:
            hit = [o for o in g["ops"] if (o.get("p") and len(o["p"]) >= 2 and o["p"][0] == "sentences" and o["p"][1] == sid)
                   or (o.get("info") and o.get("sid") == sid) or (o.get("p") and o["p"][:1] == ["defaults"])]
            if hit:
                out.append({"g": g["g"], "label": g["label"], "time": g["time"], "kind": g["kind"],
                            "direct": any(o.get("p") and o["p"][:2] == ["sentences", sid] for o in hit)})
        return out

    def goto(self, g: int, dry: bool = False) -> dict:
        """整个剧本回到第 g 步之后的样子，作为新的一步提交（可撤销、重做）。版本、缓存、音频文件都不动。
        dry = True 只返回会变什么：受影响的句子、会删掉的（之后新加的）、会恢复的（之后删掉的）、整段设置变不变。"""
        with self.lock:
            if not any(x["g"] == g for x in self.groups):
                raise ScriptError(f"没有第 {g} 步")
            if self.groups and g == self.groups[-1]["g"]:
                raise ScriptError("已经是这一步了")
            old, cur = self.state_at(g), self.state
            changes, touched = [], []
            for k in sorted(set(old) | set(cur)):
                if k in ("sentences", "next_sid"):   # 句子编号只增不减（不复用用过的编号）
                    continue
                if _dump(old.get(k)) != _dump(cur.get(k)):
                    changes.append(([k], copy.deepcopy(old.get(k)), k in old))
            so, sc = old.get("sentences") or {}, cur.get("sentences") or {}
            removed = [x for x in sc if x not in so]
            restored = [x for x in so if x not in sc]
            for sid in removed:
                changes.append((["sentences", sid], None, False))
            for sid in restored:
                changes.append((["sentences", sid], copy.deepcopy(so[sid])))
            for sid in so:
                if sid not in sc:
                    continue
                a, b = so[sid], sc[sid]
                hit = False
                for k in sorted(set(a) | set(b)):
                    if _dump(a.get(k)) != _dump(b.get(k)):
                        changes.append((["sentences", sid, k], copy.deepcopy(a.get(k)), k in a))
                        hit = True
                if hit:
                    touched.append(sid)
            after = [x for x in self.groups if x["g"] > g and x["kind"] in ("edit", "undo", "redo")]
            label = next((x["label"] for x in self.groups if x["g"] == g), "")
            info = {"g": g, "label": label, "steps_after": len(after), "touched": touched, "removed": removed, "restored": restored,
                    "script": [c[0][0] for c in changes if c[0][0] != "sentences"], "n_changes": len(changes)}
            if dry or not changes:
                return {**info, "same": not changes}
            grp = self.commit(f"回到 #{g}（{label[:24]}）", changes)
            return {**info, "new_g": grp.get("g")}

    def revert_plan(self, gs: list, who: str) -> dict:
        """撤回 who 自己做过的某几步（不按栈）：每一步反向再提交一步，夹在中间的别人的修改不动。
        只能撤回 who 做的、还有效（没被撤销）的普通修改。之后有人又改过同一项 = 冲突：
        冲突来自 who 自己之后的步骤 → 拒绝（请一起撤回）；来自别人 → 列出来，由用户决定覆盖还是跳过。"""
        done, _ = self.stacks()
        tg = sorted({int(x) for x in gs}, reverse=True)
        if not tg:
            raise ScriptError("没有指定要撤回哪一步")
        first = self.groups[0]["g"] if self.groups else None
        grp_of = {x["g"]: x for x in self.groups}
        for g in tg:
            x = grp_of.get(g)
            if x is None:
                raise ScriptError(f"没有第 {g} 步")
            if g == first:
                raise ScriptError("「新建剧本」那一步不能撤回；要整个不要，用 delete_script")
            if x["kind"] != "edit":
                raise ScriptError(f"第 {g} 步是{'撤销' if x['kind'] == 'undo' else '重做'}，不是修改；请撤回它对应的那一步")
            if x.get("by") != who and not same_app(x.get("by"), who):
                raise ScriptError(f"第 {g} 步（{x['label']}）不是你改的，不能撤回；要撤回请用户在网页上操作")
            if g not in done:
                raise ScriptError(f"第 {g} 步（{x['label']}）已经撤销了")

        def touches(a, b):
            n = min(len(a), len(b))
            return list(a[:n]) == list(b[:n])

        later_writes: dict = {}
        sim = copy.deepcopy(self.state)
        ops_ok, conflicts = [], []
        for g in tg:   # 新的先撤：同一项被自己的几步改过时也对
            src = grp_of[g]
            for o in reversed([o for o in src["ops"] if not o.get("info")]):
                p = o["p"]
                cur, had = _get(sim, p)
                want_has = "t" in o
                same = (had == want_has) and (not want_has or _dump(cur) == _dump(o.get("t")))
                inv = {"p": list(p), **({"f": copy.deepcopy(cur)} if had else {}), **({"t": copy.deepcopy(o["f"])} if "f" in o else {})}
                if same:
                    ops_ok.append(inv)
                    _set(sim, p, "f" in o, o.get("f"))
                    continue
                if g not in later_writes:
                    later_writes[g] = [x for x in self.groups if x["g"] > g and x["kind"] in ("edit", "undo", "redo")]
                by = [x for x in later_writes[g] if x["g"] not in tg and any(touches(p, y["p"]) for y in x["ops"] if y.get("p"))]
                mine = [x for x in by if x.get("by") == who]
                if mine:
                    raise ScriptError(f"第 {g} 步改的「{_pdesc(p)}」后来你在第 {mine[-1]['g']} 步（{mine[-1]['label']}）又改过；"
                                      f"请把第 {mine[-1]['g']} 步一起撤回（revert 里同时写上）")
                parent_ok = len(p) < 2 or _get(sim, p[:-1])[1]
                conflicts.append({"g": g, "label": src["label"], "path": list(p), "desc": _pdesc(p), "op": inv, "parent": parent_ok,
                                  "by": [{"g": x["g"], "label": x["label"], "by": x.get("by")} for x in by[-3:]]})
        labels = [grp_of[g]["label"] for g in tg]
        others = [g for g in tg if grp_of[g].get("by") != who]   # 同一个 AI 应用、但是之前的连接（另一个对话）做的
        return {"gs": tg, "labels": labels, "ops": ops_ok, "conflicts": conflicts, "others": others}

    def revert(self, gs: list, who: str, force: bool = False) -> dict:
        """按 revert_plan 提交一步「撤回 #…」。force = 有冲突的项也改回去（覆盖别人后来的修改）；否则冲突项跳过。"""
        with self.lock:
            pl = self.revert_plan(gs, who)
            ops = list(pl["ops"])
            skipped = []
            for c in pl["conflicts"]:
                if force and c["parent"]:
                    ops.append(c["op"])
                else:
                    skipped.append(c)
            if not ops:
                return {**pl, "new_g": None, "skipped": skipped, "applied": 0}
            # 按顺序重新从当前状态算 from 值，作为一组提交（父路径整体替换 + 子路径也对）
            label = "撤回 " + "、".join(f"#{g}" for g in sorted(pl["gs"])) + f"（{pl['labels'][-1][:20]}）"
            grp = self._commit_seq(label, ops)
            return {**pl, "new_g": grp.get("g"), "skipped": skipped, "applied": len(ops)}

    def _commit_seq(self, label: str, ops: list) -> dict:
        """按顺序应用一串 {p, t?} 到一份副本上，算出每步的 from，作为一组提交。"""
        sim = copy.deepcopy(self.state)
        real = []
        for o in ops:
            old, had = _get(sim, o["p"])
            has = "t" in o
            if had == has and (not has or _dump(old) == _dump(o.get("t"))):
                continue
            op = {"p": list(o["p"])}
            if had:
                op["f"] = copy.deepcopy(old)
            if has:
                op["t"] = copy.deepcopy(o["t"])
            real.append(op)
            _set(sim, o["p"], has, o.get("t"))
        if not real:
            return {}
        return self._append("edit", label, real)

    def revert_sentence(self, sid: str, g: int) -> dict:
        """按句回退：只把这一句恢复到第 g 组之后的样子；剧本默认和其他句子的更改不动。"""
        with self.lock:
            old = self.state_at(g)
            if sid not in (old.get("sentences") or {}):
                raise ScriptError("那个时刻还没有这一句")
            then = self.resolve(sid, old)
            now = self.resolve(sid)
            s_then = old["sentences"][sid]
            changes = []
            for grp, keys in GROUPS.items():
                if any(_dump(then.get(k)) != _dump(now.get(k)) for k in keys):
                    changes.append((["sentences", sid, "ov", grp], {k: then.get(k) for k in keys}))
            for k in ("start", "gain_db", "text"):
                if _dump(s_then.get(k)) != _dump(self.sentences[sid].get(k)):
                    changes.append((["sentences", sid, k], s_then.get(k), k in s_then))
            name = (self.sentences[sid].get("text") or self.sentences[sid].get("file") or sid)
            return self.commit(f"回退「{str(name)[:16]}」到 #{g}", changes)


# --------------------------------------------------------------------------- #
# 剧本库
# --------------------------------------------------------------------------- #
_OPEN: dict = {}


def script_dir(name: str) -> Path:
    return SCRIPTS_DIR / safe_name(name)


def list_scripts() -> list[dict]:
    out = []
    if SCRIPTS_DIR.is_dir():
        for d in sorted(SCRIPTS_DIR.iterdir()):
            if (d / "log.jsonl").is_file():
                try:
                    j = json.loads((d / "script.json").read_text(encoding="utf-8"))
                    groups = (d / "log.jsonl").read_text(encoding="utf-8").count('"end":true')
                    out.append({"name": d.name, "title": j.get("name") or d.name, "n": len(j.get("sentences") or {}),
                                "mtime": int((d / "log.jsonl").stat().st_mtime), "untouched": groups <= 1})
                except Exception:
                    out.append({"name": d.name, "title": d.name, "n": 0, "mtime": 0})
    return sorted(out, key=lambda x: -x["mtime"])


def open_script(name: str) -> Script:
    d = script_dir(name)
    if not (d / "log.jsonl").is_file():
        raise ScriptError(f"没有这个剧本：{name}")
    k = str(d.resolve())
    sc = _OPEN.get(k)
    mt = (d / "log.jsonl").stat().st_mtime_ns
    if sc is None or sc._mt != mt:
        sc = Script(d)
        sc._mt = mt
        _OPEN[k] = sc
    return sc


def touch(sc: Script) -> None:
    sc._mt = sc.log_path.stat().st_mtime_ns


def create_script(name: str, defaults: dict | None = None, by: str | None = None, init: dict | None = None) -> Script:
    """init：从引导模板建剧本时，模板里的句子、整段设置等直接写进「新建剧本」这一步（这一步不能撤销）。"""
    d = script_dir(name)
    i = 2
    while (d / "log.jsonl").exists():   # 文件夹名已被占用（例如另一个剧本改过显示名）：加 _2、_3
        if i > 999:
            raise ScriptError(f"同名的剧本太多了：{name}")
        suf = f"_{i}"   # 后缀加在截断之后，名字再长也不会截回原名（以前 60 字的名字会在这里死循环）
        d = SCRIPTS_DIR / (safe_name(name, 60 - len(suf)) + suf)
        i += 1
    sc = Script(d)
    sc._mt = 0
    sc.actor = by or None   # 谁新建的（Agent 只能删自己新建的剧本，且要用户在网页上确认）
    seed = zlib.crc32(d.name.encode("utf-8"))
    items = [
        (["format"], FORMAT), (["version"], VERSION), (["name"], str(name)), (["created"], time.strftime("%Y-%m-%d %H:%M")),
        (["defaults"], copy.deepcopy({**DEFAULTS, **(defaults or {})})), (["inherit"], "once"),
        (["bed"], {"on": True, "db": 55, "tone": None, "native": False, "seed": seed}),
        (["sentences"], {}), (["next_sid"], 1),
    ]
    if init:
        items = [it for it in items if it[0][0] not in init] + [([k], v) for k, v in init.items()]
    sc.commit("新建剧本", items)
    sc.actor = None
    touch(sc)
    _OPEN[str(d.resolve())] = sc
    return sc


def repair(sc: Script) -> bool:
    """旧版允许一直撤销到「新建剧本」之前，会把剧本设置（含空间库）、名字、底噪等都撤掉。打开这样的剧本时，
    按第一步的内容补回缺的项（剧本默认合并，句子保留现在的），作为一步修改记下。返回是否修了。"""
    st = sc.state
    if st.get("format") or not sc.groups:
        return False
    init = {o["p"][0]: o["t"] for o in sc.groups[0]["ops"] if "t" in o and len(o.get("p") or []) == 1}
    if not init.get("format"):
        return False
    used = [int(o["t"]) for g in sc.groups for o in g["ops"] if o.get("p") == ["next_sid"] and isinstance(o.get("t"), (int, float))]
    have = [int(k[1:]) + 1 for k in (st.get("sentences") or {}) if k[1:].isdigit()]
    ops = []
    for k, v in init.items():
        if k == "sentences":
            if "sentences" not in st:
                ops.append((["sentences"], {}))
        elif k == "next_sid":
            ops.append((["next_sid"], max(used + have + [int(st.get("next_sid") or 1)])))   # 不再用曾经用过的编号
        elif k == "defaults":
            ops.append((["defaults"], {**v, **(st.get("defaults") or {})}))
        elif k not in st:
            ops.append(([k], v))
    sc.commit("恢复剧本设置（之前「新建剧本」这一步被撤销了）", ops)
    return True


def new_sentence(sc: Script, file_rel: str, fp: dict, start: float, *, text: str = "", alts: list | None = None,
                 gain_db: float = 0.0, ov: dict | None = None, bed_seed: int | None = None) -> tuple[str, dict]:
    """新句子的记录（还没提交）。承接位置在加入时取一次（剧本设置为 ③ 时用）。"""
    n = int(sc.state.get("next_sid") or 1)
    sid = f"s{n}"
    order = [s for s in sc.ordered() if float(s.get("start", 0)) <= start]
    inherit_pos = end_pos(sc.resolve(order[-1]["id"])) if order else None
    stem = Path(file_rel).stem
    rec = {"id": sid, "file": file_rel, "fp": fp, "alts": list(alts or []), "text": text, "start": round(float(start), 3),
           "gain_db": float(gain_db), "ov": ov or {}, "inherit_pos": inherit_pos,
           "seeds": {"bed": int(zlib.crc32(stem.encode("utf-8")) if bed_seed is None else bed_seed), "room": 7},
           "selected": None}
    return sid, rec


def cache_key(recipe: dict, stage: str = "final") -> str:
    """缓存 key：输入内容哈希 + 完整设置 + 种子 + HRTF 库指纹 + 渲染器版本（+ 有的话：实录底噪的内容指纹等，aux_key）。
    A 级不含音量轨道。aux_key 为空时和以前的 key 完全相同。"""
    st = dict(recipe["settings"])
    if stage == "a":
        st.pop("vol", None)
    d = {"in": (recipe.get("input") or {}).get("sha"), "s": st, "seeds": recipe.get("seeds"),
         "bank": recipe.get("bank_fp"), "r": recipe.get("renderer")}
    if recipe.get("aux_key"):
        d["aux"] = recipe["aux_key"]
    return _hash(d)[:32]
