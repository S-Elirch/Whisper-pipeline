r"""
script_service.py — 剧本的渲染、缓存、整段混音与导出（ui_server.py 调用）。

按配方渲染一句：
  A 级（统一响度之后、音量轨道之前）存成 cache\<keyA>.a.npy（float32），成品存成 cache\<key>.wav。
  成品 = finish(A, 音量轨道)；改音量只重算 finish，不重跑空间化。新渲染和读缓存都先把 A 转成 float32，结果逐位相同。
整段 = 每句（选定版的冻结配方；没有选定版就用当前设置）的成品放到各自的开始时间 × 句子增益，
  + 剧本底噪（一条连续的，种子记在 script.json）+ 总线削波保护（只压超过 −1 dBFS 的地方）。
  整段试听和导出用同一个 mix()。
"""
from __future__ import annotations

import copy
import csv
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import motion as mo  # noqa: E402
from engine import script as S  # noqa: E402
from engine import space_chain as sc  # noqa: E402
from engine import vocab as V  # noqa: E402

D: dict = {}   # ui_server 注入：options_ns, safe, rel, decodable, field_dir, field_of, outputs_dir, recycle,
#               media_path（音频引用 → 文件）, ref_str（文件 → 引用）, settings, exports_dir, old_exports_dir
LOOSE_CACHE = ROOT / "out" / "preview"   # 不在剧本里的试听版本（每个源文件一个文件夹）
_LOCK = threading.RLock()


def init(**deps) -> None:
    D.update(deps)


# --------------------------------------------------------------------------- #
# 配方
# --------------------------------------------------------------------------- #
def bank_fp(settings: dict) -> str:
    bid = settings.get("bank") or ""
    d = ROOT / "data" / "hrir" / bid if bid else None
    if d is None or not d.is_dir():   # 旧的单个 IR 文件
        f = ROOT / "data" / "hrir" / "hrir_sim_ir.wav"
        return "legacy-" + (S.fingerprint(f)["sha"][:12] if f.is_file() else "none")
    return S.bank_fingerprint(d)


def aux_files(settings: dict) -> dict:
    """这组设置渲染时会读的辅助文件：房间尾声 IR、句内底噪的实录素材。键 → 文件（找不到的不列）。"""
    out = {}
    rid = settings.get("room_ir") or sc.ROOM_IR_DEFAULT
    if float(settings.get("room") or 0) > 0 and rid != "synth" and (sc.ROOM_IR_DIR / f"{rid}.wav").is_file():
        out["room_ir"] = sc.ROOM_IR_DIR / f"{rid}.wav"
    rt = settings.get("room_tone")
    if rt and settings.get("bed") != "off" and input_path(rt) is not None:
        out["room_tone"] = input_path(rt)
    return out


def aux_fp(settings: dict) -> dict:
    """辅助文件的内容指纹（房间尾声连同旁边影响音色的 .json）。记在配方里，按冻结配方重建时对一遍，变了 / 找不到就不重建（12-03 用户定）。"""
    out = {}
    for k, f in aux_files(settings).items():
        h = S.fingerprint(f)["sha"][:16]
        js = f.with_suffix(".json")
        if k == "room_ir" and js.is_file():
            h += S.fingerprint(js)["sha"][:8]
        out[k] = h
    return out


def aux_key(settings: dict, fp: dict | None = None) -> dict:
    """进缓存 key 的那部分辅助文件身份（Codex 20261203 F01，用户定最小做法）：
    - 实录底噪是用户自己的文件，可能同名换内容 → 内容指纹进 key；
    - 自带的房间尾声约定发布后不在原地改（要换就换名字，名字本来就在设置里），所以不进 key，现有缓存不失效；
      只在该用实测尾声、文件却不在（回退成合成房间）时记一笔，免得命中当初用实测尾声做的成品。
    空字典 = 和以前的 key 完全相同。"""
    fp = aux_fp(settings) if fp is None else fp
    out = {}
    if fp.get("room_tone"):
        out["room_tone"] = fp["room_tone"]
    rid = settings.get("room_ir") or sc.ROOM_IR_DEFAULT
    if float(settings.get("room") or 0) > 0 and rid != "synth" and not (sc.ROOM_IR_DIR / f"{rid}.wav").is_file():
        out["room_ir_missing"] = rid
    return out


def _aux_fields(st: dict) -> dict:
    fp = aux_fp(st)
    k = aux_key(st, fp)
    return {"aux_fp": fp, **({"aux_key": k} if k else {})}


def frozen_mismatch(r: dict) -> list[str]:
    """冻结配方用到的 HRTF 库 / 房间尾声 / 实录底噪，现在的文件内容和当时不一样的，写成中文列出来。旧配方没记的不查。"""
    st = r.get("settings") or {}
    out = []
    bid = st.get("bank") or ""
    if r.get("bank_fp") and (not bid or (ROOT / "data" / "hrir" / bid).is_dir()) and bank_fp(st) != r["bank_fp"]:
        out.append(f"HRTF 库 {bid or '（旧的单个 IR）'}")
    old, now = r.get("aux_fp") or {}, aux_fp(st)
    names = {"room_ir": "房间尾声 data/room_ir/{}.wav".format(st.get("room_ir") or sc.ROOM_IR_DEFAULT), "room_tone": f"实录底噪 {st.get('room_tone')}"}
    for k, v in old.items():
        if k not in now:   # 当时用过、现在找不到（Codex F02：以前跳过了，冻结版本会悄悄改用合成房间）
            out.append(names.get(k, k) + "（找不到了）")
        elif not _fp_same(v, now[k]):
            out.append(names.get(k, k))
    return out


def _fp_same(old: str, now: str) -> bool:
    """辅助文件指纹相同吗。12-03 下午的旧格式只记了尾声 WAV（16 位），之后加上旁边 .json（再 8 位）：旧的只比 WAV 那部分。"""
    return old == now or (len(old) == 16 and len(now) > 16 and now.startswith(old))


def input_path(rel_path: str | None) -> Path | None:
    """音频引用（项目相对路径，或项目外的本机绝对路径）→ 文件；不存在返回 None。"""
    if not rel_path:
        return None
    if "media_path" in D:
        return D["media_path"](rel_path)
    try:
        p = D["safe"](rel_path)
    except Exception:
        return None
    return p if p.is_file() else None


def ref_of(p: Path) -> str:
    """文件 → 剧本里存的引用（项目内相对路径，项目外绝对路径）。"""
    return D["ref_str"](p) if "ref_str" in D else D["rel"](p)


def is_outside(ref: str | None) -> bool:
    return bool(ref) and Path(str(ref)).is_absolute()


def recipe_input(r: dict, scr: S.Script | None = None, strict: bool = False) -> Path | None:
    """配方的输入文件。配方是冻结的快照，里面的路径不改；路径失效（或内容变了）时按 sha 在剧本各句的音频和备选里找。
    strict（要从源音频重新渲染时）：内容对不上、又找不到同一内容的文件就返回 None，不拿换过内容的同名文件冒充（音频核查 P1-3）。"""
    inp = r.get("input") or {}
    p = input_path(inp.get("path"))
    sha = inp.get("sha")
    if p is not None and (not sha or S.fingerprint(p)["sha"] == sha):
        return p
    if sha and scr is not None:
        for x in scr.sentences.values():
            for f in [x.get("file")] + list(x.get("alts") or []):
                q = input_path(f) if f else None
                try:
                    if q is not None and (not inp.get("size") or q.stat().st_size == inp["size"]) and S.fingerprint(q)["sha"] == sha:
                        return q
                except OSError:
                    continue
    if strict and sha and p is not None:
        return None
    return p


def current_recipe(scr: S.Script, sid: str) -> dict:
    s = scr.sentences[sid]
    p = input_path(s.get("file"))
    # 文件找不到时用记下的指纹：缓存 key 只看内容 sha，缓存里有成品的照样能播放、能整段试听（要重新渲染时才报找不到）
    fp = S.fingerprint(p) if p else ({k: s["fp"][k] for k in ("size", "mtime", "sha") if k in s["fp"]} if (s.get("fp") or {}).get("sha") and s.get("file") else None)
    st = scr.resolve(sid)
    return {"format": S.RECIPE_FORMAT, "renderer": sc.RENDERER_VERSION,
            "input": {"path": s.get("file"), **(fp or {})}, "settings": st,
            "seeds": s.get("seeds") or {"bed": 0, "room": 7}, "bank_fp": bank_fp(st), **_aux_fields(st)}


def upgrade_recipe(r: dict) -> dict:
    """旧配方：缺的新字段用「不改变声音」的默认值补上。"""
    r = json.loads(json.dumps(r))
    r.setdefault("format", 1)
    r.setdefault("renderer", 1)
    st = r.setdefault("settings", {})
    for k in ("vol",):
        st.setdefault(k, [])
    r.setdefault("seeds", {"bed": 0, "room": 7})
    return r


def recipe_state(r: dict, cur_input: dict | None = None, scr: S.Script | None = None) -> dict:
    """这份配方现在能不能原样重建；不能就写明原因。"""
    out = {"stale_renderer": False, "missing": [], "changed_input": False, "bank_changed": False, "aux_changed": False}
    rv = int(r.get("renderer") or 1)
    if rv != sc.RENDERER_VERSION and any(S.RENDERERS.get(v, {}).get("changes_sound") for v in range(rv + 1, sc.RENDERER_VERSION + 1)):
        out["stale_renderer"] = True
    p = recipe_input(r, scr)
    if p is None:
        out["missing"].append(f"源文件 {(r.get('input') or {}).get('path') or '（未指定）'}")
    elif (r.get("input") or {}).get("sha") and S.fingerprint(p)["sha"] != r["input"]["sha"]:
        out["changed_input"] = True
    st = r.get("settings") or {}
    rid = st.get("room_ir") or sc.ROOM_IR_DEFAULT
    if float(st.get("room") or 0) > 0 and rid != "synth" and not (sc.ROOM_IR_DIR / f"{rid}.wav").is_file():
        out["missing"].append(f"房间尾声 data/room_ir/{rid}.wav（会改用合成房间）")
    bid = st.get("bank") or ""
    if bid and not (ROOT / "data" / "hrir" / bid).is_dir():
        out["missing"].append(f"HRTF 库 {bid}")
    elif r.get("bank_fp") and bank_fp(st) != r.get("bank_fp"):
        out["bank_changed"] = True
    if st.get("room_tone") and st.get("bed") != "off" and input_path(st["room_tone"]) is None:
        out["missing"].append(f"实录底噪 {st['room_tone']}")
    old, now = r.get("aux_fp") or {}, aux_fp(st)
    out["aux_changed"] = any(k not in now or not _fp_same(v, now[k]) for k, v in old.items())   # 变了或找不到了
    return out


# --------------------------------------------------------------------------- #
# 渲染与缓存
# --------------------------------------------------------------------------- #
def _cache_dir(scr: S.Script | None) -> Path:
    return (scr.dir / "cache") if scr is not None else (LOOSE_CACHE / "_cache")


def _touch(cd: Path, name: str) -> None:
    idx = cd / "index.json"
    try:
        j = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() else {}
    except Exception:
        j = {}
    j[name] = time.time()
    S._write_atomic(idx, json.dumps(j))


def render_a(recipe: dict, scr: S.Script | None = None) -> tuple[np.ndarray, int, dict]:
    """配方 → A 级（统一响度之后、音量轨道之前）。剧本里的句子和不在剧本里的文件（试听版本、处理所选）都走这里。"""
    st = recipe["settings"]
    p = recipe_input(recipe, scr, strict=True)
    if p is None:
        src = (recipe.get("input") or {}).get("path")
        if recipe_input(recipe, scr) is not None:   # 同名文件还在，但内容换了：不能用新内容去重建这个冻结的版本
            raise S.ScriptError(f"源文件 {src} 的内容变了（同名文件被替换过），这个版本原来用的那条音频找不到了，没法原样重新生成。"
                                "要用新的音频，请按当前设置生成一个新版本；原来的音频放回原处或加成这一句的备选也能找回")
        raise S.ScriptError(f"找不到源文件：{src}")
    rt = st.get("room_tone")
    if rt and st.get("bed") != "off" and input_path(rt) is None:   # 句内底噪的实录文件找不到：报清楚（音频核查 P1-1）
        raise S.ScriptError(f"句内底噪用的实录底噪找不到：{rt}。请重新选一个，或改用合成底噪")
    bad = frozen_mismatch(recipe)
    if bad:   # 冻结版本用到的库 / 尾声 / 底噪文件后来换过：不拿新文件冒充旧版本（12-03 用户定，和源文件被替换同样处理）
        raise S.ScriptError(f"这个版本生成时用的{'、'.join(bad)}后来变了（文件被更新或替换过），没法原样重新生成。"
                            "已有成品的照常能听；要用现在的文件，请按当前设置生成一个新版本（这一版加了星的话，改给新版本加星）")
    p = D["decodable"](p)
    ns = D["options_ns"](st, [str(p)])[0]
    if (recipe.get("aux_key") or {}).get("room_ir_missing"):   # 生成时没找到实测尾声、用了合成房间：重建也用合成房间，文件后来放回来也不变（Codex 20261203b）
        ns.room_ir = "synth"
    try:
        su = sc.setup(ns)   # 选库 / IR 和命令行 cmd_apply 是同一段代码
    except ValueError as e:
        raise S.ScriptError(str(e)) from None
    x, sr = sc.read(p)
    x = x.mean(axis=1)
    seeds = recipe.get("seeds") or {}
    ya, sr2, meta = sc.chain(x, sr, ns, field=su["field"], path=su["path"], ir=su["ir"], sr_ir=su["sr_ir"], near=su["near"],
                             tone=su["tone"], bed_seed=int(seeds.get("bed", 0)), room_seed=int(seeds.get("room", 7)))
    meta["path"] = su["path"].to_json() if su["path"] is not None else None
    meta["in_sr"] = sr
    meta["ir"] = su["desc"]
    return ya.astype(np.float32), sr2, meta


def ensure_render(recipe: dict, scr: S.Script | None) -> dict:
    """配方 → 成品 WAV（有缓存就直接用）。返回 {key, wav, a, sr, meta, rendered, seconds}。"""
    cd = _cache_dir(scr)
    cd.mkdir(parents=True, exist_ok=True)
    key, ka = S.cache_key(recipe), S.cache_key(recipe, "a")
    wav, an, mj = cd / f"{key}.wav", cd / f"{ka}.a.npy", cd / f"{ka}.json"
    t0 = time.time()
    rendered = False
    fj = cd / f"{key}.json"
    if wav.is_file() and not fj.is_file() and not (an.is_file() and mj.is_file()):
        # 只剩 WAV、记录和 A 级都没了：从 WAV 本身补记录（电平、长度），不重新渲染（冻结版本的素材可能已经变了）
        try:
            y, sr = sc.read(wav)
            S._write_atomic(fj, json.dumps({"sr": int(sr), "level": round(sc.speech_level_db(y, sr), 3), "n": len(y),
                                            "recovered": True, "recipe": recipe}, ensure_ascii=False))
        except Exception:   # noqa: BLE001  读不了就当没有，下面重新生成
            pass
    if not (wav.is_file() and fj.is_file()):   # WAV 和成品记录都在才算命中；只有 WAV 时（写完 WAV、记录没写完就中断）补完最后一步（Codex F07）
        if an.is_file() and mj.is_file():
            ya = np.load(an)
            meta = json.loads(mj.read_text(encoding="utf-8"))
            sr = int(meta["sr"])
        else:
            ya, sr, meta = render_a(recipe, scr)
            meta["sr"] = sr
            tmp = an.with_name(f".{an.stem}.tmp.npy")   # 先写临时文件再改名：写到一半中断不会留下「看起来存在」的残缺缓存（音频核查 P2-4）
            np.save(tmp, ya)
            os.replace(tmp, an)
            S._write_atomic(mj, json.dumps(meta, ensure_ascii=False))
            rendered = True
        y, scaled_db = sc.finish(ya.astype(np.float64), sr, recipe["settings"].get("vol"))
        tmp = wav.with_name(f".{wav.stem}.tmp.wav")
        sc.write(tmp, y, sr)
        os.replace(tmp, wav)
        meta["peak_scaled"] = scaled_db > 0   # 旧缓存只有这个布尔
        meta["peak_scaled_db"] = scaled_db
        meta["level"] = round(sc.speech_level_db(y, sr), 3)
        meta["n"] = len(y)
        S._write_atomic(fj, json.dumps({**meta, "recipe": recipe}, ensure_ascii=False))
    _touch(cd, wav.name)
    _touch(cd, an.name)
    meta = json.loads(fj.read_text(encoding="utf-8"))
    return {"key": key, "wav": wav, "a": an, "sr": int(meta.get("sr", 48000)), "meta": meta, "rendered": rendered,
            "seconds": round(time.time() - t0, 2)}


def cache_files() -> list[Path]:
    out = []
    for d in [*(S.SCRIPTS_DIR.glob("*/cache") if S.SCRIPTS_DIR.is_dir() else []), LOOSE_CACHE]:
        if d.is_dir():
            out += [f for f in d.rglob("*") if f.is_file() and f.suffix in (".wav", ".npy")]
    return out


def _unsure_dirs() -> set[Path]:
    """看不清哪些是加星版本的缓存文件夹，自动清理和「清空缓存」都不碰它们（核查 #06、B04）：
    - 剧本文件夹（有日志或快照）打不开（只剩快照、日志读坏）或某句的版本记录读坏了：这个剧本的缓存；
    - 不在剧本里的试听（out/preview/<源文件>/）的版本记录读坏了、或有文件却没有记录：这个文件夹和共用的 out/preview/_cache。"""
    out: set[Path] = set()
    if S.SCRIPTS_DIR.is_dir():
        for d in sorted(S.SCRIPTS_DIR.iterdir()):
            if not d.is_dir() or not any((d / x).exists() for x in ("log.jsonl", "script.json")):
                continue   # 只剩缓存、没有剧本文件的文件夹：没有剧本会用到，照常清理
            try:
                scr = S.open_script(d.name)
                for sid in scr.sentences:
                    f = scr.vfile(sid)
                    if f.is_file():
                        json.loads(f.read_text(encoding="utf-8"))
            except Exception:   # noqa: BLE001
                out.add((d / "cache").resolve())
    if LOOSE_CACHE.is_dir():
        for d in LOOSE_CACHE.iterdir():
            if not d.is_dir() or d.name == "_cache":
                continue
            f = d / "versions.json"
            try:
                if f.is_file():
                    json.loads(f.read_text(encoding="utf-8"))
                elif any(x.is_file() for x in d.iterdir()):
                    raise ValueError("有文件、没有版本记录")
            except Exception:   # noqa: BLE001
                out |= {d.resolve(), _cache_dir(None).resolve()}
    return out


def _active_paths() -> set[Path]:
    """所有剧本当成素材在用的文件（真实路径）：用户可能把缓存里的 WAV 原地当成某句的音频，清理缓存时也要跳过（核查 B04）。"""
    out: set[Path] = set()
    for f in used_files(strict=False):
        try:
            q = input_path(f)
        except Exception:   # noqa: BLE001
            q = None
        if q is not None:
            out.add(q.resolve())
    return out


def _in_dirs(f: Path, dirs: set[Path]) -> bool:
    if not dirs:
        return False
    r = f.resolve()
    return any(d == r.parent or d in r.parents for d in dirs)


def protected_keys() -> tuple[set[str], set[str]]:
    """缓存清理时的保护：(hard, soft)。
    hard = 加星的（剧本里选定的版本、不在剧本里的试听加星的）：自动清理绝不删，源音频找不到时它是最后一份能听的；
    soft = 每句最近 3 个版本：最后才删。"""
    hard: set[str] = set()
    soft: set[str] = set()
    for info in S.list_scripts():
        try:
            scr = S.open_script(info["name"])
        except Exception:
            continue
        for sid, s in scr.sentences.items():
            vs = sorted(scr.versions(sid)["versions"], key=lambda v: v["n"])
            for v in vs[-S.KEEP_WAV_PRIORITY:]:
                soft.update({v["key"], S.cache_key(v["recipe"], "a")})
            for v in vs:
                if v["n"] == s.get("selected"):
                    hard.update({v["key"], S.cache_key(v["recipe"], "a")})
    if LOOSE_CACHE.is_dir():   # 不在剧本里的试听：加星的和最近 3 个
        for d in LOOSE_CACHE.iterdir():
            f = d / "versions.json"
            if not f.is_file():
                continue
            try:
                vs = sorted(json.loads(f.read_text(encoding="utf-8")), key=lambda v: v["n"])
            except Exception:
                continue
            for v in vs:
                ks: set[str] = set()
                if v.get("recipe"):   # 和剧本同一种配方：按缓存 key 认
                    ks.update({v["key"], S.cache_key(v["recipe"], "a")})
                if v.get("file"):     # 旧版本原来的 WAV
                    ks.add(Path(v["file"]).name.split(".")[0])
                if v.get("star"):
                    hard |= ks
                elif v in vs[-S.KEEP_WAV_PRIORITY:]:
                    soft |= ks
    return hard, soft - hard


_CAP: dict = {"over": 0}   # 上一次自动清理后，只剩加星的还超出上限多少字节（设置页提示用）


def enforce_cap(cap: int | None = None) -> dict:
    cap = int(cap or S.CACHE_CAP)
    files = cache_files()
    total = sum(f.stat().st_size for f in files)
    if total <= cap:
        _CAP["over"] = 0
        return {"bytes": total, "removed": 0, "over": 0}
    used = {}
    for d in {f.parent for f in files}:
        try:
            used.update({str(d / k): v for k, v in json.loads((d / "index.json").read_text(encoding="utf-8")).items()})
        except Exception:
            pass
    hard, soft = protected_keys()
    unsure = _unsure_dirs()
    active = _active_paths()
    key_of = lambda f: f.name.split(".")[0]   # noqa: E731
    order = sorted((f for f in files if key_of(f) not in hard and not _in_dirs(f, unsure) and f.resolve() not in active),   # 加星的不在候选里：宁可超出上限也不删
                   key=lambda f: (key_of(f) in soft, used.get(str(f), f.stat().st_mtime)))
    removed = 0
    for f in order:
        if total <= cap:
            break
        sz = f.stat().st_size
        try:
            f.unlink()
            for side in (f.with_suffix(".json"),):
                if side.is_file() and not f.name.endswith(".a.npy"):
                    side.unlink()
        except OSError:
            continue
        total -= sz
        removed += 1
    _CAP["over"] = max(0, total - cap)
    return {"bytes": total, "removed": removed, "over": _CAP["over"]}


def clear_cache(dry: bool = True) -> dict:
    """设置页「清空缓存」：删掉所有缓存 WAV，只留加星的（剧本里选定的版本、不在剧本里的试听加星的）。配方和版本记录都留着，
    之后要听时按配方重渲。dry = 只算会删多少、哪些句子的源音频找不到（清掉后就听不了、也导不出整段）。
    真删时整个计划在渲染锁里重新算一遍：确认之后才加的星、才渲染的文件不会被按旧清单删掉。"""
    if not dry:
        with D["render_lock"]:
            return _clear_cache(False)
    return _clear_cache(True)


def _clear_cache(dry: bool) -> dict:
    keep_keys: set[str] = set()
    keep_paths: set[Path] = set()
    missing: list[dict] = []
    for info in S.list_scripts():
        try:
            scr = S.open_script(info["name"])
        except Exception:   # noqa: BLE001
            continue
        for i, x in enumerate(scr.ordered()):
            sid = x["id"]
            sel = next((v for v in scr.versions(sid)["versions"] if v["n"] == x.get("selected")), None)
            if sel:
                keep_keys.update({sel["key"], S.cache_key(sel["recipe"], "a")})
            if x.get("file") and not sel:
                q = input_path(x.get("file"))
                if q is None or not q.is_file():
                    missing.append({"script": info.get("title") or info["name"], "sid": sid, "n": i + 1,
                                    "name": x.get("text") or x.get("match") or Path(str(x["file"])).stem})
    if LOOSE_CACHE.is_dir():
        for d in LOOSE_CACHE.iterdir():
            f = d / "versions.json"
            if not f.is_file():
                continue
            try:
                vs = json.loads(f.read_text(encoding="utf-8"))
            except Exception:   # noqa: BLE001
                continue
            for v in vs:
                if not v.get("star"):
                    continue
                if v.get("key"):
                    keep_keys.add(v["key"])
                    if v.get("recipe"):
                        keep_keys.add(S.cache_key(v["recipe"], "a"))
                if v.get("file"):
                    keep_paths.add((d / v["file"]).resolve())
    files = cache_files()
    unsure = _unsure_dirs()
    keep_paths |= _active_paths()   # 当成某句素材在用的缓存 WAV（核查 B04）
    gone = [f for f in files if f.name.split(".")[0] not in keep_keys and f.resolve() not in keep_paths and not _in_dirs(f, unsure)]
    out = {"files": len(gone), "bytes": sum(f.stat().st_size for f in gone), "kept": len(files) - len(gone), "missing": missing,
           "unsure": len(unsure)}
    if dry:
        return out
    removed = 0
    for f in gone:   # 调用方已经拿着渲染锁：不和正在进行的渲染抢同一个文件
        try:
            f.unlink()
            side = f.with_suffix(".json")
            if side.is_file() and not f.name.endswith(".a.npy"):
                side.unlink()
            removed += 1
        except OSError:
            pass
    return {**out, "removed": removed, **cache_usage()}


def cache_usage() -> dict:
    files = cache_files()
    total = sum(f.stat().st_size for f in files)
    return {"bytes": total, "files": len(files), "cap": S.CACHE_CAP,
            "starred_over": _CAP["over"] if total > S.CACHE_CAP else 0}   # 超出上限、剩下的都是加星的：设置页提示


# --------------------------------------------------------------------------- #
# 单句：渲染当前设置、列出版本
# --------------------------------------------------------------------------- #
def render_sentence(scr: S.Script, sid: str, summary: str = "") -> dict:
    if sid not in scr.sentences:
        raise S.ScriptError("没有这一句")
    if not scr.sentences[sid].get("file"):
        raise S.ScriptError("这一句还没有音频")
    rec = current_recipe(scr, sid)
    r = render_for(scr, sid, rec)
    v = scr.add_version(sid, rec, r["key"], summary or "当前设置", r["seconds"])
    threading.Thread(target=enforce_cap, daemon=True).start()
    return {"version": decorate(scr, sid, v), "rendered": r["rendered"]}


def wav_for(scr: S.Script, v: dict) -> str | None:
    f = _cache_dir(scr) / f"{v['key']}.wav"
    return D["rel"](f) if f.is_file() else None


def decorate(scr: S.Script, sid: str, v: dict) -> dict:
    st = recipe_state(v["recipe"], scr=scr)
    return {k: v[k] for k in ("n", "key", "time", "date", "summary", "seconds", "g") if k in v} | {
        "output": wav_for(scr, v), "options": v["recipe"]["settings"], "renderer": v["recipe"].get("renderer"),
        "selected": scr.sentences.get(sid, {}).get("selected") == v["n"], "state": st}


def versions_view(scr: S.Script, sid: str) -> list[dict]:
    return [decorate(scr, sid, v) for v in sorted(scr.versions(sid)["versions"], key=lambda v: -v["n"])]


def which_recipe(scr: S.Script, sid: str) -> tuple[dict, str, dict | None]:
    """整段试听和导出用哪一份配方：选定版（冻结），没有就用当前设置。"""
    s = scr.sentences[sid]
    if s.get("selected"):
        v = next((x for x in scr.versions(sid)["versions"] if x["n"] == s["selected"]), None)
        if v:
            return upgrade_recipe(v["recipe"]), "selected", v
    return current_recipe(scr, sid), "current", None


# --------------------------------------------------------------------------- #
# 剧本底噪（整段一条）
# --------------------------------------------------------------------------- #
def bed_level_db(scr: S.Script, levels: list[float]) -> float:
    """剧本底噪电平 = 统一响度的目标（没开统一响度时取各句语音电平的中位数）− 底噪 dB。"""
    d = scr.state.get("defaults") or {}
    lv = d.get("level_db")
    ref = float(lv) if lv not in (None, "off", "") else (float(np.median(levels)) if levels else -24.0)
    return ref - float((scr.state.get("bed") or {}).get("db", 55))


_BED: dict = {}
BED_CAL = 10.0   # 底噪按前 10 秒校准电平：任意长度生成的前段逐位相同，单句试听截取的和整段里的一致


def _bed_raw(b: dict, n: int, sr: int) -> np.ndarray:
    from scipy import signal

    tone = b.get("tone")
    tp = input_path(tone) if tone else None
    key = (b.get("seed"), sr, tone, S.fingerprint(tp)["sha"] if tp is not None else None)   # 同名素材换了内容不用旧的
    have = _BED.get(key)
    if have is not None and len(have) >= n:
        return have[:n]
    m = max(n, int(BED_CAL * sr))
    m = int(m * 1.25)
    if tone and not input_path(tone):   # 选了实录底噪但文件找不到：停下说清楚，不悄悄换成合成的（音频核查 P1-1，用户定）
        raise S.ScriptError(f"剧本底噪用的实录底噪找不到：{tone}。请在整段设置里重新选一个，或改用合成底噪")
    if tone:
        t, srt = sc.read(input_path(tone))
        sc.require_finite(t, f"剧本底噪的实录底噪 {_name(tone)} ")
        t = sc.resample(t, srt, sr)
        y = sc.loop_bed(t, m, sr, normalize=False)
        y = y / (np.sqrt(np.mean(t**2, axis=0, keepdims=True)) + 1e-12)[:, : y.shape[1]]   # 按素材自己的电平归一，再按比语音低多少 dB 叠加
    else:
        # 分块生成（音频核查 P2-3：30 分钟的剧本一次性生成要几 GB）。随机数按行连续取、滤波器带着状态接着算，
        # 结果和一次性生成逐位相同；只有输出（float32）是整段长的
        rng = np.random.default_rng(int(b.get("seed") or 0))
        bb, aa = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
        sos = signal.butter(2, [120, 7000], "band", fs=sr, output="sos")
        zi1 = np.zeros((len(aa) - 1, 3))
        zi2 = np.zeros((sos.shape[0], 2, 3))
        ncal = int(BED_CAL * sr)
        blk = max(ncal, int(30 * sr))   # 第一块就包含校准用的前 10 秒
        y = np.empty((m, 2), dtype=np.float32)
        norm = None
        for a0 in range(0, m, blk):
            w = rng.standard_normal((min(blk, m - a0), 3))
            q, zi1 = signal.lfilter(bb, aa, w, axis=0, zi=zi1)
            q, zi2 = signal.sosfilt(sos, q, axis=0, zi=zi2)
            yc = np.stack([0.6 * q[:, 0] + 0.4 * q[:, 2], 0.6 * q[:, 1] + 0.4 * q[:, 2]], axis=1)
            if norm is None:
                norm = np.sqrt(np.mean(yc[:ncal] ** 2, axis=0, keepdims=True)) + 1e-12
            y[a0:a0 + len(yc)] = yc / norm
    y = y.astype(np.float32, copy=False)
    _BED.clear()   # 只留一份（最长的）
    _BED[key] = y
    return y[:n]


def bed_signal(scr: S.Script, n: int, sr: int, ref_db: float, total: int | None = None) -> np.ndarray | None:
    """剧本底噪的前 n 个采样（整段长 total；首尾 0.5 s 淡入淡出）。"""
    b = scr.state.get("bed") or {}
    if not b.get("on"):
        return None
    y = _bed_raw(b, n, sr).astype(np.float64)
    lvl = 10 ** (ref_db / 20)   # 「按文件原电平」12-03 移除：剧本底噪一律相对语音电平
    total = total or n
    k = int(0.5 * sr)
    fade = np.ones(n)
    i = np.arange(n)
    fade = np.minimum(fade, np.clip(i / max(1, k), 0, 1))
    fade = np.minimum(fade, np.clip((total - i) / max(1, k), 0, 1))
    return y * lvl * fade[:, None]


# --------------------------------------------------------------------------- #
# 整段混音（整段试听与导出共用）
# --------------------------------------------------------------------------- #
END_PAD = 1.0
TRIM_FADE = 0.010   # 裁剪切口的淡入淡出（秒）


def trim_of(s: dict) -> tuple[float, float | None]:
    t = s.get("trim") or {}
    a = max(0.0, float(t.get("in") or 0.0))
    b = t.get("out")
    return a, (None if b is None else max(a + 0.05, float(b)))


def apply_trim(y: np.ndarray, sr: int, s: dict) -> tuple[np.ndarray, float]:
    """裁剪：只决定这句在整段里从哪里开始响、到哪里结束（成品不变）。切口加 10 ms 淡入淡出。返回 (裁好的信号, 开头裁掉的秒数)。"""
    a, b = trim_of(s)
    if not a and b is None:
        return y, 0.0
    i0 = min(len(y), int(round(a * sr)))
    i1 = len(y) if b is None else min(len(y), int(round(b * sr)))
    z = y[i0:i1].copy()
    k = min(len(z) // 2, int(TRIM_FADE * sr))
    if k > 0:
        if i0 > 0:
            z[:k] *= np.linspace(0, 1, k)[:, None]
        if i1 < len(y):
            z[-k:] *= np.linspace(1, 0, k)[:, None]
    return z, i0 / sr


def mix(scr: S.Script, progress=None, sids: list[str] | None = None) -> dict:
    order = [s for s in scr.ordered() if s.get("file")]
    if sids:
        order = [s for s in order if s["id"] in sids]
    if not order:
        raise S.ScriptError("剧本里还没有带音频的句子")
    pieces, segs, levels = [], [], []
    sr = None
    for i, s in enumerate(order):
        if progress:
            progress(i, len(order), s)
        rec, which, v = which_recipe(scr, s["id"])
        r = render_for(scr, s["id"], rec)
        if which == "current":   # 没有选定版：当前设置也记成一个版本（之后可以直接加星）
            scr.add_version(s["id"], rec, r["key"], "整段试听时渲染", r["seconds"])
        y, s_sr = sc.read(r["wav"])
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        sr = EXPORT_SR   # 整段固定在导出的采样率上混：限幅在最终采样率上做（音频核查 P2-2），各句换算到同一套帧数（P2-1）
        if s_sr != sr:
            y = sc.resample(y, s_sr, sr)
        g = 10 ** (float(s.get("gain_db") or 0) / 20)
        lvx = (r["meta"] or {}).get("level")
        levels.append((float(lvx) if lvx is not None else sc.speech_level_db(y, sr)) + float(s.get("gain_db") or 0))
        full = round(len(y) / sr, 3)
        y, cut = apply_trim(y, sr, s)
        begin = float(s.get("start", 0)) + cut
        pieces.append((int(round(begin * sr)), y[:, :2] * g))
        segs.append({"id": s["id"], "start": round(begin, 4), "origin": float(s.get("start", 0)), "trim_in": round(cut, 4),
                     "full": full, "length": round(len(y) / sr, 3),
                     "which": which, "n": v["n"] if v else None, "file": D["rel"](r["wav"]), "input": s.get("file"),
                     "path": (r["meta"] or {}).get("path"), "pdur": (r["meta"] or {}).get("duration"),
                     "vol": (rec.get("settings") or {}).get("vol") or [],   # 这一句实际用的音量点（加星版就是那一版的）：播放时音量轨道跟着切
                     "in_sr": (r["meta"] or {}).get("in_sr")})
    t0 = min(p0 for p0, _ in pieces)
    off = -t0 if t0 < 0 else 0
    total = max(p0 + off + len(y) for p0, y in pieces) + int(END_PAD * sr)
    slots = [x for x in scr.ordered() if not x.get("file")] if not sids else []
    for x in slots:   # 还没有音频的空位：按估算长度留出静音（底噪照常），排在最后的空位也不会被切掉
        end = int(round((float(x.get("start", 0)) + float(x.get("est") or est_seconds(x.get("text") or ""))) * sr)) + off
        total = max(total, end + int(END_PAD * sr))
    out = np.zeros((total, 2))
    for p0, y in pieces:
        out[p0 + off: p0 + off + len(y)] += y
    ref = bed_level_db(scr, levels)
    bed = bed_signal(scr, total, sr, ref, total)
    if bed is not None:
        out += bed
    out, spans = sc.bus_limit(out, sr)
    return {"y": out, "sr": sr, "segments": segs, "limit_spans": spans, "offset": off / sr, "bed": bed is not None,
            "slots": len(slots)}


def preview(scr: S.Script, progress=None) -> dict:
    m = mix(scr, progress)
    cd = _cache_dir(scr)
    for old in cd.glob("_whole_*.wav"):
        try:
            old.unlink()
        except OSError:
            pass
    f = cd / f"_whole_{int(time.time() * 1000) % 10**9}.wav"   # 每次换名：浏览器不会播到旧的
    sc.write(f, m["y"], m["sr"])
    return {"path": D["rel"](f), "duration": round(len(m["y"]) / m["sr"], 3), "segments": m["segments"],
            "limit_spans": m["limit_spans"], "offset": m["offset"], "slots": m.get("slots", 0)}


def listen(scr: S.Script, sid: str, n: int | None = None) -> dict:
    """在剧本里听单句：这句的成品 × 句子增益（含裁剪），和「每段各导出一个」得到的文件一样——不带剧本底噪、不带相邻句
    （底噪属于整段，在「检查：整段」里听）。n 给定时听那个版本（A/B 对照用），否则听整段里会用的那一版。"""
    if n is not None:
        v = next((x for x in scr.versions(sid)["versions"] if x["n"] == int(n)), None)
        if v is None:
            raise S.ScriptError("这个版本已经不在了")
        rec, which = upgrade_recipe(v["recipe"]), "version"
    else:
        rec, which, v = which_recipe(scr, sid)
    r = render_for(scr, sid, rec)
    s = scr.sentences[sid]
    a_, b_ = trim_of(s)
    pk = peak_info(r.get("meta"))
    if not float(s.get("gain_db") or 0) and not a_ and b_ is None:
        return {"path": D["rel"](r["wav"]), "which": which, "n": v["n"] if v else None, "trim_in": 0.0, **pk}
    y, sr = sc.read(r["wav"])
    y, cut = apply_trim(y, sr, s)
    out, spans = sc.bus_limit(y[:, :2] * 10 ** (float(s.get("gain_db") or 0) / 20), sr)   # 和逐句导出一样：增益推过上限的地方限幅
    cd = _cache_dir(scr)
    olds = sorted(cd.glob(f"_listen_{sid}_*.wav"), key=lambda f: f.stat().st_mtime)
    for old in olds[:-3]:   # 留最近几个：A/B 两边可能都在用
        try:
            old.unlink()
        except OSError:
            pass
    f = cd / f"_listen_{sid}_{int(time.time() * 1000) % 10**9}.wav"
    sc.write(f, out, sr)
    return {"path": D["rel"](f), "which": which, "n": v["n"] if v else None, "trim_in": round(cut, 4), **pk, "limit_spans": spans}


JUMP_DB = 18.0   # 相邻两句的最终语音电平差超过这个就提示（距离远近本身能差 15 dB 左右，所以取得宽一些）


def level_report(scr: S.Script) -> dict:
    """音量需要留意的句子（12-03 用户定：像「过响」一样提示，导出前让用户确认，不拦）。
    只读已经生成过的成品的记录，不渲染；没生成过的句子计数，导出时再看。"""
    items, pending, prev, prev_tag = [], 0, None, ""
    for i, s in enumerate(scr.ordered()):
        if not s.get("file"):   # 「相邻」跳过还没放音频的空位（和网页剧本条同一规则）
            continue
        rec, _, _ = which_recipe(scr, s["id"])
        mj = _cache_dir(scr) / f"{S.cache_key(rec)}.json"
        try:
            m = json.loads(mj.read_text(encoding="utf-8")) or {}   # 成品旁边的 <key>.json：处理链的记录在第一层
        except Exception:   # noqa: BLE001
            m = None
        if m is None:
            pending += 1
            prev = None
            continue
        tag = f"第 {i + 1} 句（{s.get('match') or s['id']}）"
        if m.get("too_quiet"):
            items.append({"sid": s["id"], "kind": "quiet", "msg": f"{tag}几乎没有声音（语音电平低于 {sc.QUIET_DB:.0f} dBFS），没有做统一响度"})
        elif m.get("level_short_db"):
            items.append({"sid": s["id"], "kind": "short",
                          "msg": f"{tag}太轻：统一响度最多补 {sc.MAX_BOOST_DB:.0f} dB，还差 {float(m['level_short_db']):.1f} dB"})
        lv = m.get("level")
        cur = None if lv is None else float(lv) + float(s.get("gain_db") or 0)
        if cur is not None and prev is not None and abs(cur - prev) > JUMP_DB:
            items.append({"sid": s["id"], "kind": "jump", "msg": f"{tag}比{prev_tag}{'响' if cur > prev else '轻'} {abs(cur - prev):.0f} dB"})
        prev, prev_tag = cur, f"第 {i + 1} 句"
    return {"items": items, "pending": pending}


def peak_info(meta: dict | None) -> dict:
    """单句整句压低（finish 的削波保护）给网页看：{"peak_db": 压低多少 dB}；旧缓存只有布尔时 peak_db = None、peak_scaled = True。"""
    m = meta or {}
    q = {"too_quiet": bool(m.get("too_quiet")), "level_short_db": m.get("level_short_db")}   # 几乎没声音没补（R6）/ 补到上限还差多少（P1-5）
    if m.get("peak_scaled_db") is not None:
        return {"peak_scaled": float(m["peak_scaled_db"]) > 0, "peak_db": float(m["peak_scaled_db"]), **q}
    return {"peak_scaled": bool(m.get("peak_scaled")), "peak_db": None, **q}


# --------------------------------------------------------------------------- #
# 导出（后台线程；导出中锁住编辑）
# --------------------------------------------------------------------------- #
EXPORT = {"busy": False, "script": None, "i": 0, "n": 0, "phase": "", "error": "", "result": None}


EXPORT_SR = 48000   # 导出固定 48 kHz（内部本来就是 48 kHz）
EXPORT_SUBTYPES = {"PCM_24": "24 bit", "FLOAT": "32 bit 浮点", "PCM_16": "16 bit"}   # 默认 24 bit；16 bit 加 TPDF 抖动


def formats(scr: S.Script) -> dict:
    """各句输入的格式（只作信息显示；导出一律 48 kHz，见 EXPORT_SR）。"""
    import soundfile as sf

    fm = {}
    for s in scr.ordered():
        p = input_path(s.get("file"))
        if not p:
            continue
        try:
            info = sf.info(str(p))
            sr, sub = int(info.samplerate), str(info.subtype)
        except Exception:
            x, sr = sc.read(p)
            sub = "PCM_24"
        fm[s["id"]] = {"sr": max(sr, 48000) if sr < 44100 else sr, "subtype": sub if sub in ("PCM_16", "PCM_24", "FLOAT") else "PCM_24"}
    kinds = sorted({(v["sr"], v["subtype"]) for v in fm.values()})
    return {"by": fm, "kinds": [{"sr": a, "subtype": b} for a, b in kinds]}


def _write_fmt(p: Path, y: np.ndarray, sr_from: int, sr: int, subtype: str) -> None:
    if sr != sr_from:   # 兜底：内部已经是 48 kHz，正常不会走到这里；万一重采样了，在最终采样率上再限一次幅（音频核查 P2-2）
        y = sc.resample(y, sr_from, sr)
        y, _ = sc.bus_limit(y, sr)
    if subtype == "PCM_16":   # TPDF 抖动 ±1 LSB；种子按文件名定，同一剧本两次导出逐位相同
        import zlib

        rng = np.random.default_rng(zlib.crc32(p.name.encode("utf-8")))
        y = y + (rng.random(y.shape) - rng.random(y.shape)) / 32768.0
    sc.require_finite(y, f"要导出的 {p.name} ")   # 音频核查 P1-7
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(p), y, sr, subtype=subtype)
    except TypeError:
        sc.write(p, y, sr)


def export(scr: S.Script, opts: dict) -> None:
    with _LOCK:
        if EXPORT["busy"]:
            raise S.ScriptError("已经在导出了")
        EXPORT.update({"busy": True, "script": scr.dir.name, "i": 0, "n": len(scr.sentences), "phase": "准备", "error": "", "error_sid": None, "result": None})

    def run():
        try:
            def prog(i, n, s):
                EXPORT.update({"i": i + 1, "n": n, "phase": "渲染"})
            m = mix(scr, prog)
            EXPORT["phase"] = "写文件"
            sr_out = EXPORT_SR   # 固定 48 kHz：opts["sr"] 为了兼容还收，但不用
            sub = str(opts.get("subtype") or "PCM_24")
            if sub not in EXPORT_SUBTYPES:
                sub = "PCM_24"
            od = export_base(scr) / time.strftime("%Y-%m-%d_%H%M")   # 默认 exports/<剧本>/<时间>/，设置里可以换根目录
            k = 2
            base = od
            while od.exists():
                od = base.with_name(f"{base.name}_{k}")
                k += 1
            files = []
            name = S.safe_name(scr.state.get("name") or scr.dir.name)
            if opts.get("whole", True):
                f = od / f"{name}.wav"
                _write_fmt(f, m["y"], m["sr"], sr_out, sub)
                files.append(f)
            order = [s for s in scr.ordered() if s.get("file")]
            total = len(m["y"])
            each_spans: dict = {}
            for i, (s, sg) in enumerate(zip(order, m["segments"]) if (opts.get("each") or opts.get("aligned")) else []):
                sp = input_path(sg["file"])
                if sp is None:
                    raise BadAudio(f"第 {_pos(scr, s['id'])} 句（{s.get('match') or s['id']}）的音频 {_name(sg['file'])} 找不到：逐句 / 对齐的逐句要读原音频"
                                   "（只导整段时用缓存里的成品就行）", s["id"])
                try:
                    y, s_sr = sc.read(sp)
                except Exception as e:   # noqa: BLE001
                    raise BadAudio(f"第 {_pos(scr, s['id'])} 句（{s.get('match') or s['id']}）的音频 {sp.name} 读不了：{bad_reason(sp, e)}", s["id"]) from e
                if y.shape[1] == 1:
                    y = np.repeat(y, 2, axis=1)
                if s_sr != m["sr"]:   # 先换到整段的采样率：对齐逐句的长度、起点和整段一致（音频核查 P2-1），限幅也在最终采样率上（P2-2）
                    y, s_sr = sc.resample(y, s_sr, m["sr"]), m["sr"]
                y, _ = apply_trim(y, s_sr, s)
                y = y[:, :2] * 10 ** (float(s.get("gain_db") or 0) / 20)
                nm = f"{i + 1:03d}_{S.safe_name(Path(s['file']).stem)}"
                if opts.get("each") or opts.get("aligned"):   # 增益最多 +18 dB：写之前和整段一样限幅（以前没有，超过 0 dBFS 会削波）
                    y, sp_ = sc.bus_limit(y, s_sr)
                if opts.get("each"):
                    f = od / "逐句" / f"{nm}.wav"
                    _write_fmt(f, y, s_sr, sr_out, sub)
                    files.append(f)
                    if sp_:
                        each_spans[f"逐句/{f.name}"] = sp_
                if opts.get("aligned"):
                    z = np.zeros((total, 2))
                    p0 = int(round((sg["start"] + m["offset"]) * s_sr))
                    z[p0: p0 + len(y)] = y[: total - p0]
                    f = od / "对齐逐句" / f"{nm}.wav"
                    _write_fmt(f, z, s_sr, sr_out, sub)
                    files.append(f)
                    if sp_:
                        each_spans[f"对齐逐句/{f.name}"] = [[round(a + sg["start"] + m["offset"], 3), round(b + sg["start"] + m["offset"], 3)] for a, b in sp_]
            if opts.get("table"):
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(["序号", "开始(s)", "结束(s)", "文件", "台词", "版本", "增益(dB)"])
                for i, (s, sg) in enumerate(zip(order, m["segments"])):
                    a = sg["start"] + m["offset"]
                    cell = lambda t: ("'" + t) if t[:1] in ("=", "+", "-", "@", "\t", "\r") else t   # Excel 不当公式（核查 N10）
                    w.writerow([i + 1, f"{a:.3f}", f"{a + sg['length']:.3f}", cell(str(s["file"] or "")), cell(s.get("text") or ""),
                                f"v{sg['n']}" if sg["n"] else "当前设置", s.get("gain_db") or 0])
                f = od / f"{name}_时间表.csv"
                f.write_text("﻿" + buf.getvalue(), encoding="utf-8")
                files.append(f)
            rec = {"script": scr.state.get("name"), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sr": sr_out, "subtype": sub,
                   "renderer": sc.RENDERER_VERSION, "log_group": scr.groups[-1]["g"] if scr.groups else 0,
                   "limit_spans": m["limit_spans"], "limit_spans_each": each_spans,
                   "sentences": [{"id": sg["id"], "start": sg["start"], "version": sg["n"], "which": sg["which"],
                                  "recipe": which_recipe(scr, sg["id"])[0]} for sg in m["segments"]]}
            (od / "设置记录.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            EXPORT["result"] = {"dir": ref_of(od), "abs": str(od.resolve()), "files": [ref_of(f) for f in files], "limit_spans": m["limit_spans"],
                                "limit_each": sum(len(v) for v in each_spans.values()), "limit_each_files": len(each_spans),
                                "sr": sr_out, "subtype": sub, "slots": m.get("slots", 0)}
            EXPORT["phase"] = "完成"
        except (Exception, SystemExit) as e:   # noqa: BLE001  SystemExit：核查 N4
            EXPORT["error"] = str(e) or type(e).__name__
            EXPORT["error_sid"] = getattr(e, "sid", None)
            EXPORT["phase"] = "失败"
        finally:
            EXPORT["busy"] = False

    threading.Thread(target=run, daemon=True).start()


# --------------------------------------------------------------------------- #
# 写作格式 v2 → 剧本
# --------------------------------------------------------------------------- #
def speech_span(p: Path) -> tuple[float, float, float]:
    x, sr = sc.read(p)
    ph = mo.phrases(x, sr)
    dur = len(x) / sr
    return (ph[0][0], ph[-1][1], dur) if ph else (0.0, dur, dur)


def _dist3(a: dict, k: dict) -> float:
    import math

    def xyz(az, el, d):
        d = 1.0 if d is None else float(d)
        az, el = math.radians(float(az or 0)), math.radians(float(el or 0))
        return (d * math.sin(az) * math.cos(el), d * math.cos(az) * math.cos(el), d * math.sin(el))
    if (a or {}).get("mode") in ("R", "L"):
        a = {**a, "az": 90 if a["mode"] == "R" else -90}
    p, q = xyz(a.get("az"), a.get("el"), a.get("dist")), xyz(k.get("az"), k.get("el"), k.get("dist"))
    return math.dist(p, q)


IMPORT_FIELDS = ("pos", "text", "label", "start", "room", "dist_atten", "gain_db")
FIELD_NAMES = {"pos": "路径", "text": "文字", "label": "标签", "start": "开始时间", "room": "房间混响", "dist_atten": "距离衰减", "gain_db": "增益"}


def _clips_of(doc: dict) -> list[dict]:
    if isinstance(doc.get("clips"), list):
        return doc["clips"]
    return [{"match": "*", "label": doc.get("title", ""), "keys": doc.get("keys"), "sway": doc.get("sway")}] if doc.get("keys") else []


def _pose_frame(doc: dict) -> tuple[str, str]:
    pose = str((doc.get("listener") or {}).get("pose", "upright")).strip().lower()
    return pose, str(doc.get("frame") or ("world" if pose != "upright" else "head")).strip().lower()


def _cur_fields(s: dict) -> dict:
    ov = s.get("ov") or {}
    return {"pos": ov.get("pos"), "text": s.get("text") or "", "label": s.get("label") or "", "start": s.get("start"),
            "room": (ov.get("room") or {}).get("room"), "dist_atten": (ov.get("dist_atten") or {}).get("dist_atten"),
            "gain_db": float(s.get("gain_db") or 0)}


def _same_pos(a, b) -> bool:
    """两个位置设置是否相同（容许导出时的取整：时间 0.01 s、角度 0.1°、距离 1 mm）。"""
    if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
        return True
    if not (isinstance(a, dict) and isinstance(b, dict)) or a.get("mode") != b.get("mode"):
        return False
    ka, kb = ((x.get("path") or {}).get("keys") or [] for x in (a, b))
    if a.get("mode") != "path":
        ka, kb = [a], [b]
    if len(ka) != len(kb):
        return False
    for x, y in zip(sorted(ka, key=lambda k: k.get("t", 0)), sorted(kb, key=lambda k: k.get("t", 0))):
        for f, tol in (("t", 0.011), ("az", 0.15), ("el", 0.15), ("dist", 0.0015)):
            u, v = x.get(f), y.get(f)
            if (u is None) != (v is None) and not (f == "el" and abs(float(u or 0) - float(v or 0)) < tol):
                return False
            if u is not None and v is not None:
                d = float(u) - float(v)
                if f == "az":
                    d = S.wrap_az(d)
                if abs(d) > tol:
                    return False
        if (x.get("ease") or "ease") != (y.get("ease") or "ease"):
            return False
    return True


def _show(k: str, v) -> str:
    if v is None or v == "":
        return "（无）"
    if k == "pos":
        if v.get("mode") == "path" and v.get("path"):
            ks = sorted(v["path"].get("keys") or [], key=lambda k: k.get("t", 0))
            az = " → ".join(f"{S.wrap_az(k.get('az', 0)):.0f}°" for k in ks[:5]) + (" …" if len(ks) > 5 else "")
            return f"路径 {len(ks)} 帧（{az}）"
        if v.get("mode") in ("R", "L"):
            return "右 · 90°" if v["mode"] == "R" else "左 · −90°"
        return f"静止 {S.wrap_az(v.get('az') or 0):.0f}°"
    if k == "start":
        return f"{float(v):.2f} s"
    if k == "gain_db":
        return f"{float(v):+.1f} dB"
    return str(v)


def _compile_pos(c: dict, info: dict, pose: str, frame: str, field, explain: list | None = None) -> tuple[dict | None, list]:
    if not c.get("keys"):
        return None, []
    path, w = mo.compile_clip(c.get("keys"), info, pose, frame, field, c.get("sway"), str(c.get("label") or c.get("match") or ""),
                              explain=explain)
    return {"mode": "path", "az": 90, "dist": None, "el": None, "path": path}, w


def pos_numbers(pos: dict | None, meta: list | None = None, full: bool = False) -> dict | None:
    """位置设置 → 编译后的数字（给 Agent 核对：词表达意图，数字看实际结果）。方位：度，正 = 右，0 = 正前；
    路径的 az 是展开后的值（看累计转了多少），起点 / 终点另给 −180…180 的值。full = 逐帧；meta = compile_clip 的 explain。"""
    if not pos:
        return None
    r1 = lambda v, n=1: None if v is None else round(float(v), n)
    if pos.get("mode") == "path" and (pos.get("path") or {}).get("keys"):
        ks = sorted(pos["path"]["keys"], key=lambda k: k.get("t", 0))
        pt = lambda k: {"az": r1(S.wrap_az(k.get("az", 0))), "el": r1(k.get("el") or 0), "dist": r1(k.get("dist"), 2)}
        els = [float(k.get("el") or 0) for k in ks]
        ds = [float(k["dist"]) for k in ks if k.get("dist") is not None]
        out = {"mode": "path", "frames": len(ks), "t0": r1(ks[0].get("t", 0), 2), "t1": r1(ks[-1].get("t", 0), 2),
               "start": pt(ks[0]), "end": pt(ks[-1]), "az_net": r1(float(ks[-1].get("az", 0)) - float(ks[0].get("az", 0)), 0),
               "el_range": [r1(min(els)), r1(max(els))], "dist_range": [r1(min(ds), 2), r1(max(ds), 2)] if ds else None}
        if full:
            mm = meta if meta is not None and len(meta) == len(pos["path"]["keys"]) else None
            order = sorted(range(len(pos["path"]["keys"])), key=lambda j: pos["path"]["keys"][j].get("t", 0))
            out["keys"] = [{"t": r1(pos["path"]["keys"][j].get("t", 0), 2), **pt(pos["path"]["keys"][j]), "az_raw": r1(pos["path"]["keys"][j].get("az", 0)),
                            "ease": pos["path"]["keys"][j].get("ease"), **({"m": mm[j]} if mm else {})} for j in order]
        return out
    m = pos.get("mode")
    az = 90 if m == "R" else -90 if m == "L" else pos.get("az")
    return {"mode": "static", "az": r1(S.wrap_az(az if az is not None else 90)), "el": r1(pos.get("el") or 0), "dist": r1(pos.get("dist"), 2)}


def _start_pos(pos: dict | None) -> dict | None:
    """一句开头时声源的位置（给建议空闲用）。"""
    if not pos:
        return None
    if pos.get("mode") == "path" and (pos.get("path") or {}).get("keys"):
        k0 = sorted(pos["path"]["keys"], key=lambda k: k.get("t", 0))[0]
        return {"az": k0.get("az", 0), "el": k0.get("el") or 0, "dist": k0.get("dist") or 1.0}
    if pos.get("mode") in ("R", "L"):
        pos = {**pos, "az": 90 if pos["mode"] == "R" else -90}
    return S.end_pos({**S.DEFAULTS, **pos})


def suggest_gap(d: float) -> float:
    """建议空闲：基本停顿 0.8 s + 移动距离 ÷ 0.5 m/s，限制在 0.3–6 s（和导入时不写 gap 的默认算法一致）。"""
    return min(6.0, max(0.3, 0.8 + d / 0.5))


def gap_hints(seq: list[tuple[str, dict | None, float | None]]) -> list[str]:
    """seq：按剧本顺序的 (名字, 位置设置, 写明的 gap)。写明的空闲比移动需要的短很多时给提示（不改）。"""
    out, prev = [], None
    for name, pos, gap in seq:
        st = _start_pos(pos)
        if prev is not None and st is not None and gap is not None:
            d = _dist3(prev, st)
            sug = suggest_gap(d)
            if d >= 0.4 and gap + 0.6 < sug:
                out.append(f"{name} 前的空闲 {gap:.1f} s：声源要从上一句结尾移动约 {d:.1f} m 到这一句开头，按走动速度约需 {sug:.1f} s，"
                           "听起来可能偏赶（觉得赶可以在剧本条上把这句往后拖）")
        if pos:
            prev = S.end_pos({**S.DEFAULTS, **pos})
    return out


def alt_hints(name: str, clip: dict, pose: str, frame: str, field, alts: list[str]) -> list[str]:
    """这一段的路径换到各个备选上是否还成立（短句锚点只对一个音频成立）。只提示，不拦。"""
    out = []
    if not (clip or {}).get("keys"):
        return out
    doc = {"format": mo.FORMAT, "version": 2, "listener": {"pose": pose}, "frame": frame,
           "clips": [{k: v for k, v in clip.items() if k in ("match", "label", "keys", "sway")}]}
    for a in alts:
        p = input_path(a)
        if p is None:
            continue
        info = {**mo.audio_info(D["decodable"](p)), "file": Path(a).name}
        chk = mo.validate_doc(doc, lambda i, c: info, field)
        if chk["errors"]:
            out.append(f"{name}：备选 {Path(a).name} 用这段路径会出错（{chk['errors'][0]['msg']}），换成它时会被拒绝")
    return out


def writing_plan(scr: S.Script, doc, files: list[str], field: dict | None) -> dict:
    """校验 + 对照：每段先按 match、再按文件对上已有的句子（更新），对不上的新建。有错误就不往下算。"""
    clips = _clips_of(doc) if isinstance(doc, dict) else []
    by_match = {str(x.get("match") or "").strip().lower(): sid for sid, x in scr.sentences.items() if x.get("match") and x.get("match") != "*"}
    n_use: dict = {}
    for x in scr.sentences.values():
        if x.get("file"):
            n_use[x["file"]] = n_use.get(x["file"], 0) + 1
    by_file = {x.get("file"): sid for sid, x in scr.sentences.items() if x.get("file") and n_use[x["file"]] == 1}   # 共用的文件不拿来猜
    used = {x.get("file") for x in scr.sentences.values()}
    plan, taken = [], set()
    for i, c in enumerate(clips if isinstance(clips, list) else []):
        if not isinstance(c, dict):
            plan.append({"i": i, "sid": None, "file": None, "alts": []})
            continue
        pat = str(c.get("match") or "*")
        sid = by_match.get(pat.strip().lower()) if pat != "*" else None
        cands = sorted((f for f in files if mo._match(pat, Path(f).stem)), key=lambda f: Path(f).name)
        if sid is None:
            sid = next((by_file[f] for f in cands if f in by_file and by_file[f] not in taken), None)
        if sid is not None and sid not in taken:
            taken.add(sid)
            plan.append({"i": i, "sid": sid, "file": scr.sentences[sid].get("file"), "alts": []})
        else:
            free = [f for f in cands if f not in used]
            used.update(free)
            plan.append({"i": i, "sid": None, "file": free[0] if free else None, "alts": free[1:]})
    infos: dict = {}

    def info_for(i, c):
        f = plan[i]["file"] if i < len(plan) else None
        p = input_path(f) if f else None
        if p is None:
            return None
        if f not in infos:
            infos[f] = {**mo.audio_info(D["decodable"](p)), "file": Path(f).name}
        return infos[f]
    chk = mo.validate_doc(doc, info_for, field)
    if chk["errors"]:
        return {"ok": False, **chk, "feedback": mo.feedback_for_ai(chk)}
    pose, frame = _pose_frame(doc)
    rows = []
    for pl in plan:
        c = clips[pl["i"]]
        row = {"i": pl["i"], "match": str(c.get("match") or "*"), "label": str(c.get("label") or c.get("text") or ""), "sid": pl["sid"],
               "file": pl["file"], "alts": pl["alts"], "fields": []}
        if pl["sid"]:
            s = scr.sentences[pl["sid"]]
            cur = _cur_fields(s)
            snap = s.get("imported")
            new = {}
            info = info_for(pl["i"], c)
            if c.get("keys") and info is not None:
                new["pos"] = _compile_pos(c, info, pose, frame, field)[0]
            for k, ck in (("text", "text"), ("label", "label"), ("room", "room"), ("dist_atten", "dist_atten"), ("gain_db", "gain")):
                if ck in c:
                    new[k] = float(c[ck]) if k in ("room", "dist_atten", "gain_db") else str(c[ck])
            if c.get("start") is not None:
                new["start"] = round(float(c["start"]), 3)
            elif c.get("gap") is not None:
                order = [x["id"] for x in scr.ordered()]
                k = order.index(pl["sid"])
                if k > 0:   # 停顿的算法和 set_params 的 timing 一样：上一句说完 → 这一句开口（去掉首尾静音、按裁剪）
                    prev = scr.sentences[order[k - 1]]
                    pb = _speech_bounds(prev)[1]
                    a0 = _speech_bounds(s)[0]
                    new["start"] = round(float(prev.get("start") or 0) + pb + float(c["gap"]) - a0, 3)
            for k, v in new.items():
                if json.dumps(v, sort_keys=True) == json.dumps(cur[k], sort_keys=True) or (k == "pos" and _same_pos(v, cur[k])):
                    continue
                if k in ("start", "room", "dist_atten", "gain_db") and cur[k] is not None and abs(float(v) - float(cur[k])) < (0.011 if k == "start" else 1e-6):
                    continue   # 导出时取整到 0.01 s，导回来不算改动
                if snap is None:
                    manual = cur[k] not in (None, "", 0, 0.0)
                elif k == "pos":
                    manual = not _same_pos(cur[k], snap.get(k))
                else:
                    manual = json.dumps(cur[k], sort_keys=True) != json.dumps(snap.get(k), sort_keys=True)
                row["fields"].append({"k": k, "name": FIELD_NAMES[k], "old": _show(k, cur[k]), "new": _show(k, v), "manual": manual,
                                      # 开始时间、已有的台词（AI 常顺手翻译或改写）默认不勾
                                      "on": not manual and k != "start" and not (k == "text" and str(cur[k] or "").strip()),
                                      **({"v": v} if k == "start" else {})})
            row["kind"] = "update" if row["fields"] else "same"
        else:
            row["kind"] = "new"
        rows.append(row)
    # 提示：备选换上去路径是否成立；写明的空闲是否够走动（只提示，不改）
    hints = []
    seq = []
    for row in rows:
        c = clips[row["i"]]
        info = info_for(row["i"], c)
        pos = _compile_pos(c, info, pose, frame, field)[0] if (c.get("keys") and info is not None) else None
        alts = row["alts"] if not row["sid"] else [a for a in (scr.sentences[row["sid"]].get("alts") or [])]
        hints += alt_hints(row["match"], c, pose, frame, field, alts)
        seq.append((row["match"], pos, float(c["gap"]) if c.get("gap") is not None else None))
    hints += gap_hints(seq)
    chk = {**chk, "warnings": list(chk["warnings"]) + hints}
    hit = {r["sid"] for r in rows if r["sid"]}
    orphans = [{"sid": sid, "label": x.get("label") or x.get("text") or Path(x.get("file") or sid).stem}
               for sid, x in scr.sentences.items() if sid not in hit] if hit else []
    return {"ok": True, **chk, "rows": rows, "orphans": orphans, "reimport": bool(hit), "title": str(doc.get("title") or "")}


def import_writing(scr: S.Script, doc: dict, files: list[str], field: dict | None, picks: dict | None = None) -> dict:
    """写作格式导入。先校验（有错整份不导入）；对上已有句子时先返回对照表，带 picks（{段号: [字段]}）再调用才写入。
    全部是新句子时直接写入。一次导入是一个更改组。"""
    pl = writing_plan(scr, doc, files, field)
    if not pl["ok"]:
        return pl
    if pl["reimport"] and picks is None:
        return {**pl, "need_confirm": True}
    picks = {int(k): set(v) for k, v in (picks or {}).items()}
    clips = _clips_of(doc)
    pose, frame = _pose_frame(doc)
    order = scr.ordered()
    if order:
        last = order[-1]
        lp = input_path(last.get("file"))
        _, b, _ = speech_span(lp) if lp else (0.0, 0.0, 0.0)
        t_end = float(last.get("start", 0)) + b
    else:
        t_end = None
    changes, made, updated, warns = [], [], [], list(pl["warnings"])
    prev_end = S.end_pos(scr.resolve(order[-1]["id"])) if order else None
    nxt = int(scr.state.get("next_sid") or 1)
    for row in pl["rows"]:
        c = clips[row["i"]]
        if row["sid"]:
            want = picks.get(row["i"], set())
            if not want:
                continue
            sid, s = row["sid"], scr.sentences[row["sid"]]
            p = input_path(s.get("file"))
            info = mo.audio_info(D["decodable"](p)) if p else None
            snap = dict(s.get("imported") or _cur_fields(s))
            cur = _cur_fields(s)
            vals = {}
            if "pos" in want and info is not None:
                vals["pos"] = _compile_pos(c, info, pose, frame, field)[0]
                changes.append((["sentences", sid, "writing"], {"clip": c, "pose": pose, "frame": frame}))
            for k, ck in (("text", "text"), ("label", "label")):
                if k in want:
                    vals[k] = str(c.get(ck) or "")
            for k, ck in (("room", "room"), ("dist_atten", "dist_atten"), ("gain_db", "gain")):
                if k in want:
                    vals[k] = float(c[ck])
            if "start" in want:
                f = next((x for x in row["fields"] if x["k"] == "start"), None)
                if f:
                    vals["start"] = float(f["v"])
            for k, v in vals.items():
                if k == "pos":
                    changes.append((["sentences", sid, "ov", "pos"], v))
                elif k == "room":   # 写作格式只带空间量：房间种类沿用剧本默认（同一组整体覆盖）
                    changes.append((["sentences", sid, "ov", k], {"room": v, "room_ir": (scr.state.get("defaults") or {}).get("room_ir") or sc.ROOM_IR_DEFAULT}))
                elif k == "dist_atten":
                    changes.append((["sentences", sid, "ov", k], {k: v}))
                else:
                    changes.append((["sentences", sid, k], v))
                snap[k] = v
            for k in IMPORT_FIELDS:   # 没选的项保持「导入时的值」不变，下次还能看出是否手动改过
                snap.setdefault(k, cur[k])
            changes.append((["sentences", sid, "imported"], snap))
            if not s.get("match") and row["match"] != "*":
                changes.append((["sentences", sid, "match"], S.clean_match(row["match"], 80)))
            updated.append(sid)
            continue
        main, alts = row["file"], row["alts"]
        p = input_path(main)
        a, b, dur = speech_span(p) if p else (0.0, 0.0, 0.0)
        ov = {}
        path = None
        if p is not None and c.get("keys"):
            ov["pos"], _ = _compile_pos(c, mo.audio_info(D["decodable"](p)), pose, frame, field)
            path = ov["pos"]["path"]
        if c.get("start") is not None:
            start = float(c["start"])
        else:
            if c.get("gap") is not None:
                gap = float(c["gap"])
            else:   # 建议空闲 = 基本停顿 0.8 s + 声源要移动的距离 ÷ 0.5 m/s（限制在 0.3–6 s）
                gap = 0.8
                if path and prev_end is not None and path.get("keys"):
                    k0 = sorted(path["keys"], key=lambda k: k.get("t", 0))[0]
                    gap = min(6.0, max(0.3, 0.8 + _dist3(prev_end, k0) / 0.5))
            start = (t_end + gap - a) if t_end is not None else 0.0
        prev_end_before = prev_end
        prev_end = S.end_pos({**S.DEFAULTS, **(ov.get("pos") or {})}) if ov.get("pos") else prev_end
        if c.get("room") is not None:
            ov["room"] = {"room": float(c["room"]), "room_ir": (scr.state.get("defaults") or {}).get("room_ir") or sc.ROOM_IR_DEFAULT}
        if c.get("dist_atten") is not None:
            ov["dist_atten"] = {"dist_atten": float(c["dist_atten"])}
        sid = f"s{nxt}"
        nxt += 1
        pat = row["match"]
        stem = Path(main).stem if main else str(c.get("label") or pat)
        rec = {"id": sid, "file": main, "fp": S.fingerprint(p) if p else None, "alts": alts, "text": str(c.get("text") or ""),
               "label": str(c.get("label") or ""), "match": S.clean_match(pat, 80), "start": round(start, 3), "gain_db": float(c.get("gain") or 0),
               "ov": ov, "inherit_pos": prev_end_before, "seeds": {"bed": int(zlib.crc32(stem.encode("utf-8"))), "room": 7}, "selected": None,
               "writing": {"clip": c, "pose": pose, "frame": frame}}
        rec["imported"] = _cur_fields(rec)
        if main is None and c.get("keys"):
            rec["pending"] = True   # 拖入音频后再按 writing 编译路径
        changes.append((["sentences", sid], rec))
        made.append(sid)
        if p is None:
            rec["est"] = est_seconds(rec["text"]) if rec["text"] else 2.0
        t_end = start + (b if p else rec.get("est", 2.0))
    if made:
        changes.append((["next_sid"], nxt))
    title = pl["title"]
    if not changes:
        return {"ok": True, "made": [], "updated": [], "warnings": warns, "missing": [], "g": None}
    what = "、".join(x for x in (f"新建 {len(made)} 句" if made else "", f"更新 {len(updated)} 句" if updated else "") if x)
    g = scr.commit(f"{'重新' if pl['reimport'] else ''}导入写作格式「{title}」：{what}", changes)
    S.touch(scr)
    return {"ok": True, "made": made, "updated": updated, "warnings": warns, "ignored": pl["ignored"],
            "missing": [sid for sid in made if not scr.sentences[sid].get("file")], "g": g.get("g")}


def export_writing(scr: S.Script) -> tuple[dict, list[str]]:
    """剧本 → 写作格式 v2（给 AI 修改、或存档）。路径导入后没手动改过就用当初的写法（onset:2、left 等），
    改过或手动建的用数字（秒、az/el/dist）。返回 (文档, 提示)。"""
    notes: list[str] = []
    order = scr.ordered()
    poses = [((x.get("writing") or {}).get("pose") or "upright") for x in order if x.get("writing")]
    pose = max(set(poses), key=poses.count) if poses else "upright"
    frame = "world" if pose != "upright" else "head"
    clips, prev_end = [], None
    for x in order:
        sid = x["id"]
        st = scr.resolve(sid)
        cur = _cur_fields(x)
        w = x.get("writing")
        name = Path(x.get("file") or "").stem
        c = {"match": x.get("match") if x.get("match") not in (None, "", "*") else (name or sid)}
        if x.get("label"):
            c["label"] = x["label"]
        if x.get("text"):
            c["text"] = x["text"]
        p = input_path(x.get("file"))
        a, b, _ = speech_span(p) if p else (0.0, 2.0, 0.0)
        start = float(x.get("start") or 0)
        if prev_end is None:
            if abs(start) > 1e-3:
                c["start"] = round(start, 2)
        else:
            gap = round(start + a - prev_end, 2)
            if 0 <= gap <= 60:
                c["gap"] = gap
            else:
                c["start"] = round(start, 2)
        prev_end = start + b
        untouched = bool(w and (w.get("clip") or {}).get("keys")) and _same_pos(cur["pos"], (x.get("imported") or {}).get("pos"))
        espec, eok = easy_state(scr, sid)
        ec = (x.get("easy") or {}).get("clip")
        if eok and ec and pose == "upright":
            c["keys"] = ec["keys"]
            if ec.get("sway"):
                c["sway"] = ec["sway"]
            c.setdefault("label", V.describe(espec))
        elif untouched and (w.get("pose") or "upright") == pose:
            c["keys"] = w["clip"]["keys"]
            if w["clip"].get("sway"):
                c["sway"] = w["clip"]["sway"]
        elif st.get("mode") in ("R", "L"):
            c["keys"] = [{"at": "start", "where": "right-ear" if st["mode"] == "R" else "left-ear"}]
        else:   # 数字写法：秒 + az/el/dist；趴着时先换回现实方向（导入时会再换算成头部方向）
            src = sorted(st["path"]["keys"], key=lambda k: k.get("t", 0)) if st.get("mode") == "path" and (st.get("path") or {}).get("keys") \
                else [{"t": 0, "az": st.get("az") or 0, "el": st.get("el"), "dist": st.get("dist")}]
            ks = []
            for k0 in src:
                az, el = mo.to_world(float(k0.get("az") or 0), float(k0.get("el") or 0), pose)
                k = {"at": round(float(k0.get("t", 0)), 2) if len(src) > 1 else "start", "az": round(S.wrap_az(az), 1)}
                if abs(el) > 0.05 or k0.get("el") is not None:
                    k["el"] = round(el, 1)
                if k0.get("dist") is not None:
                    k["dist"] = round(float(k0["dist"]), 3)
                if k0.get("ease") and len(src) > 1:
                    k["ease"] = k0["ease"]
                ks.append(k)
            c["keys"] = ks
            if w and (w.get("clip") or {}).get("keys"):
                notes.append(f"{c['match']}：路径导入后手动改过，导出成了数字写法（秒 + 角度）")
        if cur["room"] is not None:
            c["room"] = cur["room"]
        if cur["dist_atten"] is not None:
            c["dist_atten"] = cur["dist_atten"]
        if cur["gain_db"]:
            c["gain"] = cur["gain_db"]
        clips.append(c)
    doc = {"format": mo.FORMAT, "version": 2, "title": scr.state.get("name") or scr.name, "listener": {"pose": pose}}
    if frame != ("world" if pose != "upright" else "head"):
        doc["frame"] = frame
    doc["clips"] = clips
    return doc, notes


def script_brief(scr: S.Script) -> str:
    """「复制给 AI」：写作说明 + 剧本里每个音频的时长与断句 + 当前剧本（写作格式），请 AI 在它上面修改。"""
    infos = []
    for x in scr.ordered():
        p = input_path(x.get("file"))
        if p is not None:
            try:
                infos.append({**mo.audio_info(D["decodable"](p)), "file": Path(x["file"]).name})
            except Exception:   # noqa: BLE001  读不了的音频：当作找不到
                infos.append({"file": _name(x["file"]), "match": x.get("match"), "missing": True})
        elif x.get("file"):   # 找不到的音频也列出来，免得 AI 不知道有这一句
            infos.append({"file": _name(x["file"]), "match": x.get("match"), "missing": True})
    doc, notes = export_writing(scr)
    return mo.brief_edit(infos, D["motion_field"](str((scr.state.get("defaults") or {}).get("bank") or "")), doc, notes)


def recompile_for(scr: S.Script, sid: str, p: Path, writing: dict | None = None) -> tuple[dict | None, str | None]:
    """换音频时：这句的路径来自写作格式、且导入后没手动改过 → 按新音频重新编译。返回 (新的 pos, 不能换的原因)。"""
    s = scr.sentences[sid]
    w = writing or s.get("writing")
    if not w or not (w.get("clip") or {}).get("keys"):
        return None, None
    cur = (s.get("ov") or {}).get("pos")
    snap = (s.get("imported") or {}).get("pos")
    if not s.get("pending") and not _same_pos(cur, snap):
        return None, None   # 手动改过路径：保留
    info = {**mo.audio_info(D["decodable"](p)), "file": p.name}
    field = D["motion_field"](scr.resolve(sid).get("bank") or "")
    doc = {"format": mo.FORMAT, "version": 2, "listener": {"pose": w.get("pose", "upright")}, "frame": w.get("frame", "head"),
           "clips": [{k: v for k, v in w["clip"].items() if k in ("match", "label", "keys", "sway")}]}
    chk = mo.validate_doc(doc, lambda i, c: info, field)
    if chk["errors"]:
        return None, "这句的路径是按写作格式写的，换成这个音频对不上：" + "；".join(e["msg"] for e in chk["errors"])
    return _compile_pos(w["clip"], info, w.get("pose", "upright"), w.get("frame", "head"), field)[0], None


def _ov_groups(s: dict, st: dict) -> list[str]:
    """这一句单独设定了哪几组（网页标「已改」）。和整段默认完全一样的不算（以前放音频时写的空音量轨道也会被当成「已改」）。"""
    d = st.get("defaults") or {}
    out = []
    for g, gv in (s.get("ov") or {}).items():
        if g != "pos" and isinstance(gv, dict) and gv and all(json.dumps(gv.get(k), sort_keys=True) == json.dumps(d.get(k), sort_keys=True) for k in gv):
            continue
        out.append(g)
    return sorted(out)


def fill_changes(scr: S.Script, sid: str, p: Path, extra_alts: list | None = None, keep_alt: bool = True) -> tuple[list, bool]:
    """给一句放进（或换）音频的改动：文件、指纹、备选，清空音量轨道和裁剪（都是按原来那条音频的时刻定的，套到别的音频上
    会截掉字或留空白；同一步里，撤销时一起回来）；路径来自写作格式且没手动改过就按新音频编译。
    新音频的短句不够写作格式用时抛 ScriptError（不换）。返回 (改动, 是否重新编译了路径)。"""
    s = scr.sentences[sid]
    f = ref_of(p)
    used = {x.get("file") for k, x in scr.sentences.items() if k != sid}
    alts = [a for a in (s.get("alts") or []) if a != f]
    if s.get("file") and s.get("file") != f and keep_alt:
        alts = [s["file"]] + alts
    alts += [a for a in (extra_alts or []) if a != f and a not in alts and a not in used]
    changes = [(["sentences", sid, "file"], f), (["sentences", sid, "fp"], S.fingerprint(p)),
               (["sentences", sid, "alts"], alts)]
    if "vol" in (s.get("ov") or {}):   # 去掉这一句自己的音量轨道（改回整段默认）；以前写一个空的 {"vol": []}，没调过音量的句子也显示「已改」
        changes.append((["sentences", sid, "ov", "vol"], None, False))
    if s.get("trim") and s.get("file") != f:
        changes.append((["sentences", sid, "trim"], None))
    spec, ok = easy_state(scr, sid)
    if spec and ok and spec.get("action") != "不动":   # 词表生成的路径、没手动改过：按新音频重新生成
        ch, _, _ = vocab_changes(scr, sid, {}, p)
        changes += ch
        if "pending" in s:
            changes.append((["sentences", sid, "pending"], None, False))
        return changes, True
    legacy = s["pending"] if isinstance(s.get("pending"), dict) and not s.get("writing") else None   # 旧版的空位记录
    pos, why = recompile_for(scr, sid, p, legacy)
    if why:
        raise S.ScriptError(why)
    if pos is not None:
        changes.append((["sentences", sid, "ov", "pos"], pos))
        changes.append((["sentences", sid, "imported"], {**(s.get("imported") or _cur_fields(s)), "pos": pos}))
        if legacy:
            changes.append((["sentences", sid, "writing"], legacy))
    if "pending" in s:
        changes.append((["sentences", sid, "pending"], None, False))
    return changes, pos is not None


# --------------------------------------------------------------------------- #
# 词表动作（简易模式的按钮、Agent 的词表层工具共用）
# --------------------------------------------------------------------------- #
def easy_state(scr: S.Script, sid: str) -> tuple[dict | None, bool]:
    """(这句的词表设置, 现在的路径是否仍是它生成的样子)。"""
    s = scr.sentences[sid]
    e = s.get("easy") or {}
    if not e.get("spec"):
        return None, False
    cur = (s.get("ov") or {}).get("pos")
    if e.get("pos") is None:
        return e["spec"], not s.get("file")
    return e["spec"], _same_pos(cur, e["pos"])


def easy_base(scr: S.Script, sid: str) -> dict:
    """改词表时没写的项沿用什么：有效的词表设置；否则当前位置（动态路径取起点）最近的词。"""
    spec, ok = easy_state(scr, sid)
    if spec and ok:
        return dict(spec)
    pos = scr.resolve(sid)
    if pos.get("mode") == "path" and (pos.get("path") or {}).get("keys"):
        k = sorted(pos["path"]["keys"], key=lambda k: k.get("t", 0))[0]
        return {**V.words_for(k.get("az", 0), k.get("el") or 0, k.get("dist") or 0.25), "action": "不动", "speed": "正常"}
    w = V.spec_from_pos({k: pos.get(k) for k in S.GROUPS["pos"]})
    return {k: v for k, v in (w or {}).items() if k in ("where", "height", "dist")} | {"action": "不动", "speed": "正常"}


def _clean_words(b: dict) -> dict:
    """words_for 偏得多时带「（52°）」：作为基础再用时换成数字。"""
    out = {}
    for k, v in b.items():
        if k in ("where", "height", "dist") and isinstance(v, str) and "（" in v:
            num = v.split("（", 1)[1].rstrip("）").replace("°", "").replace("m", "").strip()
            try:
                v = float(num)
            except ValueError:
                v = v.split("（", 1)[0]
        out[k] = v
    return out


def easy_describe(scr: S.Script, sid: str) -> dict:
    s = scr.sentences[sid]
    spec, ok = easy_state(scr, sid)
    res = scr.resolve(sid)
    pos = {k: res.get(k) for k in S.GROUPS["pos"]}
    if spec and ok:
        return {"text": V.describe(spec), "spec": spec, "custom": False, "pending": s.get("file") is None and spec.get("action") != "不动"}
    w = s.get("writing") or {}
    if w.get("clip") and not s.get("file"):
        n = len(w["clip"].get("keys") or [])
        return {"text": f"写作格式走位 {n} 帧（放进音频后编译）", "spec": None, "custom": True, "writing": w["clip"], "pending": True}
    if w.get("clip") and _same_pos((s.get("ov") or {}).get("pos"), (s.get("imported") or {}).get("pos")):
        return {"text": V.path_summary(pos) + "（写作格式）", "spec": None, "custom": True, "writing": w["clip"]}
    pn = preset_name(pos)
    if pn:
        return {"text": f"我的预设「{pn}」· " + V.path_summary(pos), "spec": None, "custom": True, "preset": pn}
    return {"text": V.path_summary(pos) + ("（自定义）" if pos.get("mode") == "path" else ""), "spec": None,
            "custom": pos.get("mode") == "path"}


PRESET_TAG = "我的预设："


def preset_pos(name: str) -> dict:
    """「我的预设」→ 这一句的位置（动态路径；标签记着预设名，Lite 和 Agent 读剧本时显示这个名字）。"""
    obj = (D.get("preset_of") or (lambda n: None))(name)
    if not obj or not obj.get("keys"):
        have = (D.get("preset_names") or (lambda: []))()
        raise V.VocabError(f"没有叫「{name}」的预设" + (f"；现有：{'、'.join(have)}" if have else "；还没有保存过预设"))
    keys = [{"t": float(k.get("t", 0)), "az": float(k.get("az", 0)), "el": float(k.get("el") or 0),
             "dist": None if k.get("dist") is None else float(k["dist"]), "ease": k.get("ease") or "ease"} for k in obj["keys"]]
    return {"mode": "path", "az": 90, "dist": None, "el": None,
            "path": {"time": "ratio" if obj.get("time") == "ratio" else "sec", "label": PRESET_TAG + str(name), "keys": keys, **({"sway": obj["sway"]} if obj.get("sway") else {})}}


def preset_name(pos: dict | None) -> str | None:
    lab = str(((pos or {}).get("path") or {}).get("label") or "") if (pos or {}).get("mode") == "path" else ""
    return lab[len(PRESET_TAG):] if lab.startswith(PRESET_TAG) else None


def vocab_changes(scr: S.Script, sid: str, spec: dict, p: Path | None = None) -> tuple[list, dict, list]:
    """一句按词表设置 → (改动, 规范后的 spec, 提示)。p：换音频时用新文件。词或动作不对时抛 VocabError。
    spec 里写 preset（「我的预设」的名字）时套用那条保存的路径（自定义路径，不留词表记录）。"""
    s = scr.sentences[sid]
    if spec.get("preset"):
        pos = preset_pos(str(spec["preset"]))
        return [(["sentences", sid, "ov", "pos"], pos), (["sentences", sid, "easy"], None)], {"preset": str(spec["preset"])}, []
    merged = V.normalize(spec, _clean_words(easy_base(scr, sid)))
    p = p or input_path(s.get("file"))
    dur = audio_meta(p).get("dur") if p else None
    b = V.build(merged, dur)
    warns: list = []
    if "static" in b:
        st = b["static"]
        pos = {"mode": "az", "az": st["az"], "el": st["el"], "dist": st["dist"], "path": None}
    elif p is not None:
        info = {**mo.audio_info(D["decodable"](p)), "file": p.name}
        field = D["motion_field"](scr.resolve(sid).get("bank") or "")
        pos, warns = _compile_pos(b["clip"], info, "upright", "head", field)
    else:
        pos = None   # 空位：等放进音频再编译
    if merged.get("times") is not None:   # 次数超出词表范围：按这个次数生成，但存成自定义路径（不留词表记录）
        if pos is None:
            raise V.VocabError("还没有音频：超过 3 的次数要等放进音频后才能生成")
        if pos.get("path"):
            pos = {**pos, "path": {**pos["path"], "label": V.describe(merged)}}
        return [(["sentences", sid, "ov", "pos"], pos), (["sentences", sid, "easy"], None)], merged, warns
    ch = [(["sentences", sid, "easy"], {"spec": merged, "clip": b.get("clip"), "pos": pos})]
    if pos is not None:
        ch.insert(0, (["sentences", sid, "ov", "pos"], pos))
    return ch, merged, warns


def resolve_sids(scr: S.Script, sids) -> list[str]:
    order = [x["id"] for x in scr.ordered()]
    if sids in (None, "all", "全部", "*"):
        return order
    if isinstance(sids, str):
        sids = [sids]
    bad = [x for x in sids if x not in scr.sentences]
    if bad:
        raise S.ScriptError(f"没有这些句子：{bad}（现有：{'、'.join(order)}）")
    return [x for x in order if x in set(sids)]


def vocab_apply(scr: S.Script, sids, spec: dict, preview: bool = False) -> dict:
    """多句一起：先全部算好并校验，有错整次不写入；preview 只返回前后对照。"""
    ids = resolve_sids(scr, sids)
    rows, errors, changes = [], [], []
    for sid in ids:
        before = easy_describe(scr, sid)["text"]
        try:
            ch, merged, w = vocab_changes(scr, sid, spec)
        except (V.VocabError, mo.MotionError) as e:
            errors.append({"sid": sid, "msg": str(e)})
            continue
        changes += ch
        newpos = next((c[1] for c in ch if list(c[0])[-1] == "pos"), None)
        rows.append({"sid": sid, "before": before, "after": f"我的预设「{merged['preset']}」" if merged.get("preset") else V.describe(merged), "warnings": w,
                     "num": pos_numbers(newpos),
                     "pending": scr.sentences[sid].get("file") is None and merged.get("action", "") not in ("", "不动")})
    if errors or not ids:
        return {"ok": False, "errors": errors or [{"sid": None, "msg": "没有句子"}], "rows": rows}
    label = (rows[0]["after"] if len(rows) == 1 else f"{len(rows)} 句：{rows[0]['after'] if spec.get('preset') else V.describe(V.normalize(spec, {}))}")[:70]
    if preview:
        return {"ok": True, "preview": True, "rows": rows, "label": label}
    g = scr.commit(f"词表：{label}", changes)
    S.touch(scr)
    return {"ok": True, "rows": rows, "g": g.get("g"), "label": label}


# --------------------------------------------------------------------------- #
# 参数层（Agent 的完整控制）：按保存时的组改，先全部校验，有错整次不写入
# --------------------------------------------------------------------------- #
GAIN_WORDS = {"小一点": -4.0, "正常": 0.0, "大一点": 4.0}
EQ_TYPES = ("bell", "lowshelf", "highshelf", "highpass", "lowpass")
PARAM_HELP = {
    "gain_db": "这句的音量：-18…18 dB，或 小一点 / 正常 / 大一点",
    "text": "台词（文字）", "label": "标签",
    "start": "在剧本里的开始时间（秒，≥ 0；一次只改一句）",
    "room": "空间量 0…1（null = 用剧本默认）。声源越近房间声越少，贴耳时约少 12 dB",
    "room_ir": "房间种类：air_office（实测办公室尾声，默认）/ synth（合成小房间）；和 room 是一组，改一项另一项沿用这句现在的值",
    "dist_atten": "远近音量差 0…1（null = 用剧本默认）",
    "vol": "音量轨道：[{t 秒, db −60…18, c 弯曲 −1…1 可省}]（[] = 清空，null = 用剧本默认）",
    "eq": "音色 EQ：{bands: [{type bell|lowshelf|highshelf|highpass|lowpass, f Hz, g dB, q}], on: true}（null = 用剧本默认）",
    "pos": "位置原始值：{mode: az, az, el, dist} 或 {mode: path, path: {time: sec|ratio, keys: [{t, az, el, dist, ease}]}}（null = 用剧本默认）",
    "script.bank": "HRTF 库（data/hrir 下的文件夹名）", "script.df_eq": "库均衡 0…1", "script.attack_ms": "起音淡入 0…200 ms",
    "script.release_ms": "句尾淡出 0…1000 ms", "script.room": "整段的空间量 0…1", "script.room_ir": "整段的房间种类 air_office / synth", "script.level_db": "统一响度：每句近耳语音电平对齐到的值，−40…−6 dBFS，或 off。不是 LUFS（A/B 播放条显示的整段积分响度通常比它低几 dB，两者不能直接换算）", "script.inherit": "once / follow / start",
}


def _num_in(v, lo: float, hi: float, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise S.ScriptError(f"{what} 应是数字，收到 {v!r}") from None
    if not (lo <= f <= hi):
        raise S.ScriptError(f"{what} 应在 {lo:g}…{hi:g} 之间，收到 {f:g}")
    return f


def _check_pos(v: dict) -> dict:
    if not isinstance(v, dict):
        raise S.ScriptError("pos 应是对象")
    m = v.get("mode")
    if m == "az":
        out = {"mode": "az", "az": S.wrap_az(_num_in(v.get("az", 90), -720, 720, "az")), "path": None,
               "el": None if v.get("el") is None else _num_in(v["el"], -90, 90, "el"),
               "dist": None if v.get("dist") is None else _num_in(v["dist"], 0.1, 3, "dist")}
        return out
    if m == "path":
        pth = v.get("path") or {}
        ks = pth.get("keys")
        if not isinstance(ks, list) or not ks:
            raise S.ScriptError("path.keys 应是非空列表")
        tm = pth.get("time", "sec")
        if tm not in ("sec", "ratio"):
            raise S.ScriptError("path.time 应是 sec 或 ratio")
        keys = []
        for i, k in enumerate(ks):
            if not isinstance(k, dict):
                raise S.ScriptError(f"path.keys[{i}] 应是对象")
            e = k.get("ease", "ease")
            if e not in ("ease", "linear", "in", "out", "hold"):
                raise S.ScriptError(f"path.keys[{i}].ease 应是 ease / linear / in / out / hold")
            keys.append({"t": _num_in(k.get("t", 0), 0, 3600 if tm == "sec" else 1, f"path.keys[{i}].t"),
                         "az": _num_in(k.get("az", 0), -3600, 3600, f"path.keys[{i}].az"),
                         "el": _num_in(k.get("el", 0) or 0, -90, 90, f"path.keys[{i}].el"),
                         "dist": None if k.get("dist") is None else _num_in(k["dist"], 0.1, 3, f"path.keys[{i}].dist"), "ease": e})
        ts = [k["t"] for k in keys]
        if ts != sorted(ts):
            raise S.ScriptError("path.keys 的 t 要按时间先后排")
        return {"mode": "path", "az": 90, "el": None, "dist": None, "path": {"time": tm, "label": str(pth.get("label") or ""), "keys": keys}}
    raise S.ScriptError("pos.mode 应是 az 或 path")


def params_apply(scr: S.Script, sids, values: dict, script: dict | None = None) -> dict:
    values = values or {}
    script = script or {}
    known = {"gain_db", "text", "label", "start", "room", "room_ir", "dist_atten", "vol", "eq", "pos"}
    bad = [k for k in values if k not in known]
    if bad:
        raise S.ScriptError(f"不认识的参数 {bad}；可用：{'、'.join(sorted(known))}")
    ids = resolve_sids(scr, sids) if values else []
    if "start" in values and len(ids) != 1:
        raise S.ScriptError("start（开始时间）一次只能改一句")
    ch, parts = [], []
    if "room_ir" in values and values["room_ir"] is not None and values["room_ir"] not in sc.ROOM_IR_CHOICES:
        raise S.ScriptError(f"room_ir 应是 {' / '.join(sc.ROOM_IR_CHOICES)}")
    for k, v in values.items():
        if k == "room_ir" and "room" in values:
            continue   # 和 room 一起处理（同一组）
        if k in ("room", "room_ir"):   # 空间量和房间种类是一组：改其中一项时另一项沿用这句现在的值
            for sid in ids:
                cur = scr.resolve(sid)
                if k == "room" and v is None and values.get("room_ir") is None:
                    ch.append((["sentences", sid, "ov", "room"], None, False))
                    continue
                amt = cur.get("room") or 0.0 if (k == "room_ir" or v is None) else _num_in(v, 0, 1, "room")
                rid = values.get("room_ir") or cur.get("room_ir") or sc.ROOM_IR_DEFAULT
                ch.append((["sentences", sid, "ov", "room"], {"room": amt, "room_ir": rid}))
            if "room" in values:
                parts.append("空间量" + (" 用默认" if values["room"] is None and values.get("room_ir") is None else f" {float(values['room'] or 0):.2f}"))
            if values.get("room_ir"):
                parts.append("房间 " + ("合成" if values["room_ir"] == "synth" else "办公室（实测）"))
            continue
        if k == "gain_db":
            g = GAIN_WORDS.get(str(v), None) if isinstance(v, str) else None
            g = g if g is not None else _num_in(v, -18, 18, "gain_db")
            ch += [(["sentences", sid, "gain_db"], g) for sid in ids]
            parts.append(f"音量 {g:+.0f} dB")
        elif k in ("text", "label"):
            ch += [(["sentences", sid, k], str(v or "")[:300]) for sid in ids]
            parts.append("台词" if k == "text" else "标签")
        elif k == "start":
            ch.append((["sentences", ids[0], "start"], round(_num_in(v, 0, 36000, "start"), 3)))
            parts.append(f"开始 {float(v):.2f} s")
        elif k == "dist_atten":
            for sid in ids:
                ch.append((["sentences", sid, "ov", k], None, False) if v is None else (["sentences", sid, "ov", k], {k: _num_in(v, 0, 1, k)}))
            parts.append("远近音量差" + (" 用默认" if v is None else f" {float(v):.2f}"))
        elif k == "vol":
            if v is None:
                ch += [(["sentences", sid, "ov", "vol"], None, False) for sid in ids]
            else:
                if not isinstance(v, list):
                    raise S.ScriptError("vol 应是列表 [{t, db}]")
                pts = [{"t": round(_num_in(p.get("t"), 0, 3600, "vol.t"), 3), "db": round(_num_in(p.get("db"), -60, 18, "vol.db"), 2),
                        **({"c": _num_in(p["c"], -1, 1, "vol.c")} if p.get("c") is not None else {})} for p in v]
                ch += [(["sentences", sid, "ov", "vol"], {"vol": sorted(pts, key=lambda p: p["t"])}) for sid in ids]
            parts.append("音量轨道")
        elif k == "eq":
            if v is None:
                ch += [(["sentences", sid, "ov", "eq"], None, False) for sid in ids]
            else:
                bands = []
                for i, b in enumerate((v or {}).get("bands") or []):
                    if b.get("type", "bell") not in EQ_TYPES:
                        raise S.ScriptError(f"eq.bands[{i}].type 应是 {' / '.join(EQ_TYPES)}")
                    bands.append({"type": b.get("type", "bell"), "f": _num_in(b.get("f", 1000), 10, 22000, f"eq.bands[{i}].f"),
                                  "g": _num_in(b.get("g", 0), -24, 24, f"eq.bands[{i}].g"), "q": _num_in(b.get("q", 0.71), 0.05, 30, f"eq.bands[{i}].q"),
                                  "on": True})
                ch += [(["sentences", sid, "ov", "eq"], {"eq": bands[:8], "eq_on": bool((v or {}).get("on", True))}) for sid in ids]
            parts.append("EQ")
        elif k == "pos":
            if v is None:
                ch += [(["sentences", sid, "ov", "pos"], None, False) for sid in ids]
            else:
                pv = _check_pos(v)
                ch += [(["sentences", sid, "ov", "pos"], pv) for sid in ids]
            ch += [(["sentences", sid, "easy"], None, False) for sid in ids if scr.sentences[sid].get("easy")]
            parts.append("位置原始值")
    sk = {"bank", "df_eq", "attack_ms", "release_ms", "level_db", "inherit", "room", "room_ir"}
    bad = [k for k in script if k not in sk]
    if bad:
        raise S.ScriptError(f"不认识的剧本设置 {bad}；可用：{'、'.join(sorted(sk))}")
    for k, v in script.items():
        if k == "bank":
            if not (ROOT / "data" / "hrir" / str(v)).is_dir():
                raise S.ScriptError(f"没有这个库：{v}")
            val = str(v)
        elif k == "df_eq":
            val = _num_in(v, 0, 1, "df_eq")
        elif k == "attack_ms":
            val = _num_in(v, 0, 200, "attack_ms")
        elif k == "release_ms":
            val = _num_in(v, 0, 1000, "release_ms")
        elif k == "level_db":
            val = "off" if v == "off" else _num_in(v, -40, -6, "level_db")
        elif k == "room":
            val = _num_in(v, 0, 1, "room")
        elif k == "room_ir":
            if v not in sc.ROOM_IR_CHOICES:
                raise S.ScriptError(f"room_ir 应是 {' / '.join(sc.ROOM_IR_CHOICES)}")
            val = str(v)
        else:
            if v not in S.INHERIT:
                raise S.ScriptError(f"inherit 应是 {' / '.join(S.INHERIT)}")
            ch.append((["inherit"], v))
            parts.append(f"承接 {v}")
            continue
        ch.append((["defaults", k], val))
        parts.append(f"{k} = {val}")
    if not ch:
        raise S.ScriptError("没有要改的")
    label = "、".join(parts)[:60] + (f"（{len(ids)} 句）" if len(ids) > 1 else "")
    g = scr.commit(label, ch)
    S.touch(scr)
    return {"ok": True, "g": g.get("g"), "label": label}


def write_clips(scr: S.Script, items: list, pose: str = "upright", frame: str | None = None) -> dict:
    """写作格式层：[{sid, clip: {keys, sway?, label?}}] → 按各句音频编译（校验同导入），有错整次不写入。"""
    frame = frame or ("world" if pose != "upright" else "head")
    errors, ch, rows = [], [], []
    for it in items or []:
        sid = str(it.get("sid") or "")
        if sid not in scr.sentences:
            errors.append({"sid": sid, "msg": "没有这一句"})
            continue
        clip = {k: v for k, v in (it.get("clip") or {}).items() if k in ("keys", "sway", "label")}
        s = scr.sentences[sid]
        p = input_path(s.get("file"))
        info = {**mo.audio_info(D["decodable"](p)), "file": p.name} if p else {"duration": 4.0, "phrases": [], "file": "（还没有音频）"}
        field = D["motion_field"](scr.resolve(sid).get("bank") or "")
        doc = {"format": mo.FORMAT, "version": 2, "listener": {"pose": pose}, "frame": frame, "clips": [{"match": sid, **clip}]}
        chk = mo.validate_doc(doc, lambda i, c: info, field)
        if chk["errors"]:
            errors += [{"sid": sid, "msg": e["msg"], "where": e.get("path")} for e in chk["errors"]]
            continue
        w = {"clip": {"match": s.get("match") or sid, **clip}, "pose": pose, "frame": frame}
        if p is None:
            ch += [(["sentences", sid, "pending"], w), (["sentences", sid, "writing"], w)]
            rows.append({"sid": sid, "pending": True, "warnings": chk.get("warnings") or []})
            continue
        ex: list = []
        pos, warns = _compile_pos(clip, info, pose, frame, field, ex)
        ch += [(["sentences", sid, "ov", "pos"], pos), (["sentences", sid, "writing"], w),
               (["sentences", sid, "imported"], {**(s.get("imported") or _cur_fields(s)), "pos": pos})]
        if s.get("easy"):
            ch.append((["sentences", sid, "easy"], None, False))
        rows.append({"sid": sid, "keys": len(pos["path"]["keys"]), "num": pos_numbers(pos, ex, full=True),
                     "warnings": warns + [w_["msg"] if isinstance(w_, dict) else w_ for w_ in chk.get("warnings") or []]})
    if errors or not rows:
        return {"ok": False, "errors": errors or [{"sid": None, "msg": "没有要写的"}],
                "feedback": "写作格式有问题，没有写入：\n" + "\n".join(f"- {e['sid']}：{e['msg']}" for e in errors)}
    label = f"写作格式：{'、'.join(r['sid'] for r in rows)}"[:60]
    g = scr.commit(label, ch)
    S.touch(scr)
    return {"ok": True, "g": g.get("g"), "rows": rows}


def ab_candidates(scr: S.Script, sid: str, specs: list) -> dict:
    """A / B 候选：按两组词表设置各渲染一个版本（不改剧本），放进版本列表；用户选了再按那一组提交。"""
    if sid not in scr.sentences or not input_path(scr.sentences[sid].get("file")):
        raise S.ScriptError("这一句不存在或还没有音频")
    if not isinstance(specs, list) or len(specs) != 2:
        raise S.ScriptError("要给两组设置（A、B）")
    rows = []
    for i, spec in enumerate(specs):
        ch, merged, w = vocab_changes(scr, sid, spec)
        pos = next(c[1] for c in ch if list(c[0])[-1] == "pos")
        rec = current_recipe(scr, sid)
        rec["settings"].update({k: pos.get(k) for k in S.GROUPS["pos"]})
        with D["render_lock"]:
            r = ensure_render(rec, scr)
        v = scr.add_version(sid, rec, r["key"], f"候选 {'AB'[i]}：{V.describe(merged)}", r["seconds"])
        rows.append({"label": "AB"[i], "n": v["n"], "spec": merged, "text": V.describe(merged), "output": wav_for(scr, v), "warnings": w})
    return {"ok": True, "sid": sid, "candidates": rows}


def est_seconds(text: str) -> float:
    """还没有音频时估一句的长度：按字数（耳语约每秒 6 个字），1.5–15 秒。"""
    n = len("".join(str(text or "").split()))
    return round(min(15.0, max(1.5, n / 6.0)), 2)


def add_slots(scr: S.Script, lines: list, after: str | None = None) -> dict:
    """先放台本：每行一个空位（台词、可选 match / 标签 / 停顿），接在末尾；按字数估长度排开，放进音频后按实际长度。
    after = 某一句的 id：插在它后面，后面的句子整体后移（编号不变）。"""
    if not isinstance(lines, list) or not lines:
        raise S.ScriptError("lines 应是非空列表，如 [{\"text\": \"……\", \"match\": \"P001\"}]")
    order = scr.ordered()
    later = []
    if after:
        if after not in scr.sentences:
            raise S.ScriptError(f"没有 {after} 这一句")
        i = next(k for k, x in enumerate(order) if x["id"] == after)
        a = order[i]
        am = audio_meta(input_path(a.get("file"))) if a.get("file") else {}
        t = float(a.get("start", 0)) + float(am.get("dur") or a.get("est") or est_seconds(a.get("text") or ""))
        prev = S.end_pos(scr.resolve(after))
        later = order[i + 1:]
    else:
        t = _end_time(scr) if order else None
        prev = S.end_pos(scr.resolve(order[-1]["id"])) if order else None
    t0 = t
    nxt = int(scr.state.get("next_sid") or 1)
    ch, made = [], []
    for i, ln in enumerate(lines[:500]):
        if isinstance(ln, str):
            ln = {"text": ln}
        if not isinstance(ln, dict):
            raise S.ScriptError(f"lines[{i}] 应是对象或文字")
        text = str(ln.get("text") or "")[:300]
        gap = float(ln["gap"]) if ln.get("gap") is not None else 0.8
        start = 0.0 if t is None else t + gap
        sid = f"s{nxt}"
        nxt += 1
        m = S.clean_match(ln.get("match")) or ""
        rec = {"id": sid, "file": None, "fp": None, "alts": [], "text": text, "label": str(ln.get("label") or "")[:80],
               "match": m or None, "start": round(start, 3), "gain_db": 0.0, "ov": {}, "inherit_pos": prev,
               "seeds": {"bed": int(zlib.crc32((m or sid).encode("utf-8"))), "room": 7}, "selected": None, "est": est_seconds(text)}
        ch.append((["sentences", sid], rec))
        made.append(sid)
        t = start + rec["est"]
    if later and t0 is not None:   # 插在中间：后面的句子整体后移，留出原来的停顿
        gap0 = max(0.0, float(later[0].get("start", 0)) - t0)
        shift = (t + gap0) - float(later[0].get("start", 0))
        if shift > 0:
            for x in later:
                ch.append((["sentences", x["id"], "start"], round(float(x.get("start", 0)) + shift, 3)))
    ch.append((["next_sid"], nxt))
    where = f"，插在 {after} 后面" if after else ""
    g = scr.commit(f"放入台本：{len(made)} 句（还没有音频）{where}", ch)
    S.touch(scr)
    return {"ok": True, "made": made, "g": g.get("g")}


_NAMED = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_\-]{0,23})\s*[:：]\s*(.*\S)\s*$")


def parse_lines(scr: S.Script, text: str) -> tuple[list, list]:
    """「写台词」：一行一句。「K1：台词」自己定名字；没写名字的按 L001、L002… 编号（接着剧本里已有的 L 编号）。
    返回 (行, 提示)。名字和已有的句子重名时照样加，但写进提示（批量加入音频时同名只填第一句）。"""
    have = {str(x.get("match") or "").lower() for x in scr.sentences.values() if x.get("match")}
    n = max([int(m.group(1)) for m in (re.fullmatch(r"L(\d+)", str(x.get("match") or "")) for x in scr.sentences.values()) if m] or [0])
    out, notes, seen = [], [], set()
    for raw in text.splitlines():
        if not raw.strip():
            continue
        m = _NAMED.match(raw)
        if m:
            name, line = m.group(1), m.group(2)
        else:
            n += 1
            name, line = f"L{n:03d}", raw.strip()
        if name.lower() in have or name.lower() in seen:
            notes.append(f"「{name}」重名了：批量加入音频时同名只填第一句")
        seen.add(name.lower())
        out.append({"text": line[:300], "match": name})
    return out[:500], notes[:10]


SPACING = {"紧凑": 0.7, "正常": 1.0, "从容": 1.4}


def respace(scr: S.Script, how: str) -> dict:
    """简易模式「重新排开」：按顺序首尾相接，停顿 = 建议值（基本 0.8 s + 移动距离 ÷ 0.5 m/s）× 紧凑 0.7 / 正常 1 / 从容 1.4。"""
    f = SPACING.get(how)
    if f is None:
        raise S.ScriptError(f"停顿应是 {' / '.join(SPACING)}")
    order = scr.ordered()
    if len(order) < 2:
        return {"ok": True, "label": "", "g": None}
    ch, prev_end_t, prev_pos = [], None, None
    for x in order:
        sid = x["id"]
        a, b = _speech_bounds(x)
        pos = (x.get("ov") or {}).get("pos") or {k: scr.resolve(sid).get(k) for k in S.GROUPS["pos"]}
        if prev_end_t is None:
            start = float(x.get("start") or 0)
        else:
            s0 = _start_pos(pos)
            d = _dist3(prev_pos, s0) if (prev_pos and s0) else 0.0
            gap = round(min(6.0, max(0.3, 0.8 + d / 0.5)) * f, 2)
            start = round(prev_end_t + gap - a, 3)
            if abs(start - float(x.get("start") or 0)) > 1e-3:
                ch.append((["sentences", sid, "start"], start))
        prev_end_t = start + b
        prev_pos = S.end_pos({**S.DEFAULTS, **(pos or {})})
    if not ch:
        return {"ok": True, "label": "", "g": None}
    g = scr.commit(f"重新排开（{how}）：{len(ch)} 句", ch)
    S.touch(scr)
    return {"ok": True, "label": g.get("label"), "g": g.get("g")}


def _speech_bounds(s: dict) -> tuple[float, float]:
    """一句在剧本里「开口」和「说完」的时刻（相对这一句的开始时间，秒）：音频去掉首尾静音、再按裁剪截；
    还没有音频的空位按估算长度。句间停顿、重新排开、太赶 / 重叠的检查都按这个算，口径一致。"""
    p = input_path(s.get("file"))
    if p is None:
        return 0.0, float(s.get("est") or est_seconds(s.get("text") or ""))
    am = audio_meta(p)
    dur = float(am.get("dur") or 0.0)
    a, b = am.get("speech") or [0.0, dur]
    tr = s.get("trim") or {}
    tin, tout = float(tr.get("in") or 0.0), float(tr.get("out") if tr.get("out") is not None else dur or b)
    on, off = max(float(a), tin), min(float(b), tout)
    return (on, off) if off > on else (tin, max(tin, tout))


def timing_apply(scr: S.Script, items: list, ripple: bool = True, preview: bool = False) -> dict:
    """批量改句间停顿 / 开始时间（给 Agent）：items = [{sid, gap} 或 {sid, start}]，整批是历史里的一步。
    gap = 上一句说完到这一句开口的空闲秒数（去掉首尾静音、按裁剪；第一句 = 剧本开头到它开口）；start = 开始时间（秒）。
    ripple（默认）：改一句时，后面的句子一起移同样的量，各自之间的停顿不变；否则只移这一句。
    按时间先后依次算，后面的项看到的是前面改过之后的位置。preview = 只算不写。没有 items 时只列出现在的停顿。"""
    order = [x["id"] for x in scr.ordered()]
    pos = {sid: i for i, sid in enumerate(order)}
    starts = {sid: float(scr.sentences[sid].get("start") or 0) for sid in order}
    bounds = {sid: _speech_bounds(scr.sentences[sid]) for sid in order}
    todo = []
    for i, it in enumerate(items or []):
        if not isinstance(it, dict):
            raise S.ScriptError(f"timing[{i}] 应是对象 {{sentence, gap}} 或 {{sentence, start}}")
        ids = resolve_sids(scr, [it.get("sid") or it.get("sentence")])
        if len(ids) != 1:
            raise S.ScriptError(f"timing[{i}]：要写一句的 id")
        has_g, has_s = it.get("gap") is not None, it.get("start") is not None
        if has_g == has_s:
            raise S.ScriptError(f"timing[{i}]（{ids[0]}）：gap 和 start 写一个")
        todo.append((pos[ids[0]], i, ids[0], "gap" if has_g else "start",
                     _num_in(it["gap"], -30, 600, "gap") if has_g else _num_in(it["start"], 0, 36000, "start")))
    if len({t[2] for t in todo}) != len(todo):
        raise S.ScriptError("同一句在 timing 里出现了不止一次")
    for k, _i, sid, kind, v in sorted(todo):   # 按时间先后
        if kind == "start":
            new = v
        else:
            on = bounds[sid][0]
            if k == 0:
                new = v - on
            else:
                prev = order[k - 1]
                new = starts[prev] + bounds[prev][1] + v - on
        new = round(new, 3)
        if new < 0:
            raise S.ScriptError(f"{sid} 的开始时间会变成 {new:.2f} s（小于 0），整批没有写入")
        d = new - starts[sid]
        for sid2 in (order[k:] if ripple else [sid]):
            starts[sid2] = round(starts[sid2] + d, 3)
    if not ripple:   # 只移了指定的句子：顺序可能变了，按新位置重排再算停顿
        order = sorted(order, key=lambda x: (starts[x], pos[x]))
    rows, warn = [], []
    for k, sid in enumerate(order):
        s = scr.sentences[sid]
        gap = round(starts[sid] + bounds[sid][0] - (starts[order[k - 1]] + bounds[order[k - 1]][1] if k else 0.0), 2)
        rows.append({"sid": sid, "match": s.get("match") or "", "start": starts[sid], "gap": gap,
                     "moved": abs(starts[sid] - float(s.get("start") or 0)) > 5e-4})
        if k and gap < -0.05:
            warn.append(f"{sid} 和上一句重叠 {-gap:.2f} s")
    ch = [(["sentences", sid, "start"], starts[sid]) for sid in order if abs(starts[sid] - float(scr.sentences[sid].get("start") or 0)) > 5e-4]
    out = {"ok": True, "rows": rows, "warnings": warn, "moved": len(ch)}
    if preview or not ch:
        return {**out, "preview": bool(preview), "label": ""}
    named = len(todo)
    label = f"句间停顿：改 {named} 处" + (f"，后面的句子跟着移（共移动 {len(ch)} 句）" if ripple and len(ch) > named else "")
    g = scr.commit(label, ch)
    S.touch(scr)
    return {**out, "g": g.get("g"), "label": label}


def checks(scr: S.Script) -> list[str]:
    """客观检查（给 Agent）：缺音频、停顿是否太赶、路径超出库的范围等。"""
    out, seq, empty = [], [], []
    for x in scr.ordered():
        sid = x["id"]
        p = input_path(x.get("file"))
        if not x.get("file"):
            empty.append(sid)
        elif p is None:
            out.append(f"{sid}：找不到音频文件 {x.get('file')}（缓存里有成品的照样能播放、能整段试听；要重新渲染、导出逐句时才需要它）")
        for a_ in x.get("alts") or []:
            if a_ and input_path(a_) is None:
                out.append(f"{sid}：找不到备选 {a_}")
        a, b = _speech_bounds(x) if (p is not None or not x.get("file")) else (0.0, 0.0)
        pos = (x.get("ov") or {}).get("pos") or {k: scr.resolve(sid).get(k) for k in S.GROUPS["pos"]}
        seq.append((str(x.get("match") or sid), pos, float(x.get("start") or 0) + a, float(x.get("start") or 0) + b))
    for (n0, p0, a0, b0), (n1, p1, a1, b1) in zip(seq, seq[1:]):
        e0 = S.end_pos({**S.DEFAULTS, **(p0 or {})}) if p0 else None
        s1 = _start_pos(p1)
        if not e0 or not s1:
            continue
        d = _dist3(e0, s1)
        gap = a1 - b0
        need = suggest_gap(d)
        if d >= 0.4 and gap + 0.6 < need:
            out.append(f"{n1} 前的停顿 {gap:.1f} s：声源要移动约 {d:.1f} m，建议约 {need:.1f} s，可能偏赶")
        if gap < -0.05:
            out.append(f"{n1} 和上一句重叠 {-gap:.1f} s")
    if empty:
        out.insert(0, f"还没有音频（空位）：{'、'.join(empty[:12])}{' …' if len(empty) > 12 else ''}，共 {len(empty)} 句")
    try:   # 音量提示（只看已生成过的成品）
        out += [x["msg"] for x in level_report(scr)["items"]]
    except Exception:   # noqa: BLE001
        pass
    return out


def _add_label(filled: list, alts: list, made: list) -> str:
    parts = [f"填入 {len(filled)} 个空位" if filled else "", f"{sum(len(a['files']) for a in alts)} 个备选" if alts else "",
             f"加入 {len(made)} 句" if made else ""]
    return "加入所选：" + "、".join(x for x in parts if x)


class Unverified(S.ScriptError):
    """有剧本读不了，没法确认它在用哪些文件。"""


def used_files(strict: bool = True) -> set[str]:
    """所有剧本正在用的文件（句子的音频和备选、房间底噪）。删除、移走、改名之前用它跳过在用的文件。
    以剧本日志为准（open_script 从 log.jsonl 重建），不只看 script.json 快照：快照落后或丢了也不会漏（核查 B03）。
    strict：有剧本读不了时报 Unverified，调用方整批不动；不 strict 时尽量用快照补上（缓存清理另有 _unsure_dirs 兜底）。"""
    out: set[str] = set()
    bad: list[str] = []
    for d in sorted(S.SCRIPTS_DIR.iterdir()) if S.SCRIPTS_DIR.is_dir() else []:
        if not d.is_dir() or not ((d / "log.jsonl").is_file() or (d / "script.json").is_file()):
            continue
        try:
            if not (d / "log.jsonl").is_file():
                raise S.ScriptError("没有日志")
            j = S.open_script(d.name).state
        except Exception:   # noqa: BLE001
            bad.append(d.name)
            try:
                j = json.loads((d / "script.json").read_text(encoding="utf-8"))
            except Exception:   # noqa: BLE001
                continue
        for x in (j.get("sentences") or {}).values():
            if x.get("file"):
                out.add(x["file"])
            out.update(x.get("alts") or [])
            for g in (x.get("ov") or {}).values():
                if isinstance(g, dict) and g.get("room_tone"):
                    out.add(g["room_tone"])
        if (j.get("defaults") or {}).get("room_tone"):
            out.add(j["defaults"]["room_tone"])
        if isinstance(j.get("bed"), dict) and j["bed"].get("tone"):   # 剧本底噪的实录底噪
            out.add(j["bed"]["tone"])
    if bad and strict:
        raise Unverified(f"剧本「{'、'.join(bad[:3])}」{'等' if len(bad) > 3 else ''}读不了，没法确认它在用哪些文件；"
                         "为了安全，这次没有删除、移动或改名任何文件。请先修好它，或把它的文件夹从 data\\scripts\\ 移走")
    return out


def _name_of(stem: str) -> str:
    """加音频新建句子时的名字：文件名去掉最后一个「_…」（P001_n2 → P001）。"""
    i = stem.rfind("_")
    return stem[:i] if i > 0 else stem


COMP_FADE_MS = 10.0   # 拼接：每段两端的淡入淡出（防咔声），和网页试听一致
COMP_MAX_SEGS = 64


def main_star(scr: S.Script, sid: str, f: str, client: str = "") -> dict:
    """右键「设为主版并加星」：这条音频（这一句的主版或备选）变成主版，并给它最新的版本加星；还没有用它生成过版本，
    就先按「换成它之后」的设置生成一版。换音频和加星合成历史里一步。"""
    if sid not in scr.sentences:
        raise S.ScriptError("没有这一句")
    s = scr.sentences[sid]
    if f != s.get("file") and f not in (s.get("alts") or []):
        raise S.ScriptError("这条音频不是这一句的主版或备选")
    p = input_path(f)
    if p is None:
        raise S.ScriptError(f"找不到 {Path(f).name}")
    changes = []
    if f != s.get("file"):
        changes, _ = fill_changes(scr, sid, p, [], keep_alt=True)
        if any(list(c[0])[:2] != ["sentences", sid] for c in changes):
            raise S.ScriptError("换音频时改到了别的句子，没有写入")
    ref = ref_of(p)
    vs = [v for v in scr.versions(sid)["versions"] if ((v.get("recipe") or {}).get("input") or {}).get("path") in (f, ref)]
    made = False
    if vs:
        v = max(vs, key=lambda v: v["n"])
    else:   # 先在内存里换上这条音频算出配方，生成一版，再把换音频和加星一起提交
        with scr.lock:
            saved = copy.deepcopy(scr.state["sentences"][sid])
            try:
                for c in changes:
                    S._set(scr.state, list(c[0]), c[2] if len(c) > 2 else True, c[1])
                rec = current_recipe(scr, sid)
            finally:
                scr.state["sentences"][sid] = saved
        with D["render_lock"]:
            r = render_for(scr, sid, rec)
        v = scr.add_version(sid, rec, r["key"], "设为主版并加星", r["seconds"])
        made = True
    scr.commit(f"设为主版并加星：{Path(f).name}（v{v['n']}）", changes + [(["sentences", sid, "selected"], int(v["n"]))])
    S.touch(scr)
    return {"n": v["n"], "made": made}


def comp_render(segs, gaps, ok_ref) -> tuple[np.ndarray, int, int, float]:
    """拼接的核心：各段原样首尾相接，每段两端 10 ms 淡入淡出，gaps[i] = 第 i 段后面另加的停顿（秒），每段可带 gain_db；
    加增益后削波就整条压低到 −0.1 dBFS。ok_ref(ref) 判断这个引用能不能用。返回 (音频, 采样率, 段数, 压低的 dB)。"""
    if not isinstance(segs, list) or not segs:
        raise S.ScriptError("还没有加入要拼的段")
    if len(segs) > COMP_MAX_SEGS:
        raise S.ScriptError(f"最多 {COMP_MAX_SEGS} 段")
    gaps = list(gaps or [])
    cache: dict = {}
    parts, sr0, nch = [], None, 1
    for i, g in enumerate(segs):
        if not isinstance(g, dict):
            raise S.ScriptError(f"第 {i + 1} 段的格式不对")
        ref = str(g.get("file") or "")
        if not ref or not ok_ref(ref):
            raise S.ScriptError(f"第 {i + 1} 段：项目外的文件请先拷进项目")
        p = input_path(ref)
        if p is None:
            raise S.ScriptError(f"第 {i + 1} 段：找不到 {Path(ref).name}")
        if ref not in cache:
            cache[ref] = sc.read(D["decodable"](p))
        x, sr = cache[ref]
        try:
            a, b, gain = float(g["a"]), float(g["b"]), float(g.get("gain_db") or 0.0)
        except (KeyError, TypeError, ValueError):
            raise S.ScriptError(f"第 {i + 1} 段：起止时间要是数字") from None
        if not all(np.isfinite([a, b, gain])):
            raise S.ScriptError(f"第 {i + 1} 段：起止时间要是有限数字")
        if abs(gain) > 24:
            raise S.ScriptError(f"第 {i + 1} 段：增益只能在 ±24 dB 以内")
        dur = len(x) / sr
        a, b = max(0.0, min(a, dur)), max(0.0, min(b, dur))
        if b - a < 0.02:
            raise S.ScriptError(f"第 {i + 1} 段太短（{max(0.0, b - a):.3f} s）")
        sr0 = sr0 or sr
        y = x[int(round(a * sr)):int(round(b * sr))].copy()
        if sr != sr0:
            y = sc.resample(y, sr, sr0)
        y *= 10 ** (gain / 20)
        nf = min(int(sr0 * COMP_FADE_MS / 1000), len(y) // 2)
        if nf > 0:
            r = (np.arange(nf) / nf)[:, None]
            y[:nf] *= r
            y[-nf:] *= r[::-1]
        parts.append(y)
        nch = max(nch, y.shape[1])
    out = []
    for i, y in enumerate(parts):
        out.append(np.repeat(y[:, :1], nch, axis=1) if y.shape[1] < nch else y)
        if i < len(parts) - 1:
            try:
                gp = float(gaps[i]) if i < len(gaps) and gaps[i] is not None else 0.0
            except (TypeError, ValueError):
                raise S.ScriptError(f"第 {i + 1} 个接缝的停顿要是数字") from None
            if not 0 <= gp <= 10:
                raise S.ScriptError(f"第 {i + 1} 个接缝的停顿只能在 0–10 s")
            if gp > 0:
                out.append(np.zeros((int(round(gp * sr0)), nch)))
    y = np.concatenate(out)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    lowered = 0.0
    if peak > 0.999:
        k = 0.9886 / peak
        y *= k
        lowered = round(-20 * np.log10(k), 1)
    return y, sr0, len(parts), lowered


def comp_build(scr: S.Script, sid: str, segs, gaps, client: str = "") -> dict:
    """拼接（对比与拼接页，从一句进来）：结果写成 media/<剧本名>/<名字>_wpseqN.wav（不覆盖），加成这一句的备选
    （历史里一步；撤销只从剧本移除，文件留着）。拼法见 comp_render。"""
    if sid not in scr.sentences:
        raise S.ScriptError("没有这一句")
    y, sr0, n, lowered = comp_render(segs, gaps, lambda ref: _ref_ok(scr, ref, client))
    s = scr.sentences[sid]
    base = S.safe_name(str(s.get("match") or _name_of(Path(str(s.get("file") or "")).stem) or sid), 60, sid)
    ref = D["comp_write"](scr.state.get("name") or scr.dir.name, base, y, sr0)
    alts = [a_ for a_ in (s.get("alts") or []) if a_ != ref] + [ref]
    scr.commit(f"拼接：{Path(ref).name}（{n} 段）", [(["sentences", sid, "alts"], alts)])
    S.touch(scr)
    return {"file": ref, "name": Path(ref).name, "dur": round(len(y) / sr0, 3), "segs": n, "lowered_db": lowered}


def comp_file(segs, gaps) -> dict:
    """拼接（对比与拼接页，不是从某一句进来的轨道）：只生成文件 media/uploads/<第一段的名字>_wpseqN.wav，不改任何剧本。
    只接受项目里的文件。"""
    y, sr0, n, lowered = comp_render(segs, gaps, lambda ref: not is_outside(ref))
    first = Path(str(segs[0].get("file") or "")).stem
    base = S.safe_name(_name_of(first) or first or "拼接", 60, "拼接")
    ref = D["comp_write"]("uploads", base, y, sr0)
    return {"file": ref, "path": ref, "name": Path(ref).name, "dur": round(len(y) / sr0, 3), "segs": n, "lowered_db": lowered}


def _outside_ok(client: str) -> bool:
    """项目外的路径只接受 Agent（网页上的外部文件走上传）。"""
    return client == "agent" or client.startswith("agent:")


def _ref_ok(scr: S.Script, ref: str, client: str) -> bool:
    """直接按路径放音频（set_audio / add）：项目里的都行；项目外的只接受 Agent，或这个剧本里已经引用着的（换成备选）。
    网页上要用项目外的新文件走「加入…」（系统窗口里亲手选的）。"""
    if not is_outside(ref) or _outside_ok(client):
        return True
    return any(ref == x.get("file") or ref in (x.get("alts") or []) for x in scr.sentences.values())


def _import_req(scr: S.Script, req: dict, client: str = "") -> tuple[dict, bool]:
    """返回 (导入参数, 是否允许项目外的路径)。项目外的文件夹只来自：Agent、你在系统窗口里选的（dir_token）、剧本记下的（再扫一次）。"""
    out = {k: req.get(k) for k in ("files", "dir", "recursive", "rule", "in_order", "per", "override", "side_texts")}
    outside = _outside_ok(client)
    if req.get("dir_token"):
        d = D.get("picked", lambda t: None)(req["dir_token"])
        if not d:
            raise S.ScriptError("选的文件夹已失效（工具重启过）；请重新选一次")
        out["dir"], outside = d, True
    if req.get("files_token"):   # 你在系统窗口里选的文件（可以在项目外）
        fs = D.get("picked_files", lambda t: None)(req["files_token"])
        if not fs:
            raise S.ScriptError("选的文件已失效（工具重启过）；请重新选一次")
        out["files"], outside = list(fs), True
    if req.get("rescan"):
        if not scr.state.get("import_dir"):
            raise S.ScriptError("这个剧本还没有从文件夹导入过")
        out["dir"], outside = scr.state["import_dir"], True
    return out, outside


def _slot_match(s: dict, stem: str) -> bool:
    m = str(s.get("match") or "").strip()
    return bool(m) and m != "*" and mo._match(m, stem)


# --------------------------------------------------------------------------- #
# 剧本 API（ui_server 的 /api/script 转到这里）
# --------------------------------------------------------------------------- #
CLAIMS: dict = {}       # 剧本名 → (页面 id, 最后心跳)；同一剧本只允许一个页面编辑
CLAIM_TTL = 20.0
PROG = {"busy": False, "i": 0, "n": 0, "what": ""}   # 整段试听 / 补渲的进度
_DUR: dict = {}


def _claim(name: str, client: str, take: bool = False, busy: str | None = None, auto: bool = False) -> dict:
    """编辑权（同一剧本只允许一个页面编辑）。CLAIMS[名字] = (页面 id, 最后心跳[, 正在忙什么])；Agent 那边只写前两项。
    busy：持有者的心跳带上「导出」「导入预览」「AI 对照表」等（"" = 不忙，None = 不变）。
    auto：新打开的标签页自动接过；原来的页面正忙时不接过，返回 busy 让新页面写明原因。"""
    now = time.time()
    c = CLAIMS.get(name)
    c_busy = c[2] if c is not None and len(c) > 2 else None
    if c is not None and c[0] == client:
        CLAIMS[name] = (client, now, c_busy if busy is None else (busy or None))
        return {"mine": True}
    if c is None or now - c[1] > CLAIM_TTL:
        CLAIMS[name] = (client, now, busy or None)
        return {"mine": True}
    by_page = not str(c[0]).startswith("agent")
    if take and not (auto and (c_busy or not by_page)):
        CLAIMS[name] = (client, now, busy or None)
        return {"mine": True, "took": True}
    return {"mine": False, "since": round(now - c[1], 1), "busy": c_busy if by_page else None, "by_page": by_page}


def _need_edit(name: str, client: str) -> None:
    if EXPORT["busy"] and EXPORT["script"] == S.script_dir(name).name:
        raise S.ScriptError("正在导出，导出完成前不能编辑")
    if not _claim(name, client)["mine"]:
        raise S.ScriptError("这个剧本正在另一个页面里编辑；这里只读")


def audio_meta(p: Path | None) -> dict:
    if p is None:
        return {}
    fp = S.fingerprint(p)
    if fp["sha"] not in _DUR:
        err = None
        try:
            a, b, dur = speech_span(D["decodable"](p))
        except Exception as e:   # noqa: BLE001
            a, b, dur, err = 0.0, 0.0, 0.0, bad_reason(p, e)
        _DUR[fp["sha"]] = {"dur": round(dur, 3), "speech": [round(a, 3), round(b, 3)], **({"error": err} if err else {})}
    return {**_DUR[fp["sha"]], "sha": fp["sha"]}


def bad_reason(p: Path | None, e: Exception | None = None) -> str:
    """读不了的音频：用中文说原因（导入时照单全收，这里只负责说清楚）。"""
    try:
        if p is not None and p.is_file() and p.stat().st_size == 0:
            return "文件是空的（0 字节）"
    except OSError:
        pass
    m = str(e or "")
    if p is not None and not p.exists():
        return "找不到这个文件"
    if re.search(r"Format not recognised|unknown format|not a WAVE|file does not start with RIFF|Error opening|Unspecified internal error|"
                 r"System error|could not|Invalid data", m, re.I):
        return "格式认不出（可能是空文件、下载没完成被截断，或者不是真正的音频）"
    if re.search(r"ffmpeg", m, re.I):
        return "这台电脑上读不了这种格式（需要 ffmpeg）"
    return m[:160] or "读不了"


def _pos(scr: S.Script, sid: str) -> int:
    """这一句在剧本里是第几句（和网页左栏的序号一样）。"""
    ids = [x["id"] for x in scr.ordered()]
    return ids.index(sid) + 1 if sid in ids else 0


class BadAudio(S.ScriptError):
    """某一句的音频读不了：带上句子 id，网页上点一下就能跳过去。"""

    def __init__(self, msg: str, sid: str):
        super().__init__(msg)
        self.sid = sid


def render_for(scr: S.Script, sid: str, rec: dict) -> dict:
    """渲染一句；读不了源音频时换成写明第几句、哪个文件、为什么的中文错误（整段试听、导出碰到也停下）。"""
    try:
        return ensure_render(rec, scr)
    except BadAudio:
        raise
    except Exception as e:   # noqa: BLE001
        s = scr.sentences.get(sid) or {}
        src = ((rec or {}).get("input") or {}).get("path") or s.get("file")   # 按正在渲染的配方报文件名（核查 N5：设为主版时还没换上）
        p = input_path(src)
        if p is None or not isinstance(e, S.ScriptError):
            i = _pos(scr, sid)
            nm = s.get("match") or sid
            fn = re.split(r"[\\/]", str(src or ""))[-1] or "（没有音频）"
            why = bad_reason(p, e) if p is not None else "找不到这个文件"
            raise BadAudio(f"第 {i} 句（{nm}）的音频 {fn} 读不了：{why}", sid) from e
        raise


AUDIO_X = (".wav", ".flac", ".mp3", ".ogg")
RELOC_MAX = 5000      # 一次找回最多看多少个音频文件
RELOC_DEPTH = 3       # 剧本的导入文件夹、素材搜索文件夹：往下最多几层
_RELOC_TRIED: set = set()   # 自动找过的（剧本, 引用）：找不到、或者找到后被撤销，都不再自动找（「指定文件夹…」不受影响）


def _name(ref: str) -> str:
    return re.split(r"[\\/]", str(ref))[-1]


def _parent(ref: str) -> str:
    """引用所在的文件夹（Windows 的绝对路径在 Linux 上也能拆）。"""
    i = max(str(ref).rfind("/"), str(ref).rfind("\\"))
    return str(ref)[:i] if i > 0 else ""


def missing_refs(scr: S.Script) -> list[dict]:
    """找不到的音频：主音频在前，备选在后。"""
    mains, alts = [], []
    for sid, s in scr.sentences.items():
        if s.get("file") and input_path(s["file"]) is None:
            mains.append({"sid": sid, "alt": None, "file": s["file"], "fp": s.get("fp")})
        for i, a in enumerate(s.get("alts") or []):
            if a and input_path(a) is None:
                alts.append({"sid": sid, "alt": i, "file": a, "fp": None})
    return mains + alts


def _scan(dirs: list, depth: int, cap: int) -> tuple[list[Path], bool]:
    """dirs 里（往下最多 depth 层）的音频文件；返回 (文件, 是否到了上限)。"""
    files: list[Path] = []
    seen: set = set()

    def walk(d: str, k: int) -> None:
        try:
            ents = list(os.scandir(d))
        except OSError:
            return
        for e in ents:
            if len(files) >= cap:
                return
            try:
                if e.is_file():
                    if os.path.splitext(e.name)[1].lower() in AUDIO_X:
                        files.append(Path(e.path))
                elif e.is_dir() and k < depth and not e.name.startswith(".") and e.name != "_decoded":
                    walk(e.path, k + 1)
            except OSError:
                continue

    for d in dirs:
        if not d:
            continue
        try:
            q = Path(d).resolve()
        except OSError:
            continue
        key = os.path.normcase(str(q))
        if key in seen or not q.is_dir():
            continue
        seen.add(key)
        walk(str(q), 0)
        if len(files) >= cap:
            return files, True
    return files, False


def _match(miss: list[dict], cands: list[Path], scr: S.Script) -> dict:
    """按内容找：主音频先比大小再比 sha；备选没存指纹，按文件名找（同名的有几个时取和这一句主音频同一个文件夹的）。"""
    by_size: dict = {}
    by_name: dict = {}
    for c in cands:
        try:
            by_size.setdefault(c.stat().st_size, []).append(c)
        except OSError:
            continue
        by_name.setdefault(c.name.lower(), []).append(c)
    found: dict = {}
    for m in miss:
        fp = m.get("fp") or {}
        if m["alt"] is None and fp.get("sha"):
            for c in by_size.get(fp.get("size"), []):
                try:
                    if S.fingerprint(c)["sha"] == fp["sha"]:
                        found[(m["sid"], None)] = c
                        break
                except OSError:
                    continue
        elif m["alt"] is not None:
            cs = by_name.get(_name(m["file"]).lower(), [])
            main = found.get((m["sid"], None)) or input_path(scr.sentences[m["sid"]].get("file"))
            near = [c for c in cs if main is not None and c.parent == main.parent]
            pick = near[0] if near else (cs[0] if len(cs) == 1 else None)
            if pick is not None:
                found[(m["sid"], m["alt"])] = pick
    return found


def _reloc_changes(scr: S.Script, found: dict) -> list:
    changes, alts_new = [], {}
    for (sid, alt), c in found.items():
        if alt is None:
            changes.append((["sentences", sid, "file"], ref_of(c)))
        else:
            alts_new.setdefault(sid, list(scr.sentences[sid].get("alts") or []))[alt] = ref_of(c)
    for sid, al in alts_new.items():
        changes.append((["sentences", sid, "alts"], al))
    return changes


def _relocate(scr: S.Script) -> list[str]:
    """源文件改名或移动（打开剧本时自动）：依次在原来的文件夹、剧本的导入文件夹、设置里的素材搜索文件夹里按内容找回。
    每个引用只自动找一次（找不到、或找回后被撤销都不再自动找）；没有缺失的剧本什么都不做。"""
    miss = [m for m in missing_refs(scr) if (str(scr.dir), m["sid"], m["alt"], m["file"]) not in _RELOC_TRIED]
    if not miss:
        return []
    for m in miss:
        _RELOC_TRIED.add((str(scr.dir), m["sid"], m["alt"], m["file"]))
    found: dict = {}
    rest = miss
    stages = [(sorted({_abs_dir(_parent(m["file"])) for m in miss} - {None}), 0),
              ([scr.state.get("import_dir")], RELOC_DEPTH),
              (list((D.get("settings") or (lambda: {}))().get("search_dirs") or []), RELOC_DEPTH)]
    left = RELOC_MAX
    for dirs, depth in stages:
        if not rest or left <= 0:
            break
        cands, _ = _scan([d for d in dirs if d], depth, left)
        left -= len(cands)
        found.update(_match(rest, cands, scr))
        rest = [m for m in rest if (m["sid"], m["alt"]) not in found]
    changes = _reloc_changes(scr, found)
    if changes:
        scr.commit(f"按内容找回 {len(found)} 个改名或移动的音频" + (f"（还缺 {len(rest)} 个）" if rest else ""), changes)
        S.touch(scr)
    return sorted({sid for sid, _ in found})


def _abs_dir(d: str) -> str | None:
    """引用的文件夹 → 本机路径（项目相对的按项目解析）。"""
    if not d:
        return None
    q = Path(d)
    if not q.is_absolute():
        try:
            q = D["safe"](d.replace("\\", "/"))
        except Exception:
            return None
    return str(q)


def relocate_in(scr: S.Script, folder: str) -> dict:
    """「指定文件夹…」：在这个文件夹里（往下最多 3 层）按内容把缺失的主音频和备选一次找回，写成一条可以撤销的修改。"""
    miss = missing_refs(scr)
    if not miss:
        return {"found": 0, "left": 0, "capped": False}
    cands, capped = _scan([folder], RELOC_DEPTH, RELOC_MAX)
    found = _match(miss, cands, scr)
    left = len(miss) - len(found)
    changes = _reloc_changes(scr, found)
    if changes:
        scr.commit(f"找回 {len(found)} 个音频" + (f"，还缺 {left} 个" if left else ""), changes)
        S.touch(scr)
    return {"found": len(found), "left": left, "capped": capped, "scanned": len(cands)}


def collect_media(scr: S.Script) -> dict:
    """「把素材收集进项目」：这个剧本用到的项目外文件（主音频、备选、实录底噪）拷进 media/<剧本名>/，引用改成项目里的相对路径；
    一条可以撤销的修改（撤销只改回引用，拷进来的文件留着）。分享剧本或换电脑前用。"""
    sub = scr.state.get("name") or scr.dir.name
    done: dict = {}
    miss: list = []

    def take(ref):
        if not is_outside(ref):
            return ref
        if ref not in done:
            p = input_path(ref)
            if p is None:
                miss.append(ref)
                done[ref] = ref
            else:
                done[ref] = D["copy_in"](p, sub)["path"]
        return done[ref]

    changes = []
    for sid, s in scr.sentences.items():
        if is_outside(s.get("file")):
            nf = take(s["file"])
            if nf != s["file"]:
                changes.append((["sentences", sid, "file"], nf))
        al = list(s.get("alts") or [])
        na = [take(a) for a in al]
        if na != al:
            changes.append((["sentences", sid, "alts"], na))
        for g, gv in (s.get("ov") or {}).items():
            if isinstance(gv, dict) and is_outside(gv.get("room_tone")):
                nt = take(gv["room_tone"])
                if nt != gv["room_tone"]:
                    changes.append((["sentences", sid, "ov", g, "room_tone"], nt))
    dft = scr.state.get("defaults") or {}
    if is_outside(dft.get("room_tone")) and take(dft["room_tone"]) != dft["room_tone"]:
        changes.append((["defaults", "room_tone"], done[dft["room_tone"]]))
    bed = scr.state.get("bed") or {}
    if is_outside(bed.get("tone")) and take(bed["tone"]) != bed["tone"]:
        changes.append((["bed", "tone"], done[bed["tone"]]))
    copied = sum(1 for k, v in done.items() if v != k)
    if changes:
        scr.commit(f"把素材收集进项目：拷进 {copied} 个文件" + (f"（{len(set(miss))} 个找不到，没拷）" if miss else ""), changes)
        S.touch(scr)
    return {"copied": copied, "missing": sorted(set(miss)), "dir": f"media/{S.safe_name(sub)}"}


def export_base(scr: S.Script) -> Path:
    """这个剧本的导出文件夹：<导出根目录>/<剧本>/（根目录默认 项目/exports，设置里可以改）。"""
    root = D["exports_dir"]() if "exports_dir" in D else D["outputs_dir"]() / "scripts"
    return Path(root) / scr.dir.name


def list_exports(scr: S.Script, n: int = 10) -> list[dict]:
    """导出过的（新的在前）：现在的导出位置、项目里的 exports/、以前的 out/scripts/ 都读。"""
    bases = [export_base(scr)]
    for k in ("default_exports_dir", "old_exports_dir"):
        if k in D:
            bases.append(Path(D[k]()) / scr.dir.name)
    seen, items = set(), []
    for b in bases:
        if not b.is_dir():
            continue
        key = os.path.normcase(str(b.resolve()))
        if key in seen:
            continue
        seen.add(key)
        items += [(d, b) for d in b.iterdir() if d.is_dir()]
    items.sort(key=lambda x: x[0].name, reverse=True)
    old = Path(D["old_exports_dir"]()).resolve() if "old_exports_dir" in D else None
    return [{"stamp": d.name, "dir": ref_of(d), "abs": str(d.resolve()), "old": bool(old and b.resolve().parent == old),
             "files": [ref_of(f) for f in sorted(d.rglob("*.wav"))]} for d, b in items[:n]]


def view(scr: S.Script, client: str = "") -> dict:
    _relocate(scr)
    st = scr.state
    out = []
    bed_on = bool((st.get("bed") or {}).get("on"))
    users: dict = {}   # 文件 → 用它当主音频的句子（手动放时可以共用）
    for x in scr.sentences.values():
        if x.get("file"):
            users.setdefault(x["file"], []).append(x["id"])
    for s in scr.ordered():
        sid = s["id"]
        p = input_path(s.get("file"))
        am = audio_meta(p) if p else {}
        res = scr.resolve(sid)
        vd = scr.versions(sid)["versions"]
        sel = next((v for v in vd if v["n"] == s.get("selected")), None)
        cur_key = S.cache_key(current_recipe(scr, sid)) if (p or (s.get("fp") or {}).get("sha")) else None
        # 长度、响度从「会被播放 / 导出的那个版本」取：选定的版本；没选定时只取按当前设置渲染的版本。
        # 以前没选定时取最新的一个版本：换了一条长音频、渲染过、再撤销换回来以后，剧本条上这句还按那条长音频的长度画
        latest = max((v for v in vd if v["key"] == cur_key), key=lambda v: v["n"], default=None)
        level = None
        # 电平从「会被播放 / 导出的那份成品」取（和 level_report 同一来源，Codex F05）：选定版；没选定时取当前设置的成品，
        # 只试听、没生成版本的也算
        for k in ([sel["key"]] if sel else ([cur_key] if cur_key else [])):
            f = _cache_dir(scr) / f"{k}.json"
            if f.is_file():
                try:
                    level = json.loads(f.read_text(encoding="utf-8")).get("level")
                except Exception:
                    pass
        flags = []
        if not s.get("file"):
            flags.append("empty")
        elif p is None:
            flags.append("missing")
        elif am.get("error"):
            flags.append("unreadable")
        elif (s.get("fp") or {}).get("sha") and am.get("sha") != s["fp"]["sha"]:
            flags.append("changed_input")
        if sel:
            rs = recipe_state(sel["recipe"], scr=scr)
            if rs["stale_renderer"]:
                flags.append("stale_renderer")
            if rs["bank_changed"]:
                flags.append("bank_changed")
            if rs["aux_changed"]:
                flags.append("aux_changed")
        if bed_on and res.get("bed") != "off":
            flags.append("two_beds")
        olen = None
        for v in ([sel] if sel else []) + ([latest] if latest else []):
            f = _cache_dir(scr) / f"{v['key']}.json"
            if f.is_file():
                try:
                    mj = json.loads(f.read_text(encoding="utf-8"))
                    olen = round(mj["n"] / mj["sr"], 3) if mj.get("n") and mj.get("sr") else None
                    break
                except Exception:
                    pass
        out.append({**{k: s.get(k) for k in ("id", "file", "alts", "text", "label", "start", "gain_db", "selected", "match", "trim")},
                    "olen": olen,
                    "dur": am.get("dur"), "speech": am.get("speech"), "ov": _ov_groups(s, st),
                    "resolved": res, "ver": "none" if not sel else ("sel" if sel["key"] == cur_key else "mod"),
                    "has_current": any(v["key"] == cur_key for v in vd), "nver": len(vd), "level": level, "flags": flags, "bad": am.get("error") or "",
                    "pending": bool(s.get("pending")), "est": None if p else (s.get("est") or est_seconds(s.get("text") or "")),
                    "shared": [k for k in users.get(s.get("file"), []) if k != sid] if s.get("file") else []})
    done, redo = scr.stacks()
    lab = lambda n: scr._group(n)["label"] if n else ""   # noqa: E731
    return {"name": scr.dir.name, "title": st.get("name") or scr.dir.name, "defaults": {**S.DEFAULTS, **(st.get("defaults") or {})},
            "inherit": st.get("inherit") or "once", "bed": st.get("bed") or {}, "sentences": out, "import_dir": st.get("import_dir"),
            "missing": [{"sid": m["sid"], "alt": m["alt"], "file": m["file"]} for m in missing_refs(scr)],
            "outside": sum(1 for x in scr.sentences.values() for f in [x.get("file")] + list(x.get("alts") or []) if is_outside(f)),
            "undo": lab(done[-1]) if done else "", "redo": lab(redo[-1]) if redo else "", "g": scr.groups[-1]["g"] if scr.groups else 0,
            "lock": _claim(scr.dir.name, client) if client else {"mine": False},
            "exporting": EXPORT["busy"] and EXPORT["script"] == scr.dir.name, "renderer": sc.RENDERER_VERSION}


ALLOWED_TOP = {"defaults", "inherit", "bed", "name", "sentences"}


def _changes(scr: S.Script, items: list) -> tuple[list, list]:
    """前端发来的 [{p, v} | {p, del: true}] → commit 的改动；改剧本默认时，给受影响（没单独设定过）的句子各记一行。"""
    ch, info = [], []
    for it in items or []:
        p = list(it.get("p") or [])
        if not p or p[0] not in ALLOWED_TOP:
            raise S.ScriptError(f"不能改这一项：{p}")
        if p[0] == "sentences" and (len(p) < 3 or p[1] not in scr.sentences):
            raise S.ScriptError("没有这一句")
        if p[:2] == ["defaults"] + p[1:2] and len(p) == 2:
            k = p[1]
            grp = next((g for g, ks in S.GROUPS.items() if k in ks), None)
            old = (scr.state.get("defaults") or {}).get(k)
            for sid, s in scr.sentences.items():
                if grp is None or grp not in (s.get("ov") or {}):
                    info.append({"info": True, "sid": sid, "key": k, "f": old, "t": it.get("v")})
        if p[0] == "sentences" and len(p) >= 4 and p[2] == "ov" and p[3] == "pos" and isinstance(it.get("v"), dict):
            v = it["v"]
            if v.get("mode") == "az" and v.get("az") is not None:
                v["az"] = S.wrap_az(v["az"])
        ch.append((p, None, False) if it.get("del") else (p, it.get("v")))
    return ch, info


GUIDE_DIR = ROOT / "data" / "guide"   # 引导模板：每个文件夹一个 script.json（成品状态）+ 可选的变体（如 start.json）
_TEMPLATE_KEYS = ("defaults", "inherit", "bed", "sentences", "next_sid", "import_dir")


def guide_templates() -> list[dict]:
    out = []
    if GUIDE_DIR.is_dir():
        for d in sorted(GUIDE_DIR.iterdir()):
            f = d / "script.json"
            if not f.is_file():
                continue
            try:
                st = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            ss = list((st.get("sentences") or {}).values())
            out.append({"name": d.name, "title": st.get("name") or d.name, "n": len(ss),
                        "audio": sum(1 for x in ss if x.get("file") and input_path(x["file"])),
                        "variants": sorted(p.stem for p in d.glob("*.json") if p.name != "script.json")})
    return out


def _template_init(tname: str, variant: str = "") -> dict:
    """引导模板 → 新剧本「新建剧本」那一步的内容。variant：同文件夹的 <variant>.json，{"set": [{p, v}]} 改模板里的几项。"""
    if not tname or any(c in tname for c in "/\\:") or tname.startswith("."):
        raise S.ScriptError("没有这个引导模板")
    d = GUIDE_DIR / tname
    if not (d / "script.json").is_file():
        raise S.ScriptError(f"没有这个引导模板：{tname}")
    st = json.loads((d / "script.json").read_text(encoding="utf-8"))
    init = {k: copy.deepcopy(st[k]) for k in _TEMPLATE_KEYS if k in st}
    for s in (init.get("sentences") or {}).values():
        s["selected"] = None   # 新剧本里还没有版本
    if variant:   # 只接受模板文件夹里真有的变体（按文件名比对，不拿 variant 去拼路径，核查 #17）
        vf = next((f for f in d.glob("*.json") if f.stem == variant and f.name != "script.json" and f.parent == d), None)
        if vf is None:
            raise S.ScriptError(f"引导模板没有这个变体：{variant}")
        for op in json.loads(vf.read_text(encoding="utf-8")).get("set") or []:
            p = [str(x) for x in op.get("p") or []]
            if not p or p[0] not in _TEMPLATE_KEYS:
                continue
            o = init
            for k in p[:-1]:
                o = o.setdefault(k, {})
            o[p[-1]] = copy.deepcopy(op.get("v"))
    return init


def _default_bank() -> str:
    f = D.get("default_bank")
    return f() if f else ""


def handle(action: str, req: dict) -> dict:
    name = str(req.get("name") or "")
    client = str(req.get("client") or "")
    if action == "list":
        return {"scripts": S.list_scripts()}
    if action == "templates":
        return {"templates": guide_templates()}
    if action == "create" and req.get("template"):
        init = _template_init(str(req["template"]), str(req.get("variant") or ""))
        if "defaults" in init and not (init["defaults"] or {}).get("bank"):   # 模板没写库：用默认库
            init["defaults"] = {**(init["defaults"] or {}), "bank": _default_bank()}
        scr = S.create_script(str(req.get("title") or req["template"]), {"bank": _default_bank()}, by=client or None, init=init)
        _claim(scr.dir.name, client, take=True)
        return view(scr, client)
    if action == "create":
        dflt = dict(req.get("defaults") or {})
        if not dflt.get("bank"):   # 没给库（脚本、测试、Agent 直接调用）：和网页第一次打开时一样用默认库
            dflt["bank"] = _default_bank()
        scr = S.create_script(str(req.get("title") or name or "新剧本"), dflt, by=client or None)
        _claim(scr.dir.name, client, take=True)
        return view(scr, client)
    if action == "delete":
        d = S.script_dir(name)
        if not d.is_dir() or S.SCRIPTS_DIR.resolve() not in d.resolve().parents:
            raise S.ScriptError("没有这个剧本")
        S._OPEN.pop(str(d.resolve()), None)
        mode = D["remove_dir"](d)
        return {"removed": name, "mode": mode, "scripts": S.list_scripts()}
    scr = S.open_script(name)
    if S.repair(scr):   # 旧版能把「新建剧本」也撤销掉：补回剧本设置
        print(f"[script] 修复了剧本 {name}：补回被撤销的剧本设置", flush=True)
    if action == "view":
        return view(scr, client)
    if action == "claim":
        return {"lock": _claim(scr.dir.name, client, take=bool(req.get("take")), busy=req.get("busy"), auto=bool(req.get("auto")))}
    if action == "release":   # 页面关闭：放开编辑权，其他页面马上可以编辑
        c = CLAIMS.get(scr.dir.name)
        if c and c[0] == client:
            CLAIMS.pop(scr.dir.name, None)
        return {"released": True}
    if action == "level_report":
        return level_report(scr)
    if action == "versions":
        return {"versions": versions_view(scr, str(req["sid"]))}
    if action == "history":
        return {"history": scr.history(str(req["sid"]))[-60:]}
    if action == "formats":
        return formats(scr)
    if action == "listen":
        with D["render_lock"]:
            return listen(scr, str(req["sid"]), req.get("n"))
    if action == "progress":
        return {"progress": PROG, "export": EXPORT}
    if action == "rerender":   # 这个版本的 WAV 已被缓存清理：按它的冻结配方重渲
        sid, n = str(req["sid"]), int(req["n"])
        v = next((x for x in scr.versions(sid)["versions"] if x["n"] == n), None)
        if v is None:
            raise S.ScriptError("这个版本已经不在了")
        with D["render_lock"]:
            r = ensure_render(upgrade_recipe(v["recipe"]), scr)
        return {"output": D["rel"](r["wav"])}
    if action == "brief":
        return {"text": script_brief(scr)}
    if action == "log":   # 整个剧本最近的修改（Agent 查历史用）
        done, _ = scr.stacks()
        gs = [g for g in scr.groups if g["kind"] in ("edit", "undo", "redo")][-min(500, int(req.get("n") or 30)):]
        first = scr.groups[0]["g"] if scr.groups else None   # 「新建剧本」不在撤销栈里，但它一直有效
        return {"log": [{"g": g["g"], "label": g["label"], "time": g.get("time"), "kind": g["kind"], "by": g.get("by"),
                         "active": g["g"] in done or g["g"] == first}
                        for g in reversed(gs)]}
    if action == "relocate":   # 「指定文件夹…」：在选的文件夹里按内容找回缺失的音频
        _need_edit(name, client)
        if req.get("dir_token"):
            d = D.get("picked", lambda t: None)(req["dir_token"])
            if not d:
                raise S.ScriptError("选的文件夹已失效（工具重启过）；请重新选一次")
        elif req.get("dir") and _outside_ok(client):
            d = str(req["dir"])
        elif req.get("dir"):
            d = str(D["safe"](str(req["dir"])))
        else:
            raise S.ScriptError("要指定一个文件夹")
        if not Path(d).is_dir():
            raise S.ScriptError(f"找不到文件夹：{d}")
        r = relocate_in(scr, d)
        return {**r, "view": view(scr, client)}
    if action == "collect_media":   # 把素材收集进项目
        _need_edit(name, client)
        r = collect_media(scr)
        return {**r, "view": view(scr, client)}
    if action == "exports":   # 导出过的文件（新的在前）：现在的导出位置 + 项目里的 exports/ + 以前的 out/scripts/
        return {"exports": list_exports(scr)}
    if action == "motion_of":   # Studio 选中一句时：下拉框显示这句现在的动作（手动改过的是「自定义」）
        sid = str(req.get("sid") or "")
        if sid not in scr.sentences:
            raise S.ScriptError("没有这一句")
        return {"motion": easy_describe(scr, sid)}
    if action == "order":   # 网页上的句序（按开始时间；第 N 句 = 第 N 个）：给 Agent 把「第 N 句」和内部编号对上
        return {"order": [{"sid": x["id"], "match": x.get("match") or ""} for x in scr.ordered()]}
    if action == "describe":   # 每句的词表描述（简易模式卡片、Agent 读剧本）
        out = []
        for x in scr.ordered():
            p = input_path(x.get("file"))
            am = audio_meta(p) if p else {}
            ed = easy_describe(scr, x["id"])
            rs = scr.resolve(x["id"])   # 实际生效的位置（含剧本默认、承接）
            want = req.get("sid") in (x["id"], "all")
            out.append({"sid": x["id"], "file": x.get("file"), "dur": am.get("dur"), "line": x.get("text") or "",
                        "start": x.get("start"), "gain_db": x.get("gain_db") or 0, "desc": ed.pop("text"), **ed,
                        "num": pos_numbers({k: rs.get(k) for k in ("mode", "az", "el", "dist", "path")}, full=want)})
        return {"sentences": out, "menu": {**V.menu(), "presets": (D.get("preset_names") or (lambda: []))()}, "checks": checks(scr), "params": PARAM_HELP,
                "defaults": {k: (scr.state.get("defaults") or {}).get(k, S.DEFAULTS.get(k)) for k in S.SCRIPT_KEYS + ["room", "dist_atten"]},
                "title": scr.state.get("name") or scr.dir.name, "name": scr.dir.name}
    if action == "export_writing":
        doc, notes = export_writing(scr)
        return {"doc": doc, "notes": notes, "text": json.dumps(doc, ensure_ascii=False, indent=2)}
    if action == "timing" and req.get("preview"):   # 只预览 / 列出现在的停顿：不改剧本，不用编辑权（网页开着时也能用）
        return timing_apply(scr, req.get("items") or [], bool(req.get("ripple", True)), True)
    if action == "vocab" and req.get("preview"):   # 只预览：不改剧本，不用编辑权
        return vocab_apply(scr, req.get("sids"), req.get("spec") or {}, True)
    if action == "import_plan":   # 加入音频的计划（不改剧本）：每个文件去哪一句、为什么
        import importer as IM
        try:
            q, outside = _import_req(scr, req, client)
            p = IM.plan(scr, q, outside)
        except S.ScriptError as e:
            return {"error": str(e)}
        return {"plan": IM.public(p), "summary": IM.summary(p)}
    if action == "goto_plan":   # 整个剧本回到某一步：先看会变什么（不改剧本）
        return scr.goto(int(req["g"]), dry=True)
    # ---- 以下会改剧本 ----
    _need_edit(scr.dir.name, client)
    if action == "goto":   # 整个剧本回到某一步（一步提交，可撤销）
        r = scr.goto(int(req["g"]))
        S.touch(scr)
        return {**r, "view": view(scr, client)}
    if action == "import":   # 按计划加入（重新算一遍）：一次提交、一次撤销
        import importer as IM
        q, outside = _import_req(scr, req, client)
        r = IM.commit(scr, q, outside, gap=float(req.get("gap") or 0.8))
        return {**r, "view": view(scr, client)}
    if action == "respace":
        return {**respace(scr, str(req.get("how") or "正常")), "view": view(scr, client)}
    if action == "add_slots":
        return {**add_slots(scr, req.get("lines"), req.get("after") or None), "view": view(scr, client)}
    if action == "set_line":   # 改一句的台词 / 名字（标题栏点「名字 · 台词」直接改、右键「改台词…」）：一步
        sid = str(req.get("sid") or "")
        x = scr.sentences.get(sid)
        if not x:
            raise S.ScriptError("没有这一句")
        ch, what = [], []
        if req.get("text") is not None and str(req["text"]).strip() != (x.get("text") or ""):
            t = str(req["text"]).strip()[:300]
            ch.append((["sentences", sid, "text"], t))
            if not x.get("file"):
                ch.append((["sentences", sid, "est"], est_seconds(t)))
            what.append("台词")
        if req.get("match") is not None:
            m = S.clean_match(re.sub(r"\s+", "", str(req["match"])), 24)
            if m != (x.get("match") or None):
                ch.append((["sentences", sid, "match"], m))
                what.append("名字")
        if not ch:
            return {"view": view(scr, client), "same": True}
        idx = next(i for i, y in enumerate(scr.ordered()) if y["id"] == sid) + 1
        scr.commit(f"第 {idx} 句：改{'和'.join(what)}", ch)
        S.touch(scr)
        return {"view": view(scr, client)}
    if action == "lines_plan":   # 台本（粘贴 / 拖进来的 .txt .list .lab .csv）：先算计划给网页预览
        import importer as imp
        return {"plan": imp.public_lines(imp.plan_lines(scr, req))}
    if action == "lines_commit":
        import importer as imp
        r = imp.commit_lines(scr, req)
        return {**r, "view": view(scr, client)}
    if action == "write_lines":   # 网页「写台词…」：每行一句，「名字：台词」或只写台词（自动编号 L001…）
        lines, notes = parse_lines(scr, str(req.get("text") or ""))
        if not lines:
            raise S.ScriptError("没有台词：一行写一句")
        return {**add_slots(scr, lines, req.get("after") or None), "notes": notes, "view": view(scr, client)}
    if action == "ab":
        return ab_candidates(scr, str(req.get("sid") or ""), req.get("specs"))
    if action == "params":
        r = params_apply(scr, req.get("sids"), req.get("values") or {}, req.get("script"))
        return {**r, "view": view(scr, client)}
    if action == "timing":
        r = timing_apply(scr, req.get("items") or [], bool(req.get("ripple", True)), bool(req.get("preview")))
        return {**r, "view": view(scr, client)} if r.get("g") else r
    if action == "write_clips":
        r = write_clips(scr, req.get("items") or [], str(req.get("pose") or "upright"), req.get("frame"))
        return {**r, "view": view(scr, client)} if r.get("ok") else r
    if action == "vocab":
        r = vocab_apply(scr, req.get("sids"), req.get("spec") or {}, bool(req.get("preview")))
        return {**r, "view": view(scr, client)} if r.get("ok") and not r.get("preview") else r
    if action == "commit":
        ch, info = _changes(scr, req.get("changes"))
        g = scr.commit(str(req.get("label") or "修改")[:80], ch, info)
        S.touch(scr)
        return {"g": g.get("g"), "view": view(scr, client)}
    if action in ("undo", "redo"):
        g = scr.undo() if action == "undo" else scr.redo()
        S.touch(scr)
        return {"g": g.get("g"), "label": g.get("label", ""), "view": view(scr, client)}
    if action == "revert":
        g = scr.revert_sentence(str(req["sid"]), int(req["g"]))
        S.touch(scr)
        return {"g": g.get("g"), "view": view(scr, client)}
    if action == "add" and req.get("at") is None:   # 批量放入：走共用的导入（名字规则、空位、备选、替换、同名台词）
        import importer as IM
        r = IM.commit(scr, {"files": [f for f in (req.get("files") or []) if input_path(f)]}, False, gap=float(req.get("gap") or 0.8))
        return {**r, "view": view(scr, client)}
    if action == "add":   # 放在剧本条的某个时刻（at）：每个文件一句
        files = [f for f in (req.get("files") or []) if input_path(f) and _ref_ok(scr, f, client)]
        used = {x.get("file") for x in scr.sentences.values()} | {a for x in scr.sentences.values() for a in (x.get("alts") or [])}
        dup = [f for f in files if f in used]
        files = list(dict.fromkeys(f for f in files if f not in used))
        filled, alts_added, skipped, pre, warns = [], [], [], [], []
        if req.get("at") is None and files:   # 批量放入：先填空位（按 match），对上已有句子的作备选，其余接在末尾
            order = scr.ordered()
            slots = {x["id"]: sorted(f for f in files if _slot_match(x, Path(f).stem)) for x in order if not x.get("file")}
            taken = set()
            for sid, fs in slots.items():
                fs = [f for f in fs if f not in taken]
                while fs:
                    try:
                        ch, _ = fill_changes(scr, sid, input_path(fs[0]), fs[1:])
                    except S.ScriptError as e:
                        skipped.append({"file": fs[0], "why": str(e)})
                        taken.add(fs[0])
                        fs = fs[1:]
                        continue
                    pre += ch
                    filled.append(sid)
                    taken.update(fs)
                    x = scr.sentences[sid]
                    w = x.get("writing") or (x["pending"] if isinstance(x.get("pending"), dict) else {})
                    if w.get("clip") and fs[1:]:
                        warns += alt_hints(str(x.get("match") or sid), w["clip"], w.get("pose", "upright"), w.get("frame", "head"),
                                           D["motion_field"](scr.resolve(sid).get("bank") or ""), fs[1:])
                    break
            for x in order:
                if not x.get("file"):
                    continue
                more = [f for f in files if f not in taken and _slot_match(x, Path(f).stem)]
                if more:
                    pre.append((["sentences", x["id"], "alts"], list(x.get("alts") or []) + more))
                    alts_added.append({"sid": x["id"], "files": more})
                    taken.update(more)
                    w = x.get("writing") or {}
                    if w.get("clip"):
                        warns += alt_hints(str(x.get("match") or x["id"]), w["clip"], w.get("pose", "upright"), w.get("frame", "head"),
                                           D["motion_field"](scr.resolve(x["id"]).get("bank") or ""), more)
            files = [f for f in files if f not in taken]
        if not files:
            if pre:
                scr.commit(_add_label(filled, alts_added, []), pre)
                S.touch(scr)
            return {"made": [], "dup": dup, "filled": filled, "alts": alts_added, "skipped": skipped, "warnings": warns, "view": view(scr, client)}
        gap = float(req.get("gap") or 0.8)
        at = req.get("at")
        tmp = json.loads(json.dumps(scr.state))   # 在临时状态上依次加：每句的承接位置取「上一句」的结束位置
        nxt = int(tmp.get("next_sid") or 1)
        t = _end_time(scr)
        changes, made = [], []
        for f in files:
            p = input_path(f)
            am = audio_meta(p)
            a, b = am.get("speech") or [0.0, am.get("dur") or 0.0]
            start = (float(at) if not made else t + gap - a) if at is not None else (0.0 if not scr.sentences and not made else t + gap - a)
            prev = sorted((x for x in (tmp.get("sentences") or {}).values() if float(x.get("start", 0)) <= start),
                          key=lambda x: (float(x.get("start", 0)), x["id"]))
            sid = f"s{nxt}"
            nxt += 1
            stem = Path(f).stem
            rec = {"id": sid, "file": ref_of(p), "fp": S.fingerprint(p), "alts": [], "text": "", "match": _name_of(stem), "start": round(start, 3),
                   "gain_db": 0.0, "ov": {}, "inherit_pos": S.end_pos(scr.resolve(prev[-1]["id"], tmp)) if prev else None,
                   "seeds": {"bed": int(zlib.crc32(stem.encode("utf-8"))), "room": 7}, "selected": None}
            tmp.setdefault("sentences", {})[sid] = rec
            changes.append((["sentences", sid], rec))
            made.append(sid)
            t = start + b
        changes.append((["next_sid"], nxt))
        scr.commit(_add_label(filled, alts_added, made), pre + changes)
        S.touch(scr)
        return {"made": made, "dup": dup, "filled": filled, "alts": alts_added, "skipped": skipped, "warnings": warns, "view": view(scr, client)}
    if action == "remove":
        sids = [x for x in (req.get("sids") or []) if x in scr.sentences]
        if not sids:
            return {"view": view(scr, client)}
        scr.commit(f"删除 {len(sids)} 句", [(["sentences", x], None, False) for x in sids])
        S.touch(scr)
        return {"view": view(scr, client)}
    if action == "clear_audio":   # 剧本上按 Delete 的第一下：清掉音频（主音频和备选），句子留着变成空位
        sids = [x for x in (req.get("sids") or []) if x in scr.sentences and scr.sentences[x].get("file")]
        if not sids:
            return {"view": view(scr, client), "cleared": []}
        ch = []
        for x in sids:
            s = scr.sentences[x]
            p = input_path(s.get("file"))
            dur = (audio_meta(p) or {}).get("dur") if p and p.is_file() else None
            est = float(dur or s.get("est") or est_seconds(s.get("text") or ""))
            ch += [(["sentences", x, "file"], None), (["sentences", x, "fp"], None), (["sentences", x, "alts"], []),
                   (["sentences", x, "selected"], None), (["sentences", x, "est"], round(est, 3))]   # 空位的长度 = 原来音频的长度：后面的句子不动
            if not s.get("match"):   # 名字留着：之后按名字还能把音频填回来
                ch.append((["sentences", x, "match"], Path(str(s.get("file"))).stem))
        scr.commit(f"清掉 {len(sids)} 句的音频（句子留着）" if len(sids) > 1 else f"清掉音频：{Path(str(scr.sentences[sids[0]].get('file'))).name}（句子留着）", ch)
        S.touch(scr)
        return {"view": view(scr, client), "cleared": sids}
    if action == "set_audio":
        sid = str(req["sid"])
        f = str(req.get("file") or "")
        p = input_path(f)
        if p is None:
            raise S.ScriptError("找不到这个音频")
        if not _ref_ok(scr, f, client):
            raise S.ScriptError("项目外的文件请用「加入… → 音频文件 / 整个文件夹」")
        shared = [k for k, x in scr.sentences.items() if k != sid and (x.get("file") == f or f in (x.get("alts") or []))]
        extra = [x for x in (req.get("alts") or []) if input_path(x) and x != f and _ref_ok(scr, x, client)]
        old_trim = scr.sentences[sid].get("trim") if scr.sentences[sid].get("file") != ref_of(p) else None
        changes, recompiled = fill_changes(scr, sid, p, extra, keep_alt=req.get("keep_alt", True))
        scr.commit(f"{'填入' if not scr.sentences[sid].get('file') else '换'}音频：{Path(f).name}"
                   + (f"（另有 {len(extra)} 个备选）" if extra else "") + ("（按写作格式编译路径）" if recompiled else "")
                   + (f"（和 {'、'.join(shared[:3])} 共用）" if shared else ""), changes)
        S.touch(scr)
        return {"view": view(scr, client), "shared": shared, "trim_cleared": old_trim or None}
    if action == "main_star":   # 右键「设为主版并加星」
        r = main_star(scr, str(req.get("sid") or ""), str(req.get("file") or ""), client)
        return {**r, "versions": versions_view(scr, str(req.get("sid"))), "view": view(scr, client)}
    if action == "comp":   # 对比与拼接的拼接：生成 <名字>_wpseqN.wav，加成这一句的备选
        r = comp_build(scr, str(req.get("sid") or ""), req.get("segs"), req.get("gaps"), client)
        return {**r, "view": view(scr, client)}
    if action == "reseed":
        sid = str(req["sid"])
        s = scr.sentences[sid]
        seeds = dict(s.get("seeds") or {"bed": 0, "room": 7})
        seeds["bed"] = int(zlib.crc32(f"{seeds.get('bed')}-{time.time()}".encode()))
        scr.commit("换一种底噪纹理", [(["sentences", sid, "seeds"], seeds)])
        S.touch(scr)
        return {"view": view(scr, client)}
    if action == "render":
        with D["render_lock"]:
            r = render_sentence(scr, str(req["sid"]), str(req.get("summary") or ""))
        return {**r, "versions": versions_view(scr, str(req["sid"])), "view": view(scr, client)}
    if action == "star":
        sid = str(req["sid"])
        n = req.get("n")
        if n is not None and not any(v["n"] == int(n) for v in scr.versions(sid)["versions"]):
            raise S.ScriptError("这个版本已经不在了")
        scr.commit(("加星 v%s" % n) if n is not None else "取消加星", [(["sentences", sid, "selected"], int(n) if n is not None else None)])
        S.touch(scr)
        return {"versions": versions_view(scr, sid), "view": view(scr, client)}
    if action == "preview":
        with D["render_lock"]:
            PROG.update({"busy": True, "i": 0, "n": len(scr.sentences), "what": "整段试听"})
            try:
                r = preview(scr, lambda i, n, s: PROG.update({"i": i + 1, "n": n}))
            finally:
                PROG["busy"] = False
        return {**r, "view": view(scr, client)}
    if action == "export":
        export(scr, req.get("options") or {})
        return {"started": True}
    if action == "import_writing":
        notes = []
        if req.get("doc") is not None:
            doc = req["doc"]
        else:
            try:
                doc, notes = mo.extract_doc(str(req.get("text") or ""))
            except mo.MotionError as e:   # JSON 本身坏了：说明 + 给 AI 的修改说明
                return {"ok": False, "parse_error": str(e), "errors": [], "warnings": [], "ignored": [],
                        "feedback": "你上一次给的写作格式 JSON 不是合法的 JSON，导入失败：\n\n" + str(e) +
                        "\n\n请修正后输出完整的 JSON（标准 JSON：英文双引号、不要注释、不要末尾逗号），放在一个 ```json 代码块里，不要省略任何一段。"}
        if isinstance(doc, dict) and json.dumps(doc.get("clips"), sort_keys=True) == json.dumps(mo.EXAMPLE.get("clips"), sort_keys=True):
            return {"ok": False, "example": True, "errors": [], "warnings": [], "ignored": []}   # 误贴了说明里的例子
        files = [f for f in (req.get("files") or []) if input_path(f)]
        if not files and not req.get("no_audio"):
            files = [f for g in (D["motion_candidates"](doc).get("candidates") or [])[:1] for f in g["files"]]
        r = import_writing(scr, doc, files, D["motion_field"](str((scr.state.get("defaults") or {}).get("bank") or "")), req.get("picks"))
        return {**r, "doc": doc, "files": files, "notes": notes, "view": view(scr, client)}
    if action == "import_old":
        return import_old(scr, str(req.get("path") or ""), client)
    raise S.ScriptError(f"不认识的操作：{action}")


def import_old(scr: S.Script, out_rel: str, client: str) -> dict:
    """旧记录（处理结果旁的 .json）→ 一句的配方。原文件不改写、不删除。补不了的项写明。"""
    p = D["safe"](out_rel)
    js = p.with_suffix(".json")
    if not js.is_file():
        raise S.ScriptError("这个文件旁边没有处理记录（.json），无法导入设置")
    j = json.loads(js.read_text(encoding="utf-8"))
    src = j.get("input")
    src_rel = None
    try:
        src_rel = D["rel"](Path(src).resolve()) if src else None
    except Exception:
        src_rel = None
    if src_rel is None or input_path(src_rel) is None:
        raise S.ScriptError(f"找不到原始音频：{src}")
    lacks = []
    o = (j.get("recipe") or {}).get("settings") or j.get("options")   # 新的处理结果旁边存的就是配方
    if not o:   # 很旧的记录：从各字段拼回设置
        o = {}
        pth = j.get("path")
        if pth and len(pth.get("keys") or []) > 1:
            o.update({"mode": "path", "path": pth})
        elif pth and pth.get("keys"):
            k = pth["keys"][0]
            o.update({"mode": "az", "az": k.get("az", 90), "el": k.get("el"), "dist": k.get("dist")})
        else:
            o.update({"mode": "R" if j.get("side") != "L" else "L"})
            lacks.append("位置（按耳侧处理）")
        fid = None
        if j.get("field"):
            fid = next((d.name for d in (ROOT / "data" / "hrir").glob("field_*") if d.name == j["field"] or j["field"] in d.name), None)
        if not fid:
            lacks.append("HRTF 库（用剧本默认）")
        else:
            o["bank"] = fid
        o["eq"] = j.get("eq") or []
        o["eq_on"] = True
        o["room"] = (j.get("room") or {}).get("amount", 0.0) if j.get("room") else 0.0
        o["room_ir"] = j.get("room_ir") or ((j.get("room") or {}).get("ir")) or ("synth" if int(j.get("renderer") or 1) < 2 else sc.ROOM_IR_DEFAULT)
        o["df_eq"] = (j.get("df_eq") or {}).get("strength", 0.0) if j.get("df_eq") else 0.0
        if j.get("dist_atten") is not None:
            o["dist_atten"] = j["dist_atten"]
        lacks.append("界面上的完整设置（旧记录只存了部分）")
    ov = {}
    for grp, keys in S.GROUPS.items():
        if any(k in o for k in keys):
            ov[grp] = {k: o.get(k, S.DEFAULTS.get(k)) for k in keys}
    sid, rec = S.new_sentence(scr, src_rel, S.fingerprint(input_path(src_rel)), _end_time(scr) + 0.8,
                              ov=ov, bed_seed=(j.get("seeds") or {}).get("bed"))
    rec["imported"] = {"from": out_rel, "lacks": lacks}
    if any(x.get("file") == src_rel for x in scr.sentences.values()):
        raise S.ScriptError("这个原始音频已经在剧本里了")
    scr.commit(f"从旧记录导入：{Path(out_rel).name}", [(["sentences", sid], rec), (["next_sid"], int(sid[1:]) + 1)])
    S.touch(scr)
    return {"sid": sid, "lacks": lacks, "view": view(scr, client)}


def _end_time(scr: S.Script) -> float:
    order = scr.ordered()
    if not order:
        return -0.8
    last = order[-1]
    lp = input_path(last.get("file"))
    return float(last.get("start", 0)) + (audio_meta(lp).get("speech", [0, 0])[1] if lp else float(last.get("est") or 2.0))
