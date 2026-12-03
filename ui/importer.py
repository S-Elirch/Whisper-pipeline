r"""
importer.py — 把一批音频放进剧本（第 123–125 行）：扫描 → 对上句子 / 空位 → 一次提交、一次撤销。

网页的「加入…」（选文件、整个文件夹、拖进时间线、文件栏勾选的）和 Agent 的 add_audio 都走这里。
  scan()   只算计划，不改剧本：每个文件去哪一句、当主音频还是备选、替换哪一条、为什么跳过。
  commit() 按同一份计划写入（重新算一遍，不信任传回来的计划），外部文件只拷用得上的。

规则：
  名字   = 原始文件名去掉最后一个「_…」（P001_n2 → P001；没有下划线就是整个文件名）；rule="whole" 时不拆。
  对上   = 句子的 match（名字）在文件名里按分隔符出现（K1 对 K1_n2，不对 K10_n2）。
  空位   = 同一句第一个（按文件名自然顺序）当主音频、其余备选；已有主音频的句子只追加备选。
  一对一 = 批量时一个文件只进一句；剧本里已有的文件（同路径，或同名且内容相同）跳过。
           内容相同但名字不同的不算重复（同一句台词 TTS 可能生成一模一样的文件，它们属于不同的句子）。两句同名时只填第一句，其余写进提示。
  对不上 = 剧本是按台本建的（有空位，或句子来自写台词 / 写作格式）时默认跳过（不在末尾新建）；in_order 时按顺序填进空位（每 per 个算一句）；没有空位时按名字新建。
  替换   = 这一句里已有同名（原始文件名）但内容不同的文件 → 换掉那一条（主音频换主音频、备选换备选）。
  台词   = 主音频旁边同名的 .txt / .lab：只填还没有台词的句子，去掉开头的表情标记。
  文件夹 = 记在剧本里（import_dir），「再扫一次」用。
"""
from __future__ import annotations

import os
import re
import unicodedata
import zlib
from pathlib import Path

from engine import script as S
import script_service as ss

AUDIO = {".wav", ".flac", ".mp3", ".ogg"}
SIDE = (".txt", ".lab")
MAX_FILES = 5000


class ImportError_(S.ScriptError):
    pass


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def name_of(stem: str, rule: str = "strip_last") -> str:
    """文件名（不含扩展名）→ 句子的名字。"""
    return stem if rule == "whole" else ss._name_of(stem)


def nat_key(s: str) -> list:
    """自然顺序：K2 在 K10 前面。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


_LAB_ALIGN = re.compile(r"^\s*\d+(\.\d+)?\s+\d+(\.\d+)?\s+\S+")


def clean_text(t: str) -> str:
    """台词：去掉开头的表情 / 符号标记（如 👂），多行并成一行，最多 300 字。"""
    t = " ".join(str(t or "").split())
    i = 0
    while i < len(t) and (t[i].isspace() or unicodedata.category(t[i]) in ("So", "Sk", "Cf", "Mn", "Co")):
        i += 1
    return t[i:].strip()[:300]


def sidecar_text(p: Path) -> str:
    """音频旁边同名的 .txt / .lab 里的台词；没有、太大、读不了、像对齐标注（时间 时间 标签）都返回空。"""
    for ext in SIDE:
        f = p.with_suffix(ext)
        try:
            if not f.is_file() or f.stat().st_size > 64 * 1024:
                continue
            raw = f.read_bytes()
        except OSError:
            continue
        for enc in ("utf-8-sig", "cp932", "gbk"):
            try:
                txt = raw.decode(enc)
                break
            except UnicodeDecodeError:
                txt = None
        if not txt:
            continue
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if not lines or (ext == ".lab" and all(_LAB_ALIGN.match(ln) for ln in lines[:5])):
            continue
        out = clean_text(" ".join(lines))
        if out:
            return out
    return ""


def _orig_of(s: dict, f: str) -> str:
    """句子里某个文件的原始文件名（拷进上传文件夹时可能加了 _2）。"""
    return str((s.get("orig") or {}).get(f) or Path(f).name)


def _dedupe(changes: list) -> list:
    """同一路径改了几次只留最后一次（commit 里同一路径出现两次会算错撤销的起点）。"""
    last = {}
    for i, ch in enumerate(changes):
        last[tuple(ch[0])] = i
    return [ch for i, ch in enumerate(changes) if last[tuple(ch[0])] == i]


# --------------------------------------------------------------------------- #
# 收集文件
# --------------------------------------------------------------------------- #
def _in_project(p: Path) -> str | None:
    try:
        return ss.D["rel"](p)
    except Exception:
        return None


def collect(req: dict, allow_outside: bool) -> dict:
    """req: files（项目里的相对路径，或本机绝对路径）、dir（文件夹）、recursive。
    返回 {"items": [{src, rel, orig, stem}], "other": {扩展名: 个数}, "missing": [..], "dir": 记下的文件夹}。"""
    items, other, missing, seen = [], {}, [], set()
    root = ss.ROOT

    def resolve(x: str) -> Path | None:
        x = str(x or "").strip()
        if not x:
            return None
        p = Path(x).expanduser()
        p = p if p.is_absolute() else root / x
        try:
            p = p.resolve()
        except OSError:
            return None
        if _in_project(p) is None and not allow_outside:
            raise ImportError_(f"只能加入项目里的文件：{x}")
        return p

    def add(p: Path) -> None:
        if len(items) >= MAX_FILES:
            raise ImportError_(f"一次最多 {MAX_FILES} 个文件")
        k = str(p).lower()
        if k in seen:
            return
        seen.add(k)
        items.append({"src": p, "rel": _in_project(p), "orig": p.name, "stem": p.stem})

    def walk_dir(d: Path) -> None:
        walk = d.rglob("*") if req.get("recursive") else d.iterdir()
        stems, files = set(), []
        for p in walk:
            try:
                if p.is_file() and "_decoded" not in p.parts:
                    files.append(p)
            except OSError:
                continue
        for p in files:
            if p.suffix.lower() in AUDIO:
                stems.add((p.parent, p.stem))
        for p in sorted(files, key=lambda q: nat_key(q.name)):
            ext = p.suffix.lower()
            if ext in AUDIO:
                add(p)
            elif ext in SIDE + (".json",) and (p.parent, p.stem) in stems:
                continue   # 音频旁边的台词 / 生成记录：不算杂项
            else:
                other[ext or "（无扩展名）"] = other.get(ext or "（无扩展名）", 0) + 1

    dirs_in_files = []
    for f in req.get("files") or []:
        p = resolve(f)
        if p is not None and p.is_dir():   # files 里给了文件夹：当整个文件夹扫
            dirs_in_files.append(p)
            walk_dir(p)
            continue
        if p is None or not p.is_file():
            missing.append(str(f))
            continue
        if p.suffix.lower() in AUDIO:
            add(p)
        else:
            other[p.suffix.lower() or "（无扩展名）"] = other.get(p.suffix.lower() or "（无扩展名）", 0) + 1
    d = None
    if req.get("dir"):
        d = resolve(req["dir"])
        if d is None or not d.is_dir():
            raise ImportError_(f"找不到文件夹：{req['dir']}")
        walk_dir(d)
    elif len(dirs_in_files) == 1:
        d = dirs_in_files[0]
    return {"items": items, "other": other, "missing": missing, "dir": str(d) if d else None}


# --------------------------------------------------------------------------- #
# 计划
# --------------------------------------------------------------------------- #
def plan(scr: S.Script, req: dict, allow_outside: bool = False) -> dict:
    """算出每个文件去哪里。opts：rule、in_order、per、override（{源路径: skip | alt | main | new}）。"""
    rule = "whole" if req.get("rule") == "whole" else "strip_last"
    in_order = bool(req.get("in_order"))
    per = max(1, min(20, int(req.get("per") or 1)))
    over = {str(k).lower(): v for k, v in (req.get("override") or {}).items()}
    got = collect(req, allow_outside)
    items = got["items"]
    for it in items:
        it["fp"] = S.fingerprint(it["src"])
        it["key"] = str(it["src"]).lower()
        it["show"] = it["rel"] or str(it["src"])
        # 逐行改：网页按显示的路径（项目里的相对路径）给，Agent 可能给绝对路径
        it["over"] = over.get(it["key"]) or over.get(it["show"].lower())
    order = scr.ordered()
    sents = {x["id"]: x for x in order}
    # 剧本里已有的文件：路径和内容（主音频 + 备选）
    have_path, have_sha = {}, {}
    for x in order:
        for f in ([x["file"]] if x.get("file") else []) + list(x.get("alts") or []):
            have_path.setdefault(f, x["id"])
            p = ss.input_path(f)
            if p is not None:   # 内容相同但名字不同的是另一句的音频（同一句台词 TTS 可能生成一模一样的文件），不算重复
                have_sha.setdefault((S.fingerprint(p)["sha"], _orig_of(x, f).lower()), (x["id"], f))
    rows = []       # 每个文件一行：{file, sid, role, why, name, text}
    by_sid: dict = {}

    def put(it, sid, role, why=""):
        r = {"file": it["show"], "orig": it["orig"], "sid": sid, "role": role, "why": why, "it": it,
             "name": sents[sid].get("match") if sid in sents else it.get("name")}
        rows.append(r)
        if sid and role in ("main", "alt", "replace"):
            by_sid.setdefault(sid, []).append(r)
        return r

    todo = []
    for it in sorted(items, key=lambda q: nat_key(q["orig"])):
        if it["rel"] and it["rel"] in have_path:
            put(it, have_path[it["rel"]], "dup", "已在剧本里")
        elif (it["fp"]["sha"], it["orig"].lower()) in have_sha:
            sid, f = have_sha[(it["fp"]["sha"], it["orig"].lower())]
            put(it, sid, "dup", "已在剧本里（同名、内容相同）")
        else:
            todo.append(it)
    # 同一批里同名、内容也相同的（比如子文件夹里的副本）只留第一个
    seen_sha, rest = {}, []
    for it in todo:
        k = (it["fp"]["sha"], it["orig"].lower())
        if k in seen_sha:
            put(it, None, "dup", f"和这一批的 {seen_sha[k]} 同名、内容相同")
        else:
            seen_sha[k] = it["show"]
            rest.append(it)
    # 对上句子（match）
    empty_now = {x["id"] for x in order if not x.get("file")}
    # 按台本建的剧本（写台词 / Agent add_lines 的空位、写作格式导入的句子，现在有没有音频都算）
    from_lines = bool(empty_now) or any(x.get("est") is not None or x.get("writing") or isinstance(x.get("pending"), dict) for x in order)
    filled_by_batch: set = set()
    unmatched = []
    notes = []
    for it in rest:
        stem = Path(it["orig"]).stem
        hits = [x for x in order if ss._slot_match(x, stem)]
        if not hits:
            unmatched.append(it)
            continue
        if len(hits) > 1:
            # 两句同名：优先还没有音频的那句（按时间顺序第一个），其余写进提示
            hits.sort(key=lambda x: (bool(x.get("file")), 0))
            notes.append(f"{it['orig']} 对上了 {len(hits)} 句（{'、'.join(h['id'] for h in hits[:4])}），只放进 {hits[0]['id']}")
        x = hits[0]
        sid = x["id"]
        o = it["over"]
        if o == "skip":
            put(it, sid, "skip", "你选了跳过")
            continue
        # 替换：这一句已有同名（原始文件名）的文件
        same = [f for f in ([x["file"]] if x.get("file") else []) + list(x.get("alts") or [])
                if _orig_of(x, f).lower() == it["orig"].lower()]
        if same and o != "alt":
            r = put(it, sid, "replace", f"换掉内容不同的 {Path(same[0]).name}")
            r["old"] = same[0]
            continue
        if sid in empty_now and sid not in filled_by_batch:
            filled_by_batch.add(sid)
            put(it, sid, "main", "填入空位")
        elif o == "main" and x.get("file"):
            put(it, sid, "main", "换成新的（原来的变成备选）")
        else:
            put(it, sid, "alt", "加为备选")
    # 对不上的
    slots_left = [x["id"] for x in order if x["id"] in empty_now and x["id"] not in filled_by_batch]
    new_groups: dict = {}
    if in_order and unmatched:
        unmatched.sort(key=lambda q: nat_key(q["orig"]))
        for i in range(0, len(unmatched), per):
            chunk = unmatched[i:i + per]
            if not slots_left:
                for it in chunk:
                    put(it, None, "skip", "空位不够了")
                continue
            sid = slots_left.pop(0)
            put(chunk[0], sid, "main", "按顺序填进空位")
            for it in chunk[1:]:
                put(it, sid, "alt", "按顺序填进空位（备选）")
    else:
        for it in unmatched:
            o = it["over"]
            if o == "skip" or (from_lines and o != "new"):   # 剧本是按台本建的：对不上的默认不在末尾新建
                put(it, None, "skip", "对不上任何句子（剧本是按台本建的，默认不在末尾新建）" if o != "skip" else "你选了跳过")
            else:
                nm = name_of(Path(it["orig"]).stem, rule)
                it["name"] = nm
                new_groups.setdefault(nm.lower(), {"name": nm, "items": []})["items"].append(it)
    news = []
    for g in sorted(new_groups.values(), key=lambda g: nat_key(g["name"])):
        its = sorted(g["items"], key=lambda q: nat_key(q["orig"]))
        news.append({"name": g["name"], "items": its})
        put(its[0], None, "new", "新建一句")["group"] = g["name"]
        for it in its[1:]:
            put(it, None, "new_alt", "新建一句（备选）")["group"] = g["name"]
    # 台词：主音频旁的 .txt / .lab（拖进来的文件夹 / 文件：网页读好的同名 .txt 在 side_texts 里），只填空台词
    side = {str(k).lower(): clean_text(v) for k, v in (req.get("side_texts") or {}).items() if isinstance(v, str)}

    def sidecar(it) -> str:
        return sidecar_text(it["src"]) or side.get(Path(it["orig"]).stem.lower(), "")

    texts = {}
    for sid, rs in by_sid.items():
        m = next((r for r in rs if r["role"] == "main"), None)
        if m and not (sents[sid].get("text") or "").strip():
            t = sidecar(m["it"])
            if t:
                texts[sid] = t
                m["text"] = t
    for g in news:
        t = sidecar(g["items"][0])
        g["text"] = t
        if t:
            next(r for r in rows if r["role"] == "new" and r.get("group") == g["name"])["text"] = t
    counts = {}
    for r in rows:
        counts[r["role"]] = counts.get(r["role"], 0) + 1
    # 预览只在需要判断时出现：全是「新建一句、一组一个文件」就直接放
    review = any(r["role"] != "new" for r in rows) or bool(notes) or bool(got["missing"])
    return {"rows": rows, "news": news, "texts": texts, "counts": counts, "other": got["other"], "missing": got["missing"],
            "dir": got["dir"], "notes": notes, "slots_left": len(slots_left), "review": review, "rule": rule}


def public(p: dict) -> dict:
    """给网页 / Agent 看的计划（去掉内部字段）。"""
    rows = [{k: v for k, v in r.items() if k != "it"} for r in p["rows"]]
    return {"rows": rows, "counts": p["counts"], "other": p["other"], "missing": p["missing"], "notes": p["notes"],
            "slots_left": p["slots_left"], "review": p["review"], "rule": p["rule"], "dir": p["dir"],
            "new": [{"name": g["name"], "files": [it["orig"] for it in g["items"]], "text": g.get("text", "")} for g in p["news"]]}


def summary(p: dict) -> str:
    c = p["counts"]
    parts = [f"填入 {c['main']} 句" if c.get("main") else "", f"{c['alt']} 个备选" if c.get("alt") else "",
             f"替换 {c['replace']} 个" if c.get("replace") else "", f"新建 {len(p['news'])} 句" if p["news"] else "",
             f"跳过 {c['skip']} 个" if c.get("skip") else "", f"已在剧本里 {c['dup']} 个" if c.get("dup") else ""]
    s = "、".join(x for x in parts if x) or "没有要加入的音频"
    if p.get("missing"):
        s += "；找不到：" + "、".join(Path(m).name or m for m in p["missing"][:5]) + (" …" if len(p["missing"]) > 5 else "")
    if p["other"]:
        s += "；不是音频（没动）：" + "、".join(f"{k} {v} 个" for k, v in sorted(p["other"].items()))
    return s


# --------------------------------------------------------------------------- #
# 提交
# --------------------------------------------------------------------------- #
def commit(scr: S.Script, req: dict, allow_outside: bool = False, at: float | None = None, gap: float = 0.8) -> dict:
    p = plan(scr, req, allow_outside)
    sub = scr.state.get("name") or scr.dir.name   # 和网页拖入一样：上传文件夹按剧本显示名分
    copied: dict = {}

    mode = ((ss.D.get("settings") or (lambda: {}))().get("audio_mode") or "inplace")

    def land(it) -> str:
        """项目里的直接引用；项目外的：「原地使用」（默认）记下本机的绝对路径，不拷贝；「拷进项目」拷进 media/<剧本名>/
        （内容相同的复用，只拷用得上的）。"""
        if it["rel"]:
            return it["rel"]
        if mode != "copy":
            return ss.ref_of(it["src"])
        if it["key"] not in copied:
            copied[it["key"]] = ss.D["copy_in"](it["src"], sub)["path"]
        return copied[it["key"]]

    changes, skipped, warns = [], [], list(p["notes"])
    filled, alts_added, replaced = [], [], []
    orig_new: dict = {}   # sid → {相对路径: 原始文件名}

    def note_orig(sid, f, it):
        if Path(f).name != it["orig"]:
            orig_new.setdefault(sid, {})[f] = it["orig"]

    for sid in [x["id"] for x in scr.ordered()]:
        rs = [r for r in p["rows"] if r["sid"] == sid and r["role"] in ("main", "alt", "replace")]
        if not rs:
            continue
        s = scr.sentences[sid]
        file_now, alts_now = s.get("file"), list(s.get("alts") or [])
        sch = []
        mains = [r for r in rs if r["role"] == "main"]
        extra = [r for r in rs if r["role"] == "alt"]
        while mains:
            m = mains.pop(0)
            f = land(m["it"])
            try:
                ch, _ = ss.fill_changes(scr, sid, ss.input_path(f), [])
            except S.ScriptError as e:
                skipped.append({"file": m["file"], "why": str(e)})
                if extra and not file_now:     # 下一个备选顶上来当主音频
                    mains.append(extra.pop(0))
                continue
            sch += ch
            if file_now:
                alts_now = [file_now] + [a for a in alts_now if a != f]
            file_now = f
            note_orig(sid, f, m["it"])
            filled.append(sid)
            break
        for r in rs:
            if r["role"] != "replace":
                continue
            f = land(r["it"])
            note_orig(sid, f, r["it"])
            if r["old"] == file_now:
                try:
                    ch, _ = ss.fill_changes(scr, sid, ss.input_path(f), [], keep_alt=False)
                except S.ScriptError as e:
                    skipped.append({"file": r["file"], "why": str(e)})
                    continue
                sch += ch
                file_now = f
            else:
                alts_now = [f if a == r["old"] else a for a in alts_now]
            replaced.append({"sid": sid, "old": r["old"], "new": f})
        more = []
        for r in extra:
            f = land(r["it"])
            if f != file_now and f not in alts_now:
                alts_now.append(f)
                more.append(f)
                note_orig(sid, f, r["it"])
        if more:
            alts_added.append({"sid": sid, "files": more})
        sch.append((["sentences", sid, "alts"], [a for a in alts_now if a != file_now]))
        if sid in p["texts"] and not (s.get("text") or "").strip():
            sch.append((["sentences", sid, "text"], p["texts"][sid]))
        changes += sch
        w = s.get("writing") or (s["pending"] if isinstance(s.get("pending"), dict) else {})
        if w.get("clip") and more:
            warns += ss.alt_hints(str(s.get("match") or sid), w["clip"], w.get("pose", "upright"), w.get("frame", "head"),
                                  ss.D["motion_field"](scr.resolve(sid).get("bank") or ""), more)
    for sid, m in orig_new.items():
        changes.append((["sentences", sid, "orig"], {**(scr.sentences[sid].get("orig") or {}), **m}))
    made = []
    if p["news"]:
        entries = []
        for g in p["news"]:
            fs = [land(it) for it in g["items"]]
            entries.append({"file": fs[0], "alts": fs[1:], "match": g["name"], "text": g.get("text", ""),
                            "orig": {f: it["orig"] for f, it in zip(fs, g["items"]) if Path(f).name != it["orig"]}})
        ch, made = new_sentences(scr, entries, at=at, gap=gap)
        changes += ch
    if p["dir"]:
        changes.append((["import_dir"], p["dir"]))
    real = [c for c in changes if c[0] != ["import_dir"]]
    g = {}
    if real:
        g = scr.commit("加入：" + summary({**p, "other": {}}), _dedupe(changes))
        S.touch(scr)
    elif p["dir"] and scr.state.get("import_dir") != p["dir"]:
        g = scr.commit("记下导入的文件夹", changes)
    return {"plan": public(p), "made": made, "filled": filled, "alts": alts_added, "replaced": replaced, "skipped": skipped,
            "dup": [r["file"] for r in p["rows"] if r["role"] == "dup"], "warnings": warns, "g": g.get("g"),
            "copied": len(copied), "summary": summary(p)}


def new_sentences(scr: S.Script, entries: list, at: float | None = None, gap: float = 0.8) -> tuple[list, list]:
    """在末尾（或 at 处）依次新建句子：每句接在上一句后面（按说话部分对齐），承接上一句的结束位置。
    entries: [{file, alts, match, text, orig}]。返回 (改动, 新句子 id)。"""
    import json

    tmp = json.loads(json.dumps(scr.state))
    nxt = int(tmp.get("next_sid") or 1)
    t = ss._end_time(scr)
    changes, made = [], []
    for e in entries:
        p = ss.input_path(e["file"])
        am = ss.audio_meta(p)
        a, b = am.get("speech") or [0.0, am.get("dur") or 0.0]
        start = (float(at) if not made else t + gap - a) if at is not None else (0.0 if not scr.sentences and not made else t + gap - a)
        prev = sorted((x for x in (tmp.get("sentences") or {}).values() if float(x.get("start", 0)) <= start),
                      key=lambda x: (float(x.get("start", 0)), x["id"]))
        sid = f"s{nxt}"
        nxt += 1
        stem = Path(e["file"]).stem
        rec = {"id": sid, "file": e["file"], "fp": S.fingerprint(p), "alts": list(e.get("alts") or []), "text": e.get("text") or "",
               "match": e.get("match") or None, "start": round(start, 3), "gain_db": 0.0, "ov": {},
               "inherit_pos": S.end_pos(scr.resolve(prev[-1]["id"], tmp)) if prev else None,
               "seeds": {"bed": int(zlib.crc32(stem.encode("utf-8"))), "room": 7}, "selected": None}
        if e.get("orig"):
            rec["orig"] = e["orig"]
        tmp.setdefault("sentences", {})[sid] = rec
        changes.append((["sentences", sid], rec))
        made.append(sid)
        t = start + b
    changes.append((["next_sid"], nxt))
    return changes, made


# --------------------------------------------------------------------------- #
# 台本：粘贴或拖进来的台本，和音频走同一套「对上 → 预览 → 一步提交」
# --------------------------------------------------------------------------- #
_DRIVE = re.compile(r"^\s*[A-Za-z]:[\\/]")
_NAMED_LINE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_\-]{0,23})\s*[:：]\s*(.*\S)\s*$")
FMT_T = {"list": "列表（| 分隔：音频|说话人|语言|台词）", "tab": "Tab 分隔（名字⇥台词）", "named": "「名字：台词」",
         "plain": "每行只有台词", "csv": "CSV（名字,台词）", "mixed": "几种写法混着"}


def _base(s: str) -> str:
    return re.split(r"[\\/]", str(s).strip())[-1]


def _looks_audio(s: str) -> bool:
    return Path(_base(s)).suffix.lower() in AUDIO or bool(re.search(r"[\\/]", s))


def parse_script(text: str, fmt: str | None = None) -> tuple[list[dict], str]:
    """台本 → [{name, text, audio}]（name 没写时为 None，audio 只有 list 写了路径时才有），和认出的写法。
    认的写法（逐行判断）：
      list   含「|」：第一段是音频（路径或文件名），名字 = 文件名去掉后缀，台词 = 最后一段（GPT-SoVITS、Style-Bert-VITS2 的 .list）
      tab    含 Tab：名字⇥台词（第一段像音频文件时同 list）
      named  「名字：台词」（全角半角冒号都行；「D:\\…」这种盘符开头的不算名字）
      plain  只有台词
      csv    fmt="csv" 时按逗号：名字,台词"""
    import csv
    import io

    out, kinds = [], set()
    t = str(text or "").lstrip("\ufeff")
    rows = []
    if fmt == "csv":
        for rec in csv.reader(io.StringIO(t)):
            rec = [c.strip() for c in rec]
            if len([c for c in rec if c]) >= 2:
                rows.append(("csv", rec))
            elif rec and rec[0]:
                rows.append(("plain", rec[0]))
    else:
        for raw in t.splitlines():
            if not raw.strip():
                continue
            if "|" in raw:
                rows.append(("list", [c.strip() for c in raw.split("|")]))
            elif "\t" in raw:
                rows.append(("tab", [c.strip() for c in raw.split("\t")]))
            elif not _DRIVE.match(raw) and _NAMED_LINE.match(raw):
                m = _NAMED_LINE.match(raw)
                rows.append(("named", [m.group(1), m.group(2)]))
            else:
                rows.append(("plain", raw.strip()))
    for kind, v in rows:
        kinds.add(kind)
        if kind == "plain":
            out.append({"name": None, "text": clean_text(v), "audio": None})
            continue
        first, last = v[0], v[-1] if len(v) > 1 else ""
        is_file = _looks_audio(first)
        name = Path(_base(first)).stem if (is_file or kind == "list") else first
        audio = first if is_file and re.search(r"[\\/]", first) else None   # 只有写了路径的才去找音频；只写文件名的就是名字
        name = S.clean_match(name, 40)
        out.append({"name": name, "text": clean_text(last), "audio": audio})
    out = [o for o in out if o["text"] or o["audio"]]
    fmt_out = next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "plain")
    return out[:2000], fmt_out


def _ref_audio(scr: S.Script, s: str) -> Path | None:
    """list 里写的音频：本机完整路径找得到就用；只有文件名、或在别的电脑上生成的（路径不存在）返回 None（留空位）。"""
    q = Path(str(s).strip())
    if not q.is_absolute():
        return None
    try:
        q = q.resolve()
    except OSError:
        return None
    return q if q.is_file() and q.suffix.lower() in AUDIO else None


def plan_lines(scr: S.Script, req: dict) -> dict:
    """台本的计划：每行去哪一句。
    对上 = list 里的音频已经在剧本里（同路径或同内容）→ 那一句；否则名字（不分大小写）= 句子的名字。
    对上的：没台词 → 填台词；台词不同 → 换成台本的（默认，可以逐行改成保留）；一样 → 不动。
    对不上的：in_order 时按顺序填进还没有台词的句子；否则新建（list 写的音频找得到就一起放进来，找不到就是空位）。
    override：{行号: skip | keep | over | new}。"""
    items, fmt = parse_script(str(req.get("text") or ""), req.get("fmt"))
    over = {str(k): v for k, v in (req.get("override") or {}).items()}
    in_order = bool(req.get("in_order"))
    order = scr.ordered()
    sents = {x["id"]: x for x in order}
    by_name: dict = {}
    for x in order:
        if x.get("match"):
            by_name.setdefault(str(x["match"]).lower(), x["id"])
    have_ref, have_sha = {}, {}
    for x in order:
        for f in ([x["file"]] if x.get("file") else []) + list(x.get("alts") or []):
            have_ref.setdefault(os.path.normcase(str(ss.input_path(f) or f)), x["id"])
            p = ss.input_path(f)
            if p is not None:
                have_sha.setdefault(S.fingerprint(p)["sha"], x["id"])
    # 没写名字的行：接着剧本里已有的 L 编号
    n = max([int(m.group(1)) for m in (re.fullmatch(r"L(\d+)", str(x.get("match") or "")) for x in order) if m] or [0])
    rows, used, notes, seen = [], set(), [], {}
    for i, it in enumerate(items):
        auto = it["name"] is None
        if auto:
            n += 1
            it["name"] = f"L{n:03d}"
        ap = _ref_audio(scr, it["audio"]) if it["audio"] else None
        r = {"i": i, "name": it["name"], "text": it["text"], "audio": it["audio"], "audio_ok": ap is not None,
             "auto": auto, "sid": None, "role": "new", "why": "", "old": "", "_ap": ap}
        k = it["name"].lower()
        if k in seen:
            notes.append(f"台本里「{it['name']}」出现了不止一次（第 {seen[k] + 1}、{i + 1} 行），只有第一行对上已有的句子")
        sid = None
        if ap is not None:
            sid = have_ref.get(os.path.normcase(str(ap))) or have_sha.get(S.fingerprint(ap)["sha"])
        if sid is None and k not in seen and not auto:
            sid = by_name.get(k) or by_name.get(name_of(it["name"]).lower())   # L001_1（list 里的文件名）也对上 L001
        seen.setdefault(k, i)
        if sid and sid not in used:
            used.add(sid)
            x = sents[sid]
            r["sid"] = sid
            old = (x.get("text") or "").strip()
            o = over.get(str(i))
            if not old:
                r["role"], r["why"] = "fill", "填台词"
            elif old == it["text"]:
                r["role"], r["why"] = "same", "台词一样"
            elif o == "keep":
                r["role"], r["why"], r["old"] = "keep", "保留原来的台词", old
            else:
                r["role"], r["why"], r["old"] = "over", "换成台本的台词", old
            if o == "skip":
                r["role"], r["why"] = "skip", "你选了跳过"
            if ap is not None and r["role"] != "skip":
                inside = {os.path.normcase(str(ss.input_path(f) or "")) for f in ([x["file"]] if x.get("file") else []) + list(x.get("alts") or [])}
                if os.path.normcase(str(ap)) not in inside and S.fingerprint(ap)["sha"] != ((x.get("fp") or {}).get("sha")):
                    r["add_audio"] = "main" if not x.get("file") else "alt"
        rows.append(r)
    # 对不上的：按顺序填进还没有台词的句子，或新建
    free = [x["id"] for x in order if not (x.get("text") or "").strip() and x["id"] not in used]
    unmatched = [r for r in rows if r["sid"] is None]
    if in_order:
        for r in unmatched:
            if over.get(str(r["i"])) == "skip":
                r["role"], r["why"] = "skip", "你选了跳过"
            elif free:
                r["sid"] = free.pop(0)
                r["role"], r["why"] = "order", "按顺序填台词"
                if r["_ap"] is not None:
                    r["add_audio"] = "main" if not sents[r["sid"]].get("file") else "alt"
            else:
                r["role"], r["why"] = "new", "没有还空着台词的句子了：新建"
    for r in rows:
        if r["sid"] is None and r["role"] == "new":
            if over.get(str(r["i"])) == "skip":
                r["role"], r["why"] = "skip", "你选了跳过"
            else:
                r["why"] = "新建一句（带音频）" if r["_ap"] is not None else (
                    f"新建空位（音频 {_base(r['audio'])} 在这台电脑上找不到）" if r["audio"] else "新建空位")
    counts: dict = {}
    for r in rows:
        counts[r["role"]] = counts.get(r["role"], 0) + 1
    n_audio = sum(1 for r in rows if r["_ap"] is not None and r["role"] not in ("skip",))
    n_missing = sum(1 for r in rows if r["audio"] and r["_ap"] is None)
    # 预览只在需要判断时出现：全是新建空位（写台词的老用法）就直接放
    review = any(r["role"] != "new" or r["_ap"] is not None for r in rows) or bool(notes) or bool(unmatched and free and not in_order)
    return {"rows": rows, "fmt": fmt, "fmt_t": FMT_T.get(fmt, fmt), "counts": counts, "notes": notes[:10], "review": review,
            "free": len(free) + (sum(1 for r in rows if r["role"] == "order") if in_order else 0),
            "unmatched": len(unmatched), "n_audio": n_audio, "n_missing": n_missing}


def lines_summary(p: dict) -> str:
    c = p["counts"]
    parts = [f"填台词 {c.get('fill', 0) + c.get('order', 0)} 句" if c.get("fill") or c.get("order") else "",
             f"换台词 {c['over']} 句" if c.get("over") else "", f"新建 {c['new']} 句" if c.get("new") else "",
             f"其中带音频 {p['n_audio']} 句" if p["n_audio"] else "", f"跳过 {c['skip']} 行" if c.get("skip") else "",
             f"台词一样 {c['same']} 句" if c.get("same") else "", f"保留原台词 {c['keep']} 句" if c.get("keep") else ""]
    s = "、".join(x for x in parts if x) or "台本里没有能放进来的行"
    if p["n_missing"]:
        s += f"；{p['n_missing']} 个音频在这台电脑上找不到（先留空位，之后放文件夹按名字填）"
    return s


def public_lines(p: dict) -> dict:
    return {**{k: v for k, v in p.items() if k != "rows"},
            "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in p["rows"]], "summary": lines_summary(p)}


def commit_lines(scr: S.Script, req: dict, gap: float = 0.8) -> dict:
    """按 plan_lines 的计划一步写入（重新算一遍）。list 里找得到的音频按设置原地使用或拷进项目。"""
    import json

    p = plan_lines(scr, req)
    sub = scr.state.get("name") or scr.dir.name
    mode = ((ss.D.get("settings") or (lambda: {}))().get("audio_mode") or "inplace")

    def land(ap: Path) -> str:
        rel = _in_project(ap)
        if rel:
            return rel
        return ss.ref_of(ap) if mode != "copy" else ss.D["copy_in"](ap, sub)["path"]

    changes, warns = [], list(p["notes"])
    filled, made = [], []
    for r in p["rows"]:
        if r["sid"] is None or r["role"] in ("skip", "same", "keep"):
            continue
        sid = r["sid"]
        if r["role"] in ("fill", "over", "order"):
            changes.append((["sentences", sid, "text"], r["text"][:300]))
            if r["role"] == "order" and not scr.sentences[sid].get("match"):
                changes.append((["sentences", sid, "match"], r["name"]))
            filled.append(sid)
        if r.get("add_audio") and r["_ap"] is not None:
            f = land(r["_ap"])
            x = scr.sentences[sid]
            if r["add_audio"] == "main":
                ch, _ = ss.fill_changes(scr, sid, ss.input_path(f), [])
                changes += ch
            else:
                changes.append((["sentences", sid, "alts"], list(x.get("alts") or []) + [f]))
    news = [r for r in p["rows"] if r["sid"] is None and r["role"] == "new"]
    if news:
        if req.get("after") and all(r["_ap"] is None for r in news) and not changes:   # 写台词：插在选中的一句后面
            res = ss.add_slots(scr, [{"text": r["text"], "match": r["name"]} for r in news], req["after"])
            return {"plan": public_lines(p), "made": res["made"], "filled": [], "warnings": warns, "g": res.get("g"),
                    "summary": lines_summary(p)}
        tmp = json.loads(json.dumps(scr.state))
        nxt = int(tmp.get("next_sid") or 1)
        t = ss._end_time(scr)
        for r in news:
            sid = f"s{nxt}"
            nxt += 1
            prev = sorted(tmp.get("sentences", {}).values(), key=lambda x: (float(x.get("start", 0)), x["id"]))
            inh = S.end_pos(scr.resolve(prev[-1]["id"], tmp)) if prev else None
            if r["_ap"] is not None:
                f = land(r["_ap"])
                ap = ss.input_path(f)
                am = ss.audio_meta(ap)
                a, b = am.get("speech") or [0.0, am.get("dur") or 0.0]
                start = 0.0 if not tmp.get("sentences") else t + gap - a
                rec = {"id": sid, "file": f, "fp": S.fingerprint(ap), "alts": [], "text": r["text"], "match": r["name"],
                       "start": round(max(0.0, start), 3), "gain_db": 0.0, "ov": {}, "inherit_pos": inh,
                       "seeds": {"bed": int(zlib.crc32(Path(f).stem.encode("utf-8"))), "room": 7}, "selected": None}
                if Path(f).name != _base(r["audio"]):
                    rec["orig"] = {f: _base(r["audio"])}
                t = rec["start"] + b
            else:
                est = ss.est_seconds(r["text"])
                start = 0.0 if not tmp.get("sentences") else t + gap
                rec = {"id": sid, "file": None, "fp": None, "alts": [], "text": r["text"], "label": "", "match": r["name"],
                       "start": round(max(0.0, start), 3), "gain_db": 0.0, "ov": {}, "inherit_pos": inh,
                       "seeds": {"bed": int(zlib.crc32(r["name"].encode("utf-8"))), "room": 7}, "selected": None, "est": est}
                t = rec["start"] + est
            tmp.setdefault("sentences", {})[sid] = rec
            changes.append((["sentences", sid], rec))
            made.append(sid)
        changes.append((["next_sid"], nxt))
    g = {}
    if changes:
        g = scr.commit("台本：" + lines_summary(p), _dedupe(changes))
        S.touch(scr)
    return {"plan": public_lines(p), "made": made, "filled": filled, "warnings": warns, "g": g.get("g"), "summary": lines_summary(p)}
