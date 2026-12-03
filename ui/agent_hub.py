r"""
agent_hub.py — Agent（经本地 MCP 服务）和网页之间的协调：编辑锁、实时推送、在网页上问用户、留言、收回控制。

- Agent 的修改照常走 /api/script（client = "agent"）。Agent 第一次修改时抢到剧本的编辑锁（网页变只读，播放照常）；
  约 20 秒没有新的调用、或 Agent 说「改完了」时释放。网页点「收回控制」立即释放，Agent 下一次调用收到说明并应停下。
- 网页用 /api/events（Server-Sent Events）收推送：剧本改了哪几句、Agent 在改哪一句、Agent 的状态、待回答的问题。
  有没有网页开着，看有没有连着的推送连接。
- 「问用户」：问题显示在网页上（可点选项、快捷反馈或打字）；网页没开时立刻返回，Agent 改在 AI 应用里问。
- 留言：Agent 工作中网页上打的字，附在它下一次调用的返回里。Agent 不在工作时输入框变灰。
- 一轮（round）：从 Agent 开始改到结束，记下它提交的历史组；网页重新打开时显示离开期间的修改，可「撤销这一轮」。
- 多个 Agent：每个 MCP 连接有自己的客户端名（agent:<应用名>:<编号>）。可以同时连着、同时读；修改轮流来——
  一个 Agent 在编辑时（说改完了或约 20 秒没操作之前），别的 Agent 的修改、提问被拒绝并说明是谁在改。
  「收回控制」对所有 Agent 生效。只有旧版 MCP 服务用的 "agent" 这一个名字。
"""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid

AGENT = "agent"          # Agent 客户端名的前缀（agent:<应用名>:<编号>；旧版就是 "agent"）
IDLE = 20.0              # 没有调用多久算这一段工作结束（和剧本编辑锁的 20 秒一致）
_L = threading.RLock()
_SUBS: list[queue.Queue] = []
HEARTBEAT = 5.0          # 秒；心跳写不出去才知道网页关了
ST = {
    "active": False, "script": None, "title": "", "since": 0.0, "last": 0.0, "last_try": 0.0,
    "revoked": False, "revoked_at": 0.0, "focus": None, "doing": "", "summary": "",
    "who": None, "last_who": None,   # 正在编辑的 Agent（客户端名）、最近一个编辑过的
    "round": None,        # {"id", "script", "gs": [历史组号], "sids": [...], "started", "ended", "acked": bool, "summary"}
    "question": None,     # {"id", "text", "options", "quick", "asked", "answer", "answered_at"}
    "notes": [],          # 网页留言：[{"text", "time"}]，下一次调用时取走
    "follow_hint": True,
    "page_script": None,
}
_ANSWER = threading.Condition(_L)
D: dict = {}             # init 注入：claims（script_service.CLAIMS）、open_script、undo_to


def init(**deps) -> None:
    D.update(deps)


def is_agent(client: str) -> bool:
    return client == AGENT or str(client).startswith(AGENT + ":")


_NAMES = {"claude-ai": "Claude", "claude": "Claude", "claude-desktop": "Claude", "claude-code": "Claude Code",
          "codex": "Codex", "codex-mcp-client": "Codex", "cursor": "Cursor", "vscode": "VS Code"}


def name_of(client: str | None) -> str:
    """客户端名 → 给人看的名字（agent:claude-ai:3f2a → Claude）。"""
    if not client:
        return ""
    parts = str(client).split(":")
    if len(parts) < 2 or not parts[1]:
        return "Agent"
    n = parts[1]
    return _NAMES.get(n.lower(), n)


# --------------------------------------------------------------------------- #
# 推送
# --------------------------------------------------------------------------- #
def subscribe() -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=200)
    with _L:
        _SUBS.append(q)
    q.put(("agent", public()))
    return q


def unsubscribe(q: queue.Queue) -> None:
    with _L:
        if q in _SUBS:
            _SUBS.remove(q)


def pages_open() -> int:
    with _L:
        return len(_SUBS)


def publish(kind: str, data: dict) -> None:
    with _L:
        subs = list(_SUBS)
    for q in subs:
        try:
            q.put_nowait((kind, data))
        except queue.Full:
            pass


def sse_loop(wfile, q: queue.Queue, alive) -> None:
    """把推送写给一个网页（每 HEARTBEAT 秒一个心跳注释，断开时返回；关掉的网页最多约 10 秒后不再算作开着）。"""
    while alive():
        try:
            kind, data = q.get(timeout=HEARTBEAT)
            msg = f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        except queue.Empty:
            msg = ": ping\n\n"
        try:
            wfile.write(msg.encode("utf-8"))
            wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


# --------------------------------------------------------------------------- #
# 状态
# --------------------------------------------------------------------------- #
def _tick() -> None:
    """过期：约 20 秒没有调用 → 这一段工作结束；收回控制的标记在 Agent 停止尝试 20 秒后清掉。"""
    now = time.time()
    if ST["active"] and now - ST["last"] > IDLE:
        _end("（约 20 秒没有新的操作，自动结束）", auto=True)
    if ST["revoked"] and now - ST["last_try"] > IDLE:
        ST["revoked"] = False


def public() -> dict:
    with _L:
        _tick()
        r = ST["round"]
        q = ST["question"]
        return {"active": ST["active"], "script": ST["script"], "title": ST["title"], "focus": ST["focus"], "doing": ST["doing"],
                "who": ST["who"] if ST["active"] else None, "agent": name_of(ST["who"] if ST["active"] else ST["last_who"]),
                "revoked": ST["revoked"], "summary": ST["summary"],
                "round": None if not r else {k: r[k] for k in ("id", "script", "sids", "started", "ended", "acked", "summary")} | {"n": len(r["gs"]), "agent": name_of(r.get("who"))},
                "question": None if not q or q.get("answer") is not None else {k: q[k] for k in ("id", "text", "options", "quick", "asked", "ab")} | {"agent": name_of(q.get("who")), "confirm": bool(q.get("confirm"))},
                "notes": len(ST["notes"]), "pages": len(_SUBS), "page_script": ST["page_script"]}


def _broadcast() -> None:
    publish("agent", public())


def _end(summary: str = "", auto: bool = False) -> None:
    name = ST["script"]
    c = D.get("claims", {}).get(name) if name else None
    if c and is_agent(c[0]):
        D["claims"].pop(name, None)
    ST["active"] = False
    if ST["who"]:
        ST["last_who"] = ST["who"]
    ST["who"] = None
    ST["doing"] = ""
    if summary:
        ST["summary"] = summary
    r = ST["round"]
    if r and not r.get("ended"):
        r["ended"] = time.time()
        if summary and not auto:
            r["summary"] = summary
    q = ST["question"]
    if q and q.get("answer") is None:
        ST["question"] = None
    ST["notes"] = []


# --------------------------------------------------------------------------- #
# Agent 这一侧（ui_server 在 /api/script 的 client == "agent" 时调用）
# --------------------------------------------------------------------------- #
class Revoked(Exception):
    pass


class Busy(Revoked):
    """另一个 Agent 正在编辑。"""


def _busy_msg(who: str) -> str:
    other = name_of(ST["who"])
    if ST["who"] and name_of(ST["who"]) == name_of(who):
        other += "（另一个连接）"
    ago = max(0, round(time.time() - ST["last"]))
    return (f"另一个 Agent（{other}）正在编辑剧本「{ST['title'] or ST['script']}」（{ago} 秒前还在操作），现在不能修改或在网页上提问。"
            f"可以先用只读工具（status、read_script、history）看情况；等它调用 done、或约 {int(IDLE)} 秒没有操作后再试，"
            "或请用户让那边先结束。不要反复重试。")


def _check_turn(who: str) -> None:
    if ST["active"] and ST["who"] and ST["who"] != who:
        raise Busy(_busy_msg(who))


def before_edit(name: str, title: str = "", who: str = AGENT) -> None:
    """Agent 要改剧本：被收回控制、或别的 Agent 正在编辑时拒绝；否则抢编辑锁、开始或延续这一段工作。"""
    with _L:
        _tick()
        now = time.time()
        _check_turn(who)
        ST["last_try"] = now
        if ST["revoked"]:
            raise Revoked("用户在网页上点了「收回控制」：请停止修改，在对话里告诉用户你停下了，并说明已经改了什么。"
                          "用户之后再让你继续时，再调用即可（约 20 秒后恢复）。")
        D["claims"][name] = (who, now)
        new_round = not ST["active"] or ST["script"] != name
        if new_round:
            if ST["active"] and ST["script"] != name:
                _end("（换到另一个剧本）", auto=True)
            ST.update(active=True, script=name, title=title, since=now, summary="", who=who)
            ST["round"] = {"id": uuid.uuid4().hex[:8], "script": name, "gs": [], "sids": [], "started": now, "ended": None,
                           "acked": pages_open() > 0, "summary": "", "who": who}
        ST["last"] = now
    if new_round:
        _broadcast()


def touch(name: str | None = None, who: str = AGENT) -> None:
    """正在编辑的 Agent 的只读调用也算在工作（保持锁）；别的 Agent 读不影响。"""
    with _L:
        if ST["active"] and ST["who"] == who and (name is None or name == ST["script"]):
            ST["last"] = time.time()
            if name:
                c = D["claims"].get(name)
                if c and c[0] == who:
                    D["claims"][name] = (who, ST["last"])


def after_edit(name: str, g: int | None, sids: list, doing: str) -> None:
    with _L:
        r = ST["round"]
        if r and r["script"] == name and g is not None and g not in r["gs"]:
            r["gs"].append(g)
        if r and r["script"] == name:
            r["sids"] = list(dict.fromkeys(r["sids"] + list(sids)))
            if pages_open():
                pass
            else:
                r["acked"] = False
        ST["focus"] = sids[0] if len(sids) == 1 else None
        ST["doing"] = doing
        ST["last"] = time.time()
    publish("focus", {"script": name, "sids": sids, "doing": doing, "batch": len(sids) > 1})
    _broadcast()


def take_notes(who: str = AGENT) -> list[str]:
    """网页留言只给正在编辑的 Agent。"""
    with _L:
        if not ST["active"] or ST["who"] != who:
            return []
        n = [x["text"] for x in ST["notes"]]
        ST["notes"] = []
        if n:
            publish("notes_read", {"n": len(n)})
        return n


def agent_undo_round(who: str = AGENT) -> dict:
    """Agent 撤回自己最近一轮（正在进行的这一轮，或刚结束的那一轮）提交过的全部修改。"""
    with _L:
        _tick()
        _check_turn(who)
        if ST["revoked"]:
            raise Revoked("用户收回了控制：先不要撤回，在对话里问用户。")
        r = ST["round"]
        if not r or not r["gs"]:
            return {"error": "没有可撤回的一轮"}
        if r.get("who") and r["who"] != who:
            return {"error": f"最近一轮是 {name_of(r['who'])} 改的，不是你；要撤回请用户在网页上点「撤销这一轮」，或用 undo 按步数撤回你自己的修改"}
        name, gs = r["script"], list(r["gs"])
        D["claims"][name] = (who, time.time())
    n, why = D["undo_to"](name, gs, who)
    publish("script", {"script": name, "by": who, "sids": r["sids"]})
    publish("focus", {"script": name, "sids": r["sids"], "doing": f"撤回这一轮的 {n} 步", "batch": True})
    with _L:
        r["gs"] = []
    _broadcast()
    return {"undone": n, "note": why, "script": name}


def end(summary: str, who: str = AGENT) -> dict:
    with _L:
        _tick()
        if ST["active"] and ST["who"] != who:
            return {**public(), "note": f"你现在没有在编辑（{name_of(ST['who'])} 在编辑），不用交还"}
        if not ST["active"]:
            return {**public(), "note": "用户已经收回了控制，不用交还；在对话里说明你改了什么" if ST["revoked"]
                    else "你已经不在编辑中（可能约 20 秒没有操作已自动结束），不用交还"}
        _end(summary or "（Agent 说改完了）")
    _broadcast()
    return public()


def focus_script(name: str, title: str = "") -> None:
    """Agent 打开或新建了剧本：网页跟过去（跟随打开时）。"""
    publish("openscript", {"script": name, "title": title})


CONFIRMED: dict = {}   # 确认类问题（撤回别人的修改、删剧本）的回答：{问题 id: {kind, script, gs, who, answer}}，只能在网页上回答，用一次就删


def take_confirm(qid: str | None, key: dict, who: str) -> str | None:
    """取出网页对这个确认问题的回答（必须是同一个 Agent、同一件事）；没有就返回 None。"""
    with _L:
        c = CONFIRMED.get(str(qid or ""))
        if not c or c.get("who") != who or any(c.get(k) != v for k, v in key.items()):
            return None
        CONFIRMED.pop(str(qid), None)
        return c["answer"]


def ask(text: str, options: list, wait: float, ab: dict | None = None, who: str = AGENT, confirm: dict | None = None) -> dict:
    """问用户。网页没开 → 立刻返回 page_closed；别的 Agent 正在编辑或正在问 → busy；否则显示在网页上，最多等 wait 秒。
    confirm：服务自己发起的确认（只能点选项回答，回答记在 CONFIRMED 里，Agent 不能替用户回答）。"""
    with _L:
        _tick()
        if ST["active"] and ST["who"] != who:
            return {"answered": False, "reason": "busy", "note": _busy_msg(who)}
        if not _SUBS:
            return {"answered": False, "reason": "page_closed"}
        q = ST["question"]
        if q and q.get("answer") is None and q.get("who") != who:
            return {"answered": False, "reason": "busy", "note": f"网页上还有 {name_of(q.get('who'))} 的问题没回答；稍后再问，或在对话里问用户"}
        if not (q and q.get("answer") is None and q["text"] == text and q.get("confirm") == confirm):
            q = {"id": uuid.uuid4().hex[:8], "text": text, "options": [str(o) for o in options][:6],
                 "quick": [] if confirm else ["更近", "更远", "更快", "更慢", "可以了"], "asked": time.time(), "answer": None, "ab": ab,
                 "who": who, "confirm": confirm}
            ST["question"] = q
        if ST["active"]:
            ST["last"] = time.time()
    _broadcast()
    return wait_answer(q["id"], wait, who)


def wait_answer(qid: str | None, wait: float, who: str = AGENT) -> dict:
    deadline = time.time() + max(1.0, min(float(wait or 50), 110.0))
    with _ANSWER:
        while True:
            q = ST["question"]
            if not q or (qid and q["id"] != qid) or q.get("who", who) != who:
                return {"answered": False, "reason": "no_question"}
            if q.get("answer") is not None:
                ans = q["answer"]
                ST["question"] = None
                ST["last"] = time.time()
                publish("agent", public())
                return {"answered": True, "answer": ans, "id": q["id"]}
            if not _SUBS:
                return {"answered": False, "reason": "page_closed"}
            if ST["active"] and ST["who"] == who:   # 等用户回答也算在工作，不会因为 20 秒没调用而结束
                ST["last"] = time.time()
            left = deadline - time.time()
            if left <= 0:
                ST["last"] = time.time()
                return {"answered": False, "reason": "timeout", "id": q["id"], "pages": len(_SUBS), "waited": round(float(wait or 50))}
            _ANSWER.wait(timeout=min(left, 1.0))


# --------------------------------------------------------------------------- #
# 网页这一侧
# --------------------------------------------------------------------------- #
def page_op(op: str, req: dict) -> dict:
    client = str(req.get("client") or "")
    with _L:
        _tick()
        if op == "state":
            return public()
        if op == "page":   # 网页报告它现在打开的剧本（Agent 没指定剧本时默认改这个）
            ST["page_script"] = str(req.get("script") or "") or None
            return {"ok": True}
        if op == "answer":
            q = ST["question"]
            if not q or q["id"] != req.get("id"):
                return {**public(), "error": "这个问题已经不在了"}
            q["answer"] = str(req.get("answer") or "").strip()[:500] or "（空）"
            q["answered_at"] = time.time()
            if q.get("confirm"):
                CONFIRMED[q["id"]] = {**q["confirm"], "who": q.get("who"), "answer": q["answer"]}
                for k in list(CONFIRMED)[:-20]:   # 只留最近的
                    CONFIRMED.pop(k, None)
            _ANSWER.notify_all()
        elif op == "note":
            if not ST["active"]:
                return {**public(), "error": "Agent 不在工作中，请在 AI 应用里告诉它"}
            t = str(req.get("text") or "").strip()[:500]
            if t:
                ST["notes"].append({"text": t, "time": time.time()})
        elif op == "takeback":
            name = ST["script"]
            if ST["active"]:
                ST["revoked"] = True
                ST["revoked_at"] = ST["last_try"] = time.time()
                _end("（你收回了控制）", auto=True)
                if name and client:
                    D["claims"][name] = (client, time.time())
        elif op == "ack":
            r = ST["round"]
            if r and r["id"] == req.get("id"):
                r["acked"] = True
        elif op == "undo_round":
            r = ST["round"]
            if not r or r["id"] != req.get("id"):
                return {**public(), "error": "这一轮已经不在了"}
            if ST["active"]:
                return {**public(), "error": "Agent 还在工作，先收回控制"}
        else:
            return {**public(), "error": f"未知操作 {op}"}
    if op == "undo_round":   # 不拿着 _L 去开剧本（剧本锁 → _L 的顺序，免得互相等）
        n, why = D["undo_to"](r["script"], r["gs"], client)
        with _L:
            r["acked"] = True
            out = {**public(), "undone": n}
        if why:
            out["note"] = why
        publish("script", {"script": r["script"], "by": client, "sids": r["sids"]})
        publish("agent", public())
        return out
    _broadcast()
    return public()
