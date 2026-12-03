#!/usr/bin/env python3
r"""
tests/agent_mcp_test.py — Agent 接口（词表动作、参数层、写作格式层、MCP 服务、网页协调）的自动测试。

在临时文件夹里另起一个 ui_server（端口 8798，剧本和上传都放在 out/_agent_test，结束后删掉），生成几段测试音频，
再像 AI 应用那样启动 wp_mcp.py、逐个调用工具，并模拟一个打开着的网页（推送连接、回答问题、留言、收回控制、撤销这一轮）。
  uv run python tests\agent_mcp_test.py          # 全部通过时最后一行是「全部通过」
不改项目里已有的剧本和上传文件。
"""
from __future__ import annotations

import http.client
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8798
TMP = ROOT / "out" / "_agent_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def make_wav(p: Path, sec: float, seed: int) -> None:
    """耳语样的测试音频：带包络的噪声，两个短句。"""
    sr = 48000
    rnd = random.Random(seed)
    n = int(sr * sec)
    frames = bytearray()
    for i in range(n):
        t = i / sr
        env = max(0.0, math.sin(math.pi * min(1.0, t / (sec * 0.45)))) if t < sec * 0.45 else \
            max(0.0, math.sin(math.pi * min(1.0, (t - sec * 0.55) / (sec * 0.45)))) if t > sec * 0.55 else 0.0
        frames += struct.pack("<h", int(env * 6000 * (rnd.random() * 2 - 1)))
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(frames))


def page(op: str, **kw) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/agent", data=json.dumps({"op": op, "client": "test-page", **kw}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(OPENER.open(req, timeout=30).read())


class MCP:
    def __init__(self):
        env = {**os.environ, "WP_PORT": str(PORT)}
        self.p = subprocess.Popen([sys.executable, str(ROOT / "wp_mcp.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.resp: dict = {}
        self.n = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            m = json.loads(line)
            self.resp[m.get("id")] = m

    def rpc(self, method: str, params: dict | None = None, timeout: float = 200) -> dict:
        self.n += 1
        i = self.n
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}, ensure_ascii=False) + "\n").encode())
        self.p.stdin.flush()
        t0 = time.time()
        while i not in self.resp and time.time() - t0 < timeout:
            time.sleep(0.05)
        return self.resp.get(i) or {}

    def tool(self, name: str, **a) -> tuple[str, bool]:
        r = self.rpc("tools/call", {"name": name, "arguments": a}).get("result") or {}
        return (r.get("content") or [{}])[0].get("text", ""), bool(r.get("isError"))

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    (TMP / "audio").mkdir(parents=True)
    for i, sec in enumerate((3.0, 3.5, 2.5, 3.2), 1):
        make_wav(TMP / "audio" / f"T{i}_a.wav", sec, i)
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "uploads"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    events: list = []
    try:
        for _ in range(60):
            try:
                page("state")
                break
            except Exception:
                time.sleep(0.5)
        m = MCP()
        print("MCP 握手与工具清单")
        r = m.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}})
        check(r.get("result", {}).get("protocolVersion") == "2025-06-18", "initialize 回应协议版本")
        tools = [t["name"] for t in m.rpc("tools/list")["result"]["tools"]]
        check({"status", "read_script", "set_motion", "set_params", "write_motion", "ask_user", "offer_ab", "done"} <= set(tools), f"{len(tools)} 个工具")

        print("没有网页时")
        t, e = m.tool("status")
        check(not e and "网页：没开" in t, "status：网页没开")
        check("不一致" not in t, "status：工具和 MCP 服务的版本号一致")
        t, e = m.tool("new_script", title="_agent_test")
        check(not e and "已新建" in t, "new_script")
        t, e = m.tool("add_audio", files=[str(TMP / "audio" / f"T{i}_a.wav") for i in (1, 2, 3)])
        check(not e and "新建 3 句" in t, "add_audio（3 个文件 → 新建 3 句）")
        t, e = m.tool("ask_user", question="网页关着时")
        check("网页没开着" in t, "ask_user：网页没开时立刻返回")

        print("词表层")
        t, e = m.tool("set_motion", sentences="all", where="右耳边", action="轻轻晃", preview=True)
        check(not e and "预览" in t and t.count("轻轻晃") == 3, "preview 不写入、列出 3 句")
        t, e = m.tool("set_motion", sentences=["s1"], where="right-ear", preview=True)
        check(not e and "右 · 平视 · 贴耳" in t and "90° / 0° / 0.25 m" in t, "right-ear = 右耳边（预览附编译后的数字）")
        t, e = m.tool("set_motion", sentences=["s1"], where="左", dist="近", action="越过头顶", speed="慢")
        check(not e and "越过头顶" in t, "越过头顶")
        t, e = m.tool("set_motion", sentences=["s2", "s3"], where="右", action="走到", to={"where": "身后", "dist": "一臂"}, speed="快")
        check(not e and "2 句" in t, "两句一次写入（一步）")
        t, e = m.tool("set_motion", sentences=["s1", "s2"], where="右边边")
        check(e and "是不是「右」" in t, "错词：整次不写入并提示")
        t, e = m.tool("set_motion", sentences=["s9"], where="右")
        check(e and "没有这些句子" in t, "不存在的句子")
        t, e = m.tool("set_motion", sentences=["s1"], action="绕圈", speed="快")
        check(not e and "左 · 平视 · 近，绕圈（快，3 圈）" in t, "只改动作：位置沿用")
        m.tool("undo")
        t, e = m.tool("set_motion", sentences=["s1"], action="耳间来回", via="后方", times=2)
        check(not e and "耳间来回（正常，2 次，经后方）" in t, "Studio 的动作（耳间来回）：次数 2 = 正常")
        m.tool("undo")
        t, e = m.tool("set_motion", sentences=["s1"], action="绕圈", dir="逆时针", times=8)
        rs = m.tool("read_script")[0]
        check(not e and "8 圈" in t and "自定义" in rs, "次数超过 3：按次数生成，存成自定义路径")
        m.tool("undo")
        t, e = m.tool("set_motion", sentences=["s1"], preset="没有这个预设")
        check(e and "没有叫「没有这个预设」的预设" in t, "我的预设：名字不对时报错、不写入")
        t, _ = m.tool("read_script")
        check("越过头顶" in t and "检查：" in t, "undo 撤回一步；read_script 有描述和检查")
        check("第 1 句（s1" in t and "第 3 句（s3" in t, "read_script：每句写网页上的序号和内部编号「第 1 句（s1）」")
        t, e = m.tool("set_motion", sentences=["第 2 句"], where="右", preview=True)
        check(not e and "第 2 句（s2）" in t, "参数写「第 2 句」= 网页上的第 2 句；输出带序号")
        t, e = m.tool("set_motion", sentences=["第 9 句"], where="右", preview=True)
        check(e and "没有第 9 句" in t, "序号超出：报错")

        print("参数层与写作格式层")
        t, e = m.tool("set_params", sentences=["s3"], values={"gain_db": "大一点", "room": 0.3})
        check(not e and "+4 dB" in t, "set_params")
        t, e = m.tool("set_params", sentences="all", values={"start": 3})
        check(e and "一次只能改一句" in t, "start 只能一句")
        t, e = m.tool("set_params", timing=[], preview=True)   # 批量调停顿：只列出现在的停顿
        check(not e and "预览" in t and "前面停顿" in t, "set_params timing：preview 列出每句前的停顿")
        t, e = m.tool("set_params", timing=[{"sentence": "s2", "gap": 1.5}, {"sentence": "s3", "gap": 0.8}])
        check(not e and "已写入：句间停顿：改 2 处" in t and "*" in t, f"set_params timing：一次改两处（{t.splitlines()[0] if t else e}）")
        t, e = m.tool("set_params", timing=[{"sentence": "s2", "gap": 1}], values={"gain_db": 0})
        check(e and "单独调用" in t, "timing 和 values 混在一起：报错")
        t, e = m.tool("set_params", script_settings={"df_eq": 2})
        check(e and "0…1" in t, "范围检查")
        t, e = m.tool("write_motion", items=[{"sentence": "s2", "keys": [{"at": "start", "where": "left"}, {"at": "onset:2", "where": "right", "via": "overhead"}]}])
        check(not e and "s2" in t, "write_motion（短句锚点 + 越过头顶）")
        check("数字：" in t and "← onset:2" in t and "(^)" in t, "write_motion 回传数字和逐帧表（标出起始默认）")
        t, e = m.tool("read_script", sentence="s2")
        check(not e and "数字：" in t and " s  方位 " in t, "read_script sentence：逐帧数字")
        t, e = m.tool("write_motion", items=[{"sentence": "s2", "keys": [{"at": "start", "where": "lft"}]}])
        check(e and "left" in t, "write_motion 拼错：给出建议")

        print("先放台本（没有音频）")
        t, e = m.tool("add_lines", lines=[{"text": "ここは図書館です", "match": "P001"}, "静かにしてね"])
        check(not e and "2 句空位" in t, "add_lines")
        t, e = m.tool("set_motion", sentences=["s4"], where="左", action="走到", to={"where": "右"})
        check(not e and "还没有音频" in t, "空位先设动作")
        doc = {"format": "whisper-pipeline/motion", "version": 2, "clips": [
            {"match": "Q1", "text": "一", "keys": [{"at": "start", "where": "left"}, {"at": "end", "where": "right"}]},
            {"match": "Q2", "text": "二", "keys": [{"at": "start", "where": "behind"}]}]}
        t, e = m.tool("import_writing", doc=doc, audio="none")
        check(not e and "新建 2 句" in t and "还没有音频" in t, "import_writing audio=none：台本 + 走位")
        t, e = m.tool("import_writing", doc={"clips": [{"match": "Q3", "keys": [{"at": "start", "where": "lft"}]}]}, audio="none")
        check(e and "left" in t, "import_writing 有错：整份不导入")
        t, e = m.tool("set_audio", sentence="s4", file=str(TMP / "audio" / "T4_a.wav"))
        check(not e and "已放进" in t and "（s4）" in t, "set_audio 填入空位")
        t, e = m.tool("remove_lines", sentences=["s4"], preview=True)
        check(not e and "预览" in t and "s4" in t, "remove_lines 预览：列出会删的句子，不删")
        t, e = m.tool("remove_lines", sentences=["s4"])
        t2, _ = m.tool("read_script")
        check(not e and "已删掉 1 句" in t and "（s4" in t and "（s4" not in t2, "remove_lines：删掉一句，输出带删之前的序号")
        t, e = m.tool("undo")
        t2, _ = m.tool("read_script")
        check(not e and "（s4" in t2, "undo：删掉的句子回来")
        t, e = m.tool("remove_lines", sentences=["s99"])
        check(e and "没有这些句子" in t, "remove_lines：没有的句子报错，一句也不删")
        t, _ = m.tool("read_script")
        check("T4_a.wav" in t and "走到 右" in t and "空位" in t, "空位放进音频后按词表生成路径")

        print("有网页时：推送、跟随、问用户、A/B、留言、收回控制、撤销这一轮")

        def sse():
            c = http.client.HTTPConnection("127.0.0.1", PORT)
            c.request("GET", "/api/events")
            kind = None
            for raw in c.getresponse():
                ln = raw.decode().strip()
                if ln.startswith("event:"):
                    kind = ln[6:].strip()
                elif ln.startswith("data:"):
                    events.append((kind, json.loads(ln[5:])))
        threading.Thread(target=sse, daemon=True).start()
        time.sleep(0.6)
        check(page("state")["pages"] == 1, "网页连上推送")
        m.tool("set_motion", sentences=["s1"], where="左耳边", action="不动")
        time.sleep(0.3)
        check(any(k == "focus" and d.get("sids") == ["s1"] for k, d in events), "推送：focus 到 s1")
        check(page("note", text="第 3 句别动").get("notes") == 1, "网页留言")
        t, _ = m.tool("set_motion", sentences=["s2"], where="右", action="不动")
        check("第 3 句别动" in t, "留言附在下一次返回里")

        def answer(ans: str, delay: float = 1.0):
            time.sleep(delay)
            for _ in range(100):
                q = page("state")["question"]
                if q:
                    page("answer", id=q["id"], answer=ans)
                    return
                time.sleep(0.2)
        threading.Thread(target=answer, args=("更近",)).start()
        t, _ = m.tool("ask_user", question="距离合适吗？", options=["合适", "更近"], wait=20)
        check("用户回答：更近" in t, "ask_user：网页上回答")
        threading.Thread(target=answer, args=("B",)).start()
        t, e = m.tool("offer_ab", sentence="s2", a={"where": "右", "dist": "贴耳"}, b={"where": "右前", "dist": "很近"}, question="哪个更好？", wait=60)
        check(not e and "用户选了 B" in t, "offer_ab：生成两个版本，按选中的写入")
        t, e = m.tool("export", whole=True)
        check(not e and "已导出" in t, "export")
        t, e = m.tool("history", sentence="s2")
        check(not e and "导出过的文件" in t and "v1" in t, "history：修改、导出、版本")
        threading.Thread(target=answer, args=("差不多",)).start()
        t, e = m.tool("compare", a={"export": "latest"}, b={"sentence": "s2", "version": 1}, question="整段和第 2 句的 v1？", wait=30)
        check(not e and "用户回答：差不多" in t and "导出" in t, "compare：导出 vs 版本，放进 A/B 并在网页上问")
        t, e = m.tool("compare", a={"sentence": "s2", "version": 99}, b={"export": "latest"})
        check(e and "没有 v99" in t, "compare：不存在的版本")
        st = page("state")
        check(st["active"] and st["round"]["n"] >= 3, "这一轮记下了 Agent 的修改")
        t, e = m.tool("undo", steps=2)
        check(not e and "已撤销 2 步" in t, "undo steps=2")
        page("takeback")
        t, e = m.tool("set_motion", sentences=["s1"], where="右")
        check(e and "收回控制" in t, "收回控制后 Agent 的修改被拒")
        r = page("undo_round", id=st["round"]["id"])
        check(r.get("undone", 0) >= 3, f"撤销这一轮（{r.get('undone')} 步）")
        t, _ = m.tool("done", summary="测试结束")
        check("收回了控制，不用交还" in t, "收回控制后 done：提示不用交还")
        time.sleep(21)   # 收回控制的标记在 Agent 停止尝试约 20 秒后清掉
        m.tool("add_audio", files=[str(TMP / "audio" / "T1_a.wav")])   # 上面「撤销这一轮」把加入的句子也撤了
        t, e = m.tool("set_motion", sentences="all", where="右", action="轻轻晃")
        check(not e, "约 20 秒后 Agent 又能修改（新的一轮）" + ("" if not e else "：" + t[:200]))
        t, e = m.tool("undo", round=True)
        check(not e and "已撤回这一轮的 2 步" in t, "undo round：撤回自己这一轮" + ("" if not e else "：" + t[:200]))

        print("撤回自己更早的某一步（反向再提交）、删除自己新建的剧本")

        def sc(action: str, **kw) -> dict:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script", data=json.dumps(
                {"action": action, "name": "_agent_test", "client": "test-page", **kw}, ensure_ascii=False).encode(),
                headers={"Content-Type": "application/json"})
            try:
                return json.loads(OPENER.open(req, timeout=30).read())
            except urllib.error.HTTPError as err:
                return {"error": err.read().decode("utf-8", "replace")}

        def log() -> list:
            return sc("log", n=50)["log"]

        def sent(sid: str) -> dict:
            return next(x for x in sc("view")["sentences"] if x["id"] == sid)

        def pick(i: int, delay: float = 0.8):
            time.sleep(delay)
            for _ in range(100):
                q = page("state")["question"]
                if q:
                    page("answer", id=q["id"], answer=q["options"][i])
                    return q
                time.sleep(0.2)

        m.tool("add_lines", lines=["一", "二", "三"])
        ids = [x["id"] for x in sc("view")["sentences"]]
        check(len(ids) >= 3, f"有 3 句可以改（{ids}）")
        S1, S2, S3 = ids[-3:]
        m.tool("set_params", sentences=[S3], values={"gain_db": 2})
        gA = log()[0]["g"]
        m.tool("set_params", sentences=[S1], values={"gain_db": -3})
        gB = log()[0]["g"]
        check(log()[0].get("by", "").startswith("agent:test:"), "历史里记下是哪个 Agent 改的")
        m.tool("done", summary="改了两句音量")
        sc("claim", take=True)
        r = sc("commit", label="网页：改第 2 句音量", changes=[{"p": ["sentences", S2, "gain_db"], "v": 5}])
        gW = r.get("g")
        if not gW:
            print("    ", r)
        check(bool(gW) and log()[0].get("by") == "test-page", "网页的修改记成网页")
        t, e = m.tool("undo")
        check(e and "revert" in t, "最近一步是网页改的：undo 拒绝并提示 revert")
        t, e = m.tool("undo", revert=[gW])
        check(e and "不是你改的" in t, "revert 别人的步骤：拒绝")
        t, e = m.tool("history")
        check(f"#{gA}" in t and "（你）" in t and "用户在网页上" in t, "history：步骤号和是谁改的")
        t, e = m.tool("undo", revert=[gA])
        check(not e and f"已撤回 #{gA}" in t, "revert 自己更早的一步（没冲突，不用问）" + ("" if not e else "：" + t[:200]))
        check(sent(S2).get("gain_db") == 5 and sent(S1).get("gain_db") == -3 and not sent(S3).get("gain_db"),
              "只撤回那一步：中间网页的修改、之后自己的修改都还在")
        m.tool("done", summary="撤回")
        sc("claim", take=True)
        sc("commit", label="网页：又改第 1 句音量", changes=[{"p": ["sentences", S1, "gain_db"], "v": 1}])
        th = threading.Thread(target=pick, args=(2,))
        th.start()
        t, e = m.tool("undo", revert=[gB], wait=20)
        th.join()
        check(not e and "没有同意" in t and sent(S1).get("gain_db") == 1, "之后网页改过同一项：在网页上问，选「不撤回」就不动")
        qs = []
        th = threading.Thread(target=lambda: qs.append(pick(0)))
        th.start()
        t, e = m.tool("undo", revert=[gB], wait=20)
        th.join()
        check(not e and "覆盖" in t and not sent(S1).get("gain_db"), "选「撤回，覆盖后来的修改」：改回去")
        check(bool(qs and qs[0]) and qs[0].get("confirm") and "网页：又改第 1 句音量" in qs[0]["text"], "确认问题写明是谁后来改了什么")
        m.tool("done", summary="撤回")

        t, e = m.tool("new_script", title="_agent_test_del")
        check(not e, "新建一个要删的剧本")
        t, e = m.tool("delete_script", script="_agent_test_del", wait=2)
        check(not e and "confirm=" in t, "delete_script：一律先问；没等到回答时返回 confirm id")
        cid = t.split('confirm="')[1].split('"')[0]
        q = page("state")["question"]
        check(bool(q) and q.get("confirm") and "删除" in q["options"][0], "网页上显示确认问题（只能点选项）")
        page("answer", id=q["id"], answer=q["options"][0])
        t, e = m.tool("delete_script", script="_agent_test_del", confirm="不对的id", wait=2)
        check(not e and "confirm=" in t, "confirm id 对不上：不会删，重新问")
        q2 = page("state")["question"]
        if q2:
            page("answer", id=q2["id"], answer=q2["options"][1])
            m.tool("wait_answer", wait=2)
        t, e = m.tool("delete_script", script="_agent_test_del", confirm=cid)
        lst = json.loads(OPENER.open(f"http://127.0.0.1:{PORT}/api/scripts", timeout=10).read())["scripts"]
        check(not e and "已删除" in t and not any(x["name"] == "_agent_test_del" for x in lst), "带上已回答的 confirm：删掉")
        check(any(k == "scriptdeleted" for k, d in events), "推送：网页收到剧本已删除")
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script", data=json.dumps(
            {"action": "create", "title": "_agent_test_web", "client": "test-page"}).encode(), headers={"Content-Type": "application/json"})
        OPENER.open(req, timeout=30).read()
        t, e = m.tool("delete_script", script="_agent_test_web")
        check(e and "不是你新建的" in t, "网页新建的剧本：Agent 不能删")
        m.close()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        shutil.rmtree(TMP, ignore_errors=True)
        for d in (ROOT / "out" / "scripts").glob("*agent_test*"):
            shutil.rmtree(d, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
