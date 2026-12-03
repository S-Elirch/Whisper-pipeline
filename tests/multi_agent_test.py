#!/usr/bin/env python3
r"""
tests/multi_agent_test.py — 多个 Agent（多个 MCP 连接）同时连着同一个工具时的健壮性测试。

另起一个 ui_server（端口 8797，剧本和上传放在 out/_multi_agent_test，结束后删掉），启动三个 wp_mcp.py：
Claude、Codex，和第二个 Claude 连接（同一个应用开了两个对话）。检查：
  - 同时连着、同时读都可以；修改轮流来：一个在编辑时，别的被拒绝并说明是谁在改（不写入、不抢锁、不拉走网页）
  - 同时抢编辑：只有一个拿到；并发修改不会交错写进剧本
  - 网页留言、问用户、撤回只归正在编辑的那个；undo 不会撤掉别人的修改
  - done 或约 20 秒没操作后，另一个可以接手；「收回控制」对所有 Agent 生效；MCP 进程中途退出不卡死
  uv run python tests\multi_agent_test.py        # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_mcp_test as T   # noqa: E402  复用：make_wav、page、MCP、check

ROOT = T.ROOT
T.PORT = 8797
T.TMP = TMP = ROOT / "out" / "_multi_agent_test"
check, page = T.check, T.page


def agent(app: str) -> T.MCP:
    m = T.MCP()
    m.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": app, "version": "1"}})
    return m


def wait_idle(sec: float = 21.5) -> None:
    print(f"  （等 {sec:.0f} 秒，让编辑锁过期）")
    time.sleep(sec)


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    (TMP / "audio").mkdir(parents=True)
    for i, sec in enumerate((3.0, 3.5, 2.5, 3.2), 1):
        T.make_wav(TMP / "audio" / f"M{i}.wav", sec, i)
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(T.PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "uploads"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    events: list = []
    ms: list[T.MCP] = []
    try:
        for _ in range(60):
            try:
                page("state")
                break
            except Exception:
                time.sleep(0.5)

        def sse():
            c = http.client.HTTPConnection("127.0.0.1", T.PORT)
            c.request("GET", "/api/events")
            kind = None
            for raw in c.getresponse():
                ln = raw.decode().strip()
                if ln.startswith("event:"):
                    kind = ln[6:].strip()
                elif ln.startswith("data:"):
                    events.append((kind, json.loads(ln[5:])))
        threading.Thread(target=sse, daemon=True).start()
        time.sleep(0.5)

        A, B, A2 = agent("claude-ai"), agent("codex-mcp-client"), agent("claude-ai")
        ms += [A, B, A2]
        print("三个连接同时连着")
        sts = [m.tool("status")[0] for m in ms]
        check(all("没有 Agent 在编辑" in t for t in sts), "三个都能 status")
        check("叫 Claude" in sts[0] and "叫 Codex" in sts[1], "按应用报的名字称呼（Claude / Codex）")

        print("Claude 开始编辑")
        t, e = A.tool("new_script", title="多 Agent 测试")
        check(not e and "已新建" in t, "Claude 新建剧本")
        t, e = A.tool("add_audio", files=[str(TMP / "audio" / f"M{i}.wav") for i in (1, 2, 3)])
        check(not e and "新建 3 句" in t, "Claude 加音频")
        st = page("state")
        check(st["active"] and st["agent"] == "Claude", "网页看到「Claude 正在编辑」")
        name = st["script"]

        print("Codex 在 Claude 编辑时")
        t, e = B.tool("status")
        check("另一个 Agent（Claude）正在编辑" in t, "status 说明谁在编辑")
        t, e = B.tool("read_script", script=name)
        check(not e and "3 句" in t, "可以读")
        n_hist = A.tool("history")[0].count("\n- ")
        t, e = B.tool("set_motion", script=name, sentences=["s1"], where="左")
        check(e and "另一个 Agent（Claude）正在编辑" in t and "不要反复重试" in t, "修改被拒，说明是谁、别重试")
        check(A.tool("history")[0].count("\n- ") == n_hist, "被拒的修改没有写入")
        check(page("state")["agent"] == "Claude", "被拒不抢锁")
        t, e = B.tool("new_script", title="Codex 的剧本")
        check(e and "正在编辑" in t, "新建也要等")
        t, e = B.tool("ask_user", question="我能改吗？")
        check("正在编辑" in t and page("state")["question"] is None, "不能在网页上提问")
        before = sum(1 for k, _ in events if k == "openscript")
        t, e = B.tool("open_script", script=name)
        check("网页没有跟过来" in t and sum(1 for k, _ in events if k == "openscript") == before, "open_script 不把网页拉走")
        t, e = B.tool("undo", script=name)
        check(e and "正在编辑" in t, "undo 被拒")
        t, e = B.tool("undo", round=True)
        check("正在编辑" in t, "撤回一轮被拒")
        t, e = B.tool("done", summary="我什么都没做")
        check("不用交还" in t and page("state")["active"] and page("state")["agent"] == "Claude", "done 不会结束 Claude 的编辑")

        print("同一应用的第二个连接")
        t, e = A2.tool("set_motion", script=name, sentences=["s1"], where="右")
        check(e and "Claude（另一个连接）" in t, "同名应用的另一个对话也被拒，并标明「另一个连接」")

        print("留言只给正在编辑的")
        page("note", text="第 2 句别动")
        t, _ = B.tool("read_script", script=name)
        check("第 2 句别动" not in t, "Codex 拿不到留言")
        t, _ = A.tool("set_motion", sentences=["s1"], where="左耳边", action="不动")
        check("第 2 句别动" in t, "Claude 拿到留言")

        print("并发：Claude 和 Codex 同时连发 8 次修改")
        res: dict = {"A": [], "B": []}

        def burst(key, m, where):
            for i in range(8):
                res[key].append(m.tool("set_params", script=name, sentences=["s3"], values={"gain_db": where[i % 2]}))
        th = [threading.Thread(target=burst, args=("A", A, (1, 2))), threading.Thread(target=burst, args=("B", B, (-5, -6)))]
        [x.start() for x in th]
        [x.join() for x in th]
        check(all(not e for _, e in res["A"]), "Claude 8 次都成功")
        bad = [t[:120] for t, e in res["B"] if not (e and "正在编辑" in t)]
        check(not bad, "Codex 8 次都被拒" + (f"：{bad}" if bad else ""))
        g = json.loads(T.OPENER.open(_req("/api/script", {"action": "view", "client": "test-page", "name": name}), timeout=30).read())
        s3 = next(x for x in g["sentences"] if x["id"] == "s3")
        check(s3.get("gain_db") in (1, 2, 1.0, 2.0), f"剧本里只有 Claude 的值（s3 音量 {s3.get('gain_db')}）")

        print("Claude 交还后 Codex 接手")
        t, e = A.tool("done", summary="Claude 改了第 1、3 句")
        check(not e and "已交还" in t, "Claude done")
        t, e = B.tool("set_motion", script=name, sentences=["s2"], where="右", action="绕圈")
        check(not e and "绕圈" in t, "Codex 现在可以改")
        st = page("state")
        check(st["agent"] == "Codex", "网页显示 Codex 正在编辑")
        t, e = A.tool("set_motion", script=name, sentences=["s1"], where="右")
        check(e and "另一个 Agent（Codex）" in t, "轮到 Claude 被拒")
        B.tool("set_motion", script=name, sentences=["s2"], speed="快")
        t, e = B.tool("undo", steps=5)
        check("已撤销 2 步" in t and "不是你改的" in t, "Codex undo 5 步：只撤了自己的 2 步，停在 Claude 的修改前")
        B.tool("set_motion", script=name, sentences=["s2"], where="身后")
        t, e = B.tool("done", summary="Codex 改了第 2 句")
        t, e = A.tool("undo", round=True)
        check("Codex 改的" in t, "Claude 不能撤回 Codex 的一轮")
        t, e = B.tool("undo", round=True)
        check(not e and "已撤回这一轮" in t, "Codex 撤回自己的一轮")
        B.tool("done", summary="撤回了")

        print("撤回更早的某一步：只能撤自己的；同一应用的另一个连接要在网页上确认")
        lg = json.loads(T.OPENER.open(_req("/api/script", {"action": "log", "client": "test-page", "name": name, "n": 80}), timeout=30).read())["log"]
        ga = next((x["g"] for x in lg if str(x.get("by") or "").startswith("agent:claude-ai:") and x["active"] and x["kind"] == "edit"
                   and "新建" not in x["label"]), None)
        check(ga is not None, f"历史里有 Claude 的步骤（#{ga}）")
        t, e = B.tool("undo", script=name, revert=[ga])
        check(e and "不是你改的" in t, "Codex 不能撤回 Claude 的步骤")

        def answer_last():
            for _ in range(100):
                q = page("state")["question"]
                if q:
                    page("answer", id=q["id"], answer=q["options"][-1])
                    return
                time.sleep(0.2)
        th = threading.Thread(target=answer_last)
        th.start()
        t, e = A2.tool("undo", script=name, revert=[ga], wait=20)
        th.join()
        check(not e and "没有同意" in t, "Claude 的另一个连接撤回 Claude 的步骤：先在网页上问（选了不撤回）" + ("" if not e else "：" + t[:160]))
        t, e = B.tool("delete_script", script=name)
        check(e and "不是你新建的" in t, "Codex 不能删 Claude 新建的剧本")
        A2.tool("done", summary="没撤回")

        print("空闲时同时抢编辑")
        out: dict = {}

        def grab(key, m, w):
            out[key] = m.tool("set_motion", script=name, sentences=["s1"], where=w)
        th = [threading.Thread(target=grab, args=(k, m, w)) for k, m, w in (("A", A, "左"), ("B", B, "右"), ("A2", A2, "身后"))]
        [x.start() for x in th]
        [x.join() for x in th]
        wins = [k for k, (t, e) in out.items() if not e]
        check(len(wins) == 1, f"只有一个拿到编辑（{wins}）")
        winner = {"A": A, "B": B, "A2": A2}[wins[0]] if wins else A
        winner.tool("done", summary="抢到了")

        print("收回控制对所有 Agent 生效")
        A.tool("set_motion", script=name, sentences=["s1"], where="左")
        page("takeback")
        t1, e1 = A.tool("set_motion", script=name, sentences=["s1"], where="右")
        t2, e2 = B.tool("set_motion", script=name, sentences=["s1"], where="右")
        check(e1 and "收回控制" in t1 and e2 and "收回控制" in t2, "Claude、Codex 都收到「收回控制」")
        wait_idle()
        t, e = B.tool("set_motion", script=name, sentences=["s1"], where="右")
        check(not e, "约 20 秒后恢复")

        print("正在编辑的 Agent 进程中途退出")
        B.p.kill()
        ms.remove(B)
        t, e = A.tool("set_motion", script=name, sentences=["s1"], where="左")
        check(e and "Codex" in t, "退出后锁还在，直到超时")
        wait_idle()
        t, e = A.tool("set_motion", script=name, sentences=["s1"], where="左")
        check(not e, "约 20 秒后 Claude 能接手")
        st = page("state")
        check(st["agent"] == "Claude" and st["active"], "网页显示 Claude")
        A.tool("done", summary="结束")

        print("旧版客户端名（只叫 agent）")
        j = json.loads(T.OPENER.open(_req("/api/agent", {"op": "status", "client": "agent"}), timeout=10).read())
        check(j.get("api") == 29 and "you" in j, "旧名字也被当作 Agent")
    finally:
        for m in ms:
            try:
                m.close()
            except Exception:
                m.p.kill()
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        shutil.rmtree(TMP, ignore_errors=True)
    print("全部通过" if not T.FAIL else f"有 {len(T.FAIL)} 项没通过：" + "；".join(T.FAIL))
    return 0 if not T.FAIL else 1


def _req(path: str, body: dict):
    import urllib.request
    return urllib.request.Request(f"http://127.0.0.1:{T.PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})


if __name__ == "__main__":
    raise SystemExit(main())
