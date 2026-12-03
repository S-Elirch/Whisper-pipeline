#!/usr/bin/env python3
r"""
tests/import_test.py — 批量加入音频（第 123–125 行）的验收测试。

另起一个临时 ui_server（端口 8797，剧本和上传放在 out/_import_test，结束后删掉），合成一批测试音频：
  117 句 × 3 条（P001_n1 … P117_n3，旁边带同名 .txt / .json）+ 杂项（无关 TXT / JSON、对不上的 WAV、子文件夹里的 WAV），
  项目外的一个文件夹（K1 / K2 / K10），以及名字对不上的 output_001…。
  uv run python tests\import_test.py          # 全部通过时最后一行是「全部通过」
不改项目里已有的剧本和上传文件；音频都是合成的噪声。
"""
from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import agent_mcp_test as AT  # noqa: E402

PORT = 8797
AT.PORT = PORT   # MCP 连到这个临时工具（不是 agent_mcp_test 的端口）
TMP = ROOT / "out" / "_import_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []
PAGE = "test-page"


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def wav(p: Path, seed: int, sec: float = 0.4) -> None:
    sr = 16000
    rnd = random.Random(seed)
    n = int(sr * sec)
    frames = b"".join(struct.pack("<h", int(3000 * (rnd.random() * 2 - 1)) if n * 0.1 < i < n * 0.9 else 0) for i in range(n))
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)


def api(action: str, client: str = PAGE, **kw) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script", data=json.dumps({"action": action, "client": client, **kw}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(OPENER.open(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}") or {"error": str(e)}


def sents(v: dict) -> list:
    return v.get("sentences") or (v.get("view") or {}).get("sentences") or []


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    ext = Path(tempfile.mkdtemp(prefix="wp_import_ext_"))
    lib = TMP / "kankan"
    print("合成测试音频（351 + 杂项）")
    for i in range(1, 118):
        for v in (1, 2, 3):
            f = lib / f"P{i:03d}_n{v}.wav"
            wav(f, i * 10 + v)
            f.with_suffix(".txt").write_text(f"👂……台词 {i}", encoding="utf-8")
            f.with_suffix(".json").write_text("{}", encoding="utf-8")
    (lib / "notes.txt").write_text("和音频无关", encoding="utf-8")
    (lib / "config.json").write_text("{}", encoding="utf-8")
    wav(lib / "X999_n1.wav", 99999)
    wav(lib / "sub" / "P001_n9.wav", 77777)
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "uploads"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                api("list")
                break
            except Exception:
                time.sleep(0.5)

        print("A 按台本建的 117 个空位 + 整个文件夹")
        v = api("create", title="_import_a")
        name = v["name"]
        api("claim", name=name, take=True)
        r = api("add_slots", name=name, lines=[{"text": "", "match": f"P{i:03d}"} for i in range(1, 118)])
        check(len(r.get("made") or []) == 117, "117 个空位")
        t0 = time.time()
        pl = api("import_plan", name=name, dir=rel(lib))
        c = pl["plan"]["counts"]
        check(c.get("main") == 117 and c.get("alt") == 234, f"计划：117 主 + 234 备（{c}，{time.time() - t0:.1f} s）")
        check(c.get("skip") == 1 and any(r["orig"] == "X999_n1.wav" and r["role"] == "skip" for r in pl["plan"]["rows"]),
              "对不上的 X999 跳过（有空位时不新建）")
        check(not any("sub" in r["file"] for r in pl["plan"]["rows"]), "不含子文件夹（没勾 recursive）")
        check(pl["plan"]["other"] == {".txt": 1, ".json": 1}, f"杂项只算无关的那两个（{pl['plan']['other']}）")
        check(pl["plan"]["review"], "需要判断 → 要弹预览")
        t0 = time.time()
        r = api("import", name=name, dir=rel(lib))
        if r.get("error"):
            print("    错误：", r["error"])
        ss = sents(r)
        check(len(ss) == 117 and sum(1 for s in ss if s.get("file")) == 117, f"117 句都有主音频（{time.time() - t0:.1f} s）")
        check(sum(len(s.get("alts") or []) for s in ss) == 234, "234 个备选")
        s1 = next(s for s in ss if s.get("match") == "P001")
        check(s1["file"].endswith("P001_n1.wav") and [Path(a).name for a in s1["alts"]] == ["P001_n2.wav", "P001_n3.wav"],
              "P001：n1 主音频，n2 / n3 备选（项目内直接引用）")
        check(s1.get("text") == "……台词 1", f"同名 .txt 当台词、去掉开头表情（{s1.get('text')!r}）")
        check(r.get("copied") == 0, "项目内的文件不拷贝")
        check(not (TMP / "uploads").exists() or not any((TMP / "uploads").rglob("*.wav")), "上传文件夹里没有新文件")
        h = api("history", name=name)
        n_groups = len([g for g in (h.get("groups") or h.get("log") or []) if g.get("kind", "edit") == "edit"])

        print("B 重新导入同一个文件夹")
        r = api("import", name=name, dir=rel(lib))
        c = r["plan"]["counts"]
        check(c.get("dup") == 351 and not r.get("g"), f"351 个都已在剧本里，不生成新的一步（{c}）")
        check(len(sents(r)) == 117, "仍是 117 句")

        print("C 再扫一次（rescan）：多了一个新文件")
        wav(lib / "P006_n4.wav", 606)
        pl = api("import_plan", name=name, rescan=True)
        check(pl["plan"]["counts"].get("alt") == 1 and pl["plan"]["counts"].get("dup") == 351, f"计划：1 个新备选，351 个没变（{pl['plan']['counts']}）")
        r = api("import", name=name, rescan=True)
        s6 = next(s for s in sents(r) if s.get("match") == "P006")
        check(any(a.endswith("P006_n4.wav") for a in s6["alts"]), "P006_n4 加为 P006 的备选")

        print("D 撤销一次撤掉整批")
        api("undo", name=name)
        v = api("undo", name=name)
        ss = sents(v)
        check(len(ss) == 117 and not any(s.get("file") for s in ss), "两次撤销后回到 117 个空位")

        print("D2 整个剧本回到某一步（网页）")
        r = api("import", name=name, dir=rel(lib))
        log = api("log", name=name, n=50)["log"]
        g_slots = next(x["g"] for x in log if x["label"].startswith("放入台本"))
        pl = api("goto_plan", name=name, g=g_slots)
        check(len(pl["touched"]) == 117 and not pl["removed"] and pl["steps_after"] >= 1, f"预览：117 句会变（{len(pl['touched'])}，之后 {pl['steps_after']} 步）")
        r = api("goto", name=name, g=g_slots)
        ss = sents(r)
        check(len(ss) == 117 and not any(s.get("file") for s in ss), "回到放入台本那一步：117 个空位")
        v = api("undo", name=name)
        check(sum(1 for s in sents(v) if s.get("file")) == 117, "撤销回退：117 句又有音频")
        g_first = min(x["g"] for x in api("log", name=name, n=300)["log"])
        r = api("goto", name=name, g=g_first)
        check(not r.get("error") and len(sents(r)) == 0 and r["view"]["defaults"].get("bank") is not None,
              f"回到最早的一步（#{g_first} 新建剧本）：没有句子，剧本设置还在")
        v = api("undo", name=name)
        check(sum(1 for s in sents(v) if s.get("file")) == 117, "再撤销：回到 117 句")
        mm = AT.MCP()
        mm.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "g", "version": "0"}})
        r = api("goto", client="agent:g:1", name=name, g=g_slots)
        check("只能在网页上做" in str(r.get("error")), "Agent 不能整个剧本回到某一步")
        mm.close()

        print("E 没有空位的剧本 + 项目外的文件夹（Agent；设置成「拷进项目」。原地使用的测试在 file_mgmt_test.py）")
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/settings", data=json.dumps({"audio_mode": "copy"}).encode(),
                                     headers={"Content-Type": "application/json"})
        check(json.loads(OPENER.open(req, timeout=30).read()).get("audio_mode") == "copy", "设置：拷进项目")
        for nm, sd in (("K1_n1", 1), ("K1_n2", 2), ("K2_n1", 3), ("K10_n1", 4)):
            wav(ext / f"{nm}.wav", 1000 + sd)
        (ext / "K1_n1.txt").write_text("🎧 外面的台词", encoding="utf-8")
        m = AT.MCP()
        m.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "imp", "version": "0"}})
        t, e = m.tool("new_script", title="_import_e")
        t, e = m.tool("add_audio", dir=str(ext), preview=True)
        check(not e and "计划（没有写入）" in t and "新建 3 句" in t, "preview：新建 3 句，不写入")
        t, e = m.tool("add_audio", dir=str(ext))
        check(not e and "新建 3 句" in t, f"新建 3 句（{t.splitlines()[0] if t else e}）")
        lst = api("list")["scripts"]
        ename = next((x["name"] for x in lst if x.get("title") == "_import_e" or x["name"].startswith("_import_e")), None)
        if ename is None:
            print("    剧本列表：", [(x["name"], x.get("title")) for x in lst])
        ss = sents(api("view", name=ename))
        check([s.get("match") for s in sorted(ss, key=lambda s: s["start"])] == ["K1", "K2", "K10"], "按名字自然顺序：K1、K2、K10")
        k1 = next(s for s in ss if s.get("match") == "K1")
        check(Path(k1["file"]).name == "K1_n1.wav" and len(k1["alts"]) == 1, "K1：n1 主、n2 备选")
        check(k1.get("text") == "外面的台词", "外部文件夹的同名 .txt 也读")
        check(all(s["file"].startswith(rel(TMP / "uploads")) for s in ss), "项目外的拷进上传文件夹")
        wav(ext / "K10_n2.wav", 2002)
        wav(ext / "K1_n2.wav", 9999)   # 重新生成：同名、内容变了
        t, e = m.tool("add_audio", dir=str(ext))
        ss = sents(api("view", name=ename))
        k1 = next(s for s in ss if s.get("match") == "K1")
        k10 = next(s for s in ss if s.get("match") == "K10")
        check("替换 1 个" in t and len(k1["alts"]) == 1 and k1["alts"][0].endswith("K1_n2_2.wav"),
              f"K1_n2 内容变了 → 替换那一条备选（{k1['alts']}）")
        raw = json.loads((TMP / "scripts" / ename / "script.json").read_text(encoding="utf-8"))["sentences"][k1["id"]]
        check((raw.get("orig") or {}).get(k1["alts"][0]) == "K1_n2.wav", "记下原始文件名（拷贝加的 _2 不算）")
        check(any(a.endswith("K10_n2.wav") for a in k10["alts"]) and not any("K10" in a for a in k1["alts"]), "K10_n2 进 K10，不进 K1")
        t, e = m.tool("add_audio", rescan=True)
        check(not e and "已在剧本里" in t and "替换" not in t, "再扫一次：都已在剧本里")

        print("F 手动放时可以共用同一个文件")
        api("claim", name=ename, take=True)
        time.sleep(0.1)
        k2 = next(s for s in ss if s.get("match") == "K2")
        r = api("set_audio", name=ename, sid=k2["id"], file=k1["file"])
        check(not r.get("error") and r.get("shared") == [k1["id"]], f"set_audio 允许共用（{r.get('error') or r.get('shared')}）")

        print("G 名字对不上：按顺序填进空位")
        v = api("create", title="_import_g")
        gname = v["name"]
        api("claim", name=gname, take=True)
        api("add_slots", name=gname, lines=[{"text": "一"}, {"text": "二"}, {"text": "三"}])
        out = TMP / "outs"
        for i in range(1, 7):
            wav(out / f"output_{i:03d}.wav", 5000 + i)
        pl = api("import_plan", name=gname, dir=rel(out))
        check(pl["plan"]["counts"].get("skip") == 6, "默认：对不上就跳过")
        r = api("import", name=gname, dir=rel(out), in_order=True, per=2)
        ss = sorted(sents(r), key=lambda s: s["start"])
        check([Path(s["file"]).name for s in ss] == ["output_001.wav", "output_003.wav", "output_005.wav"]
              and [len(s["alts"]) for s in ss] == [1, 1, 1], "每 2 个算一句：001+002、003+004、005+006")
        check([s.get("text") for s in ss] == ["一", "二", "三"], "已有台词不被覆盖")

        print("H 内容相同、名字不同的文件（同一句台词 TTS 生成一模一样）")
        v = api("create", title="_import_h")
        hname = v["name"]
        api("claim", name=hname, take=True)
        api("add_slots", name=hname, lines=[{"text": "同じ", "match": "Q013"}, {"text": "同じ", "match": "Q059"}])
        same = TMP / "same"
        wav(same / "Q013_n1.wav", 4242)
        (same / "Q059_n1.wav").write_bytes((same / "Q013_n1.wav").read_bytes())
        r = api("import", name=hname, files=[rel(same)])   # files 里给文件夹 = 扫整个文件夹
        ss = sorted(sents(r), key=lambda s: s["start"])
        check([Path(s["file"] or "").name for s in ss] == ["Q013_n1.wav", "Q059_n1.wav"], f"两个空位都填上（{r.get('summary')}）")
        check(r["plan"]["dir"] and r["plan"]["dir"].endswith("same"), "files 里给的文件夹记成导入的文件夹")
        r = api("import", name=hname, rescan=True)
        check(r["plan"]["counts"] == {"dup": 2}, f"再扫一次：两个都已在剧本里（{r['plan']['counts']}）")
        for nm in ("R1_n1", "R2_n1"):
            (ext / f"{nm}.wav").write_bytes((same / "Q013_n1.wav").read_bytes())
        t, e = m.tool("new_script", title="_import_h2")
        t, e = m.tool("add_audio", files=[str(ext / "R1_n1.wav"), str(ext / "R2_n1.wav")])
        check(not e and "新建 2 句" in t, f"项目外内容相同的两个文件：新建 2 句（{t.splitlines()[0] if t else e}）")
        t, e = m.tool("add_audio", files=[str(ext / "R1_n1.wav"), str(ext / "R2_n1.wav")])
        check(not e and "已在剧本里 2 个" in t, "再加一次：都已在剧本里")
        m.close()
    finally:
        srv.terminate()
        srv.wait(timeout=10)
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(ext, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
