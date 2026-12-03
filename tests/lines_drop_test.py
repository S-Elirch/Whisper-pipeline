#!/usr/bin/env python3
r"""
tests/lines_drop_test.py — 台本导入（验收 #4 #6 #8 #9 #10）、拖放换音频（#14）、同名 .txt 台词（#2）、读不了的音频（#13）。

另起一个临时 ui_server（端口 8794），剧本和素材都放在 out/_lines_test（结束后删掉）；项目外的音频放在系统临时文件夹。
全部用合成的噪声。
  uv run python tests\lines_drop_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8794
TMP = ROOT / "out" / "_lines_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []
PAGE = "test-page"


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def api(action: str, client: str = PAGE, **kw) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script", data=json.dumps({"action": action, "client": client, **kw}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(OPENER.open(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        j = json.loads(e.read() or b"{}")
        return {"error": j.get("error") or str(e.code), "sid": j.get("sid"), "code": e.code}


def wav(p: Path, seed: int, sec: float = 0.6) -> Path:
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
    return p


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def new_script(title: str) -> str:
    n = api("create", title=title)["name"]
    api("claim", name=n, take=True)
    return n


def sents(v: dict) -> list:
    return (v.get("view") or v).get("sentences") or []


def parse_part() -> None:
    print("A 台本的几种写法")
    sys.path.insert(0, str(ROOT / "ui"))
    sys.path.insert(0, str(ROOT))
    import importer as I  # noqa: E402

    it, f = I.parse_script("0001.wav|spk|JP|こんにちは\n0002.wav|spk|JP|さようなら")
    check(f == "list" and [x["name"] for x in it] == ["0001", "0002"] and it[0]["text"] == "こんにちは" and not it[0]["audio"],
          "Style-Bert-VITS2 的 list：名字 = 文件名去后缀，台词 = 最后一段")
    it, f = I.parse_script("D:\\GPT-SoVITS\\output\\tmp_a_0.wav|librarian|ja|台词一\nD:\\x\\b.wav|librarian|ja|台词二")
    check(f == "list" and it[0]["name"] == "tmp_a_0" and it[0]["audio"] == "D:\\GPT-SoVITS\\output\\tmp_a_0.wav" and it[1]["text"] == "台词二",
          "GPT-SoVITS 的 list：盘符不当名字，记下音频路径")
    it, f = I.parse_script("L001\t……鍵、閉めてきました。\nL002\tもう、誰も来ませんね。")
    check(f == "tab" and it[0]["name"] == "L001" and it[0]["text"].startswith("……鍵"), "Tab 版：名字⇥台词，台词里不带名字")
    it, f = I.parse_script("K1：台词\nK2:台词2")
    check(f == "named" and [x["name"] for x in it] == ["K1", "K2"], "「名字：台词」全角半角冒号都认")
    it, f = I.parse_script("D:\\out\\x.wav 是一行字")
    check(it[0]["name"] is None, "「D:\\…」开头不算名字")
    it, f = I.parse_script("L001,台词\nL002,\"带,逗号\"", "csv")
    check(f == "csv" and it[1]["text"] == "带,逗号", "CSV")


def server_part(ext: Path) -> None:
    print("B 先音频后台本（M2）：同名的填台词，不再建一套空句子")
    n = new_script("_lt_m2")
    fs = [rel(wav(TMP / "m2" / f"{i:04d}.wav", i)) for i in range(1, 4)]
    r = api("import", name=n, files=fs)
    check(len(sents(r)) == 3, f"放进 3 句（{len(sents(r))}）")
    lst = "\n".join(f"{i:04d}.wav|spk|JP|台词{i}" for i in range(1, 4))
    p = api("lines_plan", name=n, text=lst)["plan"]
    check(p["counts"].get("fill") == 3 and not p["counts"].get("new") and p["review"], f"计划：填台词 3 句、不新建（{p['counts']}）")
    r = api("lines_commit", name=n, text=lst)
    ss = sents(r)
    check(len(ss) == 3 and [s["text"] for s in ss] == ["台词1", "台词2", "台词3"], f"台词填进去了，还是 3 句（{[s.get('text') for s in ss]}）")
    r = api("lines_commit", name=n, text=lst.replace("台词2", "改过的台词"))
    s2 = next(s for s in sents(r) if s["match"] == "0002")
    check(s2["text"] == "改过的台词" and r["plan"]["counts"].get("over") == 1 and r["plan"]["counts"].get("same") == 2,
          "台词不同时默认换成台本的；一样的不动")
    r = api("lines_commit", name=n, text=lst.replace("台词3", "不要这个"), override={"2": "keep"})
    s3 = next(s for s in sents(r) if s["match"] == "0003")
    check(s3["text"] == "台词3", "逐行选「保留原来的」")
    u = api("undo", name=n)
    check(not u.get("error"), "一次导入一步，能撤销")

    print("C list 写了本机路径：找得到的连音频一起放进来，找不到的留空位")
    n = new_script("_lt_m3")
    a, b = wav(ext / "tmp_a_0.wav", 11), wav(ext / "tmp_b_0.wav", 12)
    lst = f"{a}|lib|ja|台词一\n{b}|lib|ja|台词二\n{ext / 'gone_0.wav'}|lib|ja|台词三"
    p = api("lines_plan", name=n, text=lst)["plan"]
    check(p["n_audio"] == 2 and p["n_missing"] == 1, f"2 个带音频、1 个找不到（{p['n_audio']} / {p['n_missing']}）")
    r = api("lines_commit", name=n, text=lst)
    ss = sents(r)
    check(len(ss) == 3 and Path(ss[0]["file"]) == a.resolve() and ss[1]["text"] == "台词二" and not ss[2]["file"] and ss[2]["match"] == "gone_0",
          f"两句带音频（原地使用）、一句空位等 gone_0（{[(s.get('file'), s.get('match')) for s in ss]}）")
    r = api("lines_commit", name=n, text=lst)
    check(len(sents(r)) == 3 and r["plan"]["counts"].get("same") == 3, "再导一次：按音频对上，不重复")

    print("D 只有台词、after 插在中间、按顺序填")
    n = new_script("_lt_m6")
    r = api("lines_commit", name=n, text="第一句\n第二句\n第三句")
    ss = sents(r)
    check([s["match"] for s in ss] == ["L001", "L002", "L003"] and not r["plan"]["review"], "只有台词：自动编 L001…，不出预览")
    r = api("lines_commit", name=n, text="插进来的", after=ss[0]["id"])
    ss = sents(r)
    check(ss[1]["text"] == "插进来的" and ss[1]["match"] == "L004", f"选中一句时插在它后面（{[s['text'] for s in ss]}）")
    n = new_script("_lt_m4")
    fs = [rel(wav(TMP / "m4" / f"{h}.wav", 30 + k)) for k, h in enumerate(("a8f3c1", "b92d07", "c47e5a"))]
    api("import", name=n, files=fs)
    p = api("lines_plan", name=n, text="一\n二\n三")["plan"]
    check(p["unmatched"] == 3 and p["free"] == 3 and p["review"], f"名字对不上：预览里提供按顺序填（{p['unmatched']} / {p['free']}）")
    r = api("lines_commit", name=n, text="一\n二\n三", in_order=True)
    ss = sents(r)
    check(len(ss) == 3 and [s["text"] for s in ss] == ["一", "二", "三"], f"按顺序填进 3 句（{[s.get('text') for s in ss]}）")

    print("E 拖到一句上换音频；同名 .txt 当台词")
    n = new_script("_lt_drop")
    f1 = rel(wav(TMP / "d" / "K1_1.wav", 41))
    f2 = rel(wav(TMP / "d" / "K1_2.wav", 42))
    r = api("import", name=n, files=[f1], side_texts={"k1_1": "拖进来的台词"})
    s = sents(r)[0]
    check(s["text"] == "拖进来的台词", "一起拖进来的同名 .txt 当台词")
    r = api("set_audio", name=n, sid=s["id"], file=f2)
    s = sents(r)[0]
    check(s["file"] == f2 and f1 in (s.get("alts") or []), "换掉这句的音频，原来的进备选")

    print("F 读不了的音频：照单全收、标出来；试听和整段都停下并写明第几句")
    n = new_script("_lt_bad")
    good = rel(wav(TMP / "bad" / "L001_1.wav", 51))
    empty = TMP / "bad" / "L002_empty.wav"
    empty.write_bytes(b"")
    r = api("import", name=n, files=[good, rel(empty)])
    ss = sents(r)
    bad = next((s for s in ss if "empty" in (s.get("file") or "")), {})
    check(len(ss) == 2 and "unreadable" in (bad.get("flags") or []) and "0 字节" in bad.get("bad", ""), f"0 字节的照样放进来，标「读不了」（{bad.get('flags')} {bad.get('bad')}）")
    j = api("listen", name=n, sid=bad.get("id"))
    check(j.get("code") == 400 and j.get("sid") == bad.get("id") and "第 2 句" in j.get("error", "") and "L002_empty.wav" in j.get("error", ""),
          f"单句试听：中文写明第几句、哪个文件，带句子 id（{j.get('error')}）")
    j = api("preview", name=n)
    check(j.get("sid") == bad.get("id") and "读不了" in j.get("error", ""), f"整段试听停下，同样写明（{j.get('error')}）")


def misc_part() -> None:
    print("G 两个标签页、误贴例子、AI 改的台词默认不勾、接入 AI 的配置")
    n = new_script("_lt_tabs")
    api("claim", client="tab-old", name=n, take=True, busy="导出")
    j = api("claim", client="tab-new", name=n, take=True, auto=True)["lock"]
    check(not j["mine"] and j.get("busy") == "导出", f"旧标签页正在导出：新标签页不接过，写明原因（{j}）")
    api("claim", client="tab-old", name=n, busy="")
    j = api("claim", client="tab-new", name=n, take=True, auto=True)["lock"]
    check(j["mine"], "旧标签页不忙了：新标签页自动接过")
    j = api("claim", client="tab-old", name=n)["lock"]
    check(not j["mine"] and j.get("by_page"), "旧标签页的心跳知道是被另一个页面接过（盖一层提示）")
    sys.path.insert(0, str(ROOT))
    from engine import motion as mo  # noqa: E402

    r = api("import_writing", client="tab-new", name=n, text=json.dumps(mo.EXAMPLE, ensure_ascii=False), no_audio=True)
    check(r.get("example") is True, "贴进来的是说明里的例子：提醒，不导入")
    api("lines_commit", client="tab-new", name=n, text="L1：もう、誰も来ませんね。")
    doc = {"format": mo.FORMAT, "version": 2, "title": "t", "listener": {"pose": "upright"},
           "clips": [{"match": "L1", "text": "已经没有人来了。", "keys": [{"at": "start", "where": "left"}]}]}
    r = api("import_writing", client="tab-new", name=n, text=json.dumps(doc, ensure_ascii=False), no_audio=True)
    fs = {f["k"]: f for row in r.get("rows") or [] for f in row.get("fields") or []}
    check(r.get("need_confirm") and "text" in fs and not fs["text"]["on"],
          f"AI 把台词改成中文：对照表里台词默认不勾（{ {k: f['on'] for k, f in fs.items()} }）")
    b = api("brief", client="tab-new", name=n).get("text", "")
    check(b.rstrip().endswith("（在这里用自己的话描述：谁、从哪里来、每句话时在哪、怎么动、最后去哪。）") and "## 我的场景" in b and "不要改 `text`" in b,
          "还没写过走位：说明最后一节是「我的场景」，并写明不要改台词")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/mcp_config")
    m = json.loads(OPENER.open(req, timeout=30).read())
    check(m.get("exists") and "wp_mcp.py" in m.get("code", "") and json.loads(m["desktop"])["mcpServers"]["whisper-pipeline"]["args"][0].endswith("wp_mcp.py"),
          "接入 AI 的配置按本机路径填好")


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    ext = Path(tempfile.mkdtemp(prefix="wp_lt_ext_"))
    parse_part()
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "media"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                api("list")
                break
            except Exception:
                time.sleep(0.5)
        server_part(ext)
        misc_part()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(ext, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
