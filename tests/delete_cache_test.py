#!/usr/bin/env python3
r"""
tests/delete_cache_test.py — 剧本上的 Delete（先清音频、再删句子）、清空缓存（加星的留着）、撤销换音频后长度复原、换音频时去掉裁剪、后台连接（复用连接、
连发大请求、拒掉的请求关连接、同一端口再启动一次）、网页拼接接口已去掉；请求大小上限、音频 Range、/api/hello、同时上传同名文件（核查 #09 #12 #13）。

另起一个临时 ui_server（端口 8797），剧本和素材都放在 out/_delcache_test（结束后删掉）。全部用合成的噪声。
  uv run python tests\delete_cache_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import http.client
import json
import random
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8797
TMP = ROOT / "out" / "_delcache_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []
PAGE = "test-page"


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.loads(OPENER.open(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        j = json.loads(e.read() or b"{}")
        return {"error": j.get("error") or str(e.code), "code": e.code}


def api(action: str, **kw) -> dict:
    return post("/api/script", {"action": action, "client": PAGE, **kw})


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


def sents(v: dict) -> list:
    return (v.get("view") or v).get("sentences") or []


def delete_part() -> None:
    print("A Delete：第一下清音频（句子留着），第二下删句子")
    n = api("create", title="_dc_del")["name"]
    api("claim", name=n, take=True)
    fs = [rel(wav(TMP / "src" / f"D{i:03d}_1.wav", i, 0.6 + 0.2 * i)) for i in range(1, 4)]
    alt = rel(wav(TMP / "src" / "D001_2.wav", 9))
    ss = sents(api("import", name=n, files=fs))
    check(len(ss) == 3, f"放进 3 句（{len(ss)}）")
    s1, s2 = ss[0], ss[1]
    api("set_audio", name=n, sid=s1["id"], file=fs[0], alts=[alt])
    api("set_line", name=n, sid=s1["id"], text="台词一", match=s1.get("match") or "")
    before = {s["id"]: s for s in sents(api("view", name=n))}
    r = api("clear_audio", name=n, sids=[s1["id"], s2["id"]])
    after = {s["id"]: s for s in sents(r)}
    a1 = after[s1["id"]]
    check(r.get("cleared") == [s1["id"], s2["id"]] and not a1.get("file") and not a1.get("alts"), "主音频和备选都清掉了")
    check(a1["text"] == "台词一" and a1["start"] == before[s1["id"]]["start"] and after[s2["id"]]["start"] == before[s2["id"]]["start"],
          "台词、开始时间不变（后面的句子不动）")
    check(bool(a1.get("match")) and abs(float(a1.get("est") or 0) - 0.8) < 0.05, f"名字留着、空位长度 = 原来音频的长度（{a1.get('match')} / {a1.get('est')}）")
    check(len(after) == 3 and after[ss[2]["id"]].get("file"), "没选的句子不动")
    r = api("clear_audio", name=n, sids=[s1["id"]])
    check(r.get("cleared") == [], "对空位再清一次：什么也不做（网页这时改成删句子）")
    api("remove", name=n, sids=[s1["id"]])
    check(len(sents(api("view", name=n))) == 2, "第二下：删掉句子")
    api("undo", name=n)
    api("undo", name=n)
    back = {s["id"]: s for s in sents(api("view", name=n))}
    check(len(back) == 3 and back[s1["id"]].get("file") == fs[0] and back[s1["id"]].get("alts") == [alt], "两步都能撤销，音频和备选回来")
    check(all((ROOT / f).is_file() for f in fs), "音频文件本身没动")


def cache_part() -> None:
    print("B 清空缓存：加星的留着，配方和版本记录留着")
    n = api("create", title="_dc_cache")["name"]
    api("claim", name=n, take=True)
    f = rel(wav(TMP / "src" / "C001.wav", 21, 1.0))
    sid = sents(api("import", name=n, files=[f]))[0]["id"]
    v1 = api("render", name=n, sid=sid)["version"]
    api("star", name=n, sid=sid, n=v1["n"])
    api("reseed", name=n, sid=sid)
    v2 = api("render", name=n, sid=sid)["version"]
    check(v1.get("output") and v2.get("output") and v1["output"] != v2["output"], "渲染了两个版本")
    plan = post("/api/cache", {"clear": "plan"})
    check(plan.get("files", 0) >= 1 and plan.get("kept", 0) >= 1 and (ROOT / v2["output"]).is_file(), f"先算：会删 {plan.get('files')}、留 {plan.get('kept')}，还没删")
    r = post("/api/cache", {"clear": True})
    check(r.get("removed", 0) >= 1 and (ROOT / v1["output"]).is_file() and not (ROOT / v2["output"]).is_file(), "加星的留着，其余删掉")
    vs = api("versions", name=n, sid=sid)
    check(len(vs.get("versions") or []) == 2, "版本记录都还在")
    print("C 源音频找不到的句子：先提醒")
    (ROOT / f).unlink()
    api("reseed", name=n, sid=sid)
    api("star", name=n, sid=sid, n=None)
    plan = post("/api/cache", {"clear": "plan"})
    check(any(m["sid"] == sid for m in plan.get("missing") or []), f"列出这一句（{plan.get('missing')}）")


def undo_len_part() -> None:
    print("E 换成一条长音频、渲染过、再撤销：这一句的长度回到原来的音频")
    n = api("create", title="_dc_len")["name"]
    api("claim", name=n, take=True)
    short, long_ = rel(wav(TMP / "src" / "E001.wav", 31, 1.0)), rel(wav(TMP / "src" / "E001_long.wav", 32, 4.0))
    sid = sents(api("import", name=n, files=[short]))[0]["id"]
    api("set_audio", name=n, sid=sid, file=long_)
    api("render", name=n, sid=sid)
    s1 = next(x for x in sents(api("view", name=n)) if x["id"] == sid)
    api("undo", name=n)
    s2 = next(x for x in sents(api("view", name=n)) if x["id"] == sid)
    full = lambda x: x.get("olen") or x.get("dur")   # noqa: E731  和网页 scFull 一样
    check(abs(full(s1) - 4.0) < 0.05 and s2["file"] == short and abs(full(s2) - 1.0) < 0.05, f"长度 {full(s1)} → 撤销后 {full(s2)}")
    print("F 换音频时去掉原来的裁剪（同一步，撤销时一起回来）")
    api("commit", name=n, label="裁剪", changes=[{"p": ["sentences", sid, "trim"], "v": {"in": 0.1, "out": 0.8}}])
    r = api("set_audio", name=n, sid=sid, file=long_)
    s3 = next(x for x in sents(r) if x["id"] == sid)
    check(not s3.get("trim") and (r.get("trim_cleared") or {}).get("out") == 0.8, f"裁剪去掉了，并告诉网页去掉的是哪段（{r.get('trim_cleared')}）")
    api("undo", name=n)
    s4 = next(x for x in sents(api("view", name=n)) if x["id"] == sid)
    check(s4["file"] == short and (s4.get("trim") or {}).get("out") == 0.8, "撤销一步：音频和裁剪一起回来")
    r = api("set_audio", name=n, sid=sid, file=short)
    check((next(x for x in sents(r) if x["id"] == sid).get("trim") or {}).get("out") == 0.8 and not r.get("trim_cleared"), "放进同一条音频：裁剪不动")


def conn_part() -> None:
    print("D 连接：复用连接、连发大请求、拒掉的请求关连接")
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    ok = 0
    for _ in range(60):
        c.request("POST", "/api/upload", body=b"\0" * 300000, headers={"X-Filename": "x.txt"})
        r = c.getresponse()
        r.read()
        ok += r.status == 400
    check(ok == 60, f"同一条连接连发 60 个 300 KB 的请求都有回应（{ok}）")
    c.request("GET", "/api/settings", headers={"Origin": "http://example.com"})
    r = c.getresponse()
    r.read()
    try:
        c.request("GET", "/api/settings")
        c.getresponse().read()
        closed = False
    except Exception:   # noqa: BLE001
        closed = True
    check(r.status == 403 and closed, "别的网站来的请求：403，并关掉这条连接")
    c.close()
    try:
        OPENER.open(urllib.request.Request(f"http://127.0.0.1:{PORT}/api/sequence/plan", data=b"{}"), timeout=10)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    check(code == 404, f"网页拼接接口已去掉（{code}）")
    # 请求体上限（核查 #13）：声明的长度超过上限时不读、回 413、关连接
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    c.putrequest("POST", "/api/script")
    c.putheader("Content-Length", str(10 ** 11))
    c.putheader("Content-Type", "application/json")
    c.endheaders()
    r = c.getresponse()
    r.read()
    check(r.status == 413, f"声明 100 GB 的请求：413，不读请求体（{r.status}）")
    c.close()
    # 音频 Range（核查 #13）
    a = wav(TMP / "media" / "range.wav", 7)
    rp = a.relative_to(ROOT).as_posix()
    size = a.stat().st_size

    def rng(h: str) -> tuple[int, str, bytes]:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
        c.request("GET", "/audio?p=" + urllib.parse.quote(rp), headers={"Range": h})
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, r.getheader("Content-Range") or "", b
    st, cr, b = rng("bytes=-100")
    check(st == 206 and b == a.read_bytes()[-100:] and cr == f"bytes {size - 100}-{size - 1}/{size}", f"Range bytes=-100：最后 100 个字节（{st} {cr}）")
    st, cr, b = rng(f"bytes={size + 10}-")
    check(st == 416 and cr == f"bytes */{size}", f"Range 超出文件：416（{st} {cr}）")
    st, cr, b = rng("bytes=20-10")
    check(st == 416, f"Range 起止颠倒：416（{st}）")
    st, cr, b = rng("bytes=0-99")
    check(st == 206 and b == a.read_bytes()[:100], "Range bytes=0-99：照常")
    # 端口上是哪一份项目（核查 #12）
    h = json.loads(OPENER.open(f"http://127.0.0.1:{PORT}/api/hello", timeout=10).read())
    check(h.get("app") == "whisper-pipeline" and Path(h.get("root", "")).resolve() == ROOT.resolve(), f"/api/hello：应用标识和项目目录（{h.get('app')}）")
    # 同时上传同名、内容不同的文件（核查 #09）：两份都在，不互相覆盖
    import threading
    bodies = [bytes([65 + i]) * 50000 + str(random.random()).encode() for i in range(6)]
    got: list = [None] * len(bodies)

    def up(i: int) -> None:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/upload", data=bodies[i],
                                     headers={"X-Filename": "same.wav", "X-Dir": "racetest"})
        got[i] = json.loads(OPENER.open(req, timeout=60).read()).get("path")
    ts = [threading.Thread(target=up, args=(i,)) for i in range(len(bodies))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ok = len(set(got)) == len(bodies) and all((ROOT / g).read_bytes() == bodies[i] for i, g in enumerate(got))
    check(ok, f"6 个同名文件同时上传：6 个不同的文件，内容各自完整（{len(set(x for x in got if x))} 个）")
    p = subprocess.run([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                        "--scripts-dir", str(TMP / "scripts2"), "--upload-dir", str(TMP / "media2")],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    out = (p.stdout + p.stderr).strip()
    check(p.returncode == 0 and "已经在运行" in out,
          "同一端口再启动一次：认出已在运行的后台，直接退出" + ("" if p.returncode == 0 and "已经在运行" in out
                                                       else f"（退出码 {p.returncode}，输出：{out[-300:]!r}）"))


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "media"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                api("list")
                break
            except Exception:   # noqa: BLE001
                time.sleep(0.5)
        delete_part()
        cache_part()
        undo_len_part()
        conn_part()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:   # noqa: BLE001
            srv.kill()
        shutil.rmtree(TMP, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
