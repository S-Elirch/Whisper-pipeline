#!/usr/bin/env python3
r"""
tests/file_mgmt_test.py — 音频文件管理：原地使用 / 拷进项目、拖入、Host / Origin 检查、按剧本取音频、找回、
收集进项目、导出位置、清空时留下剧本在用的文件、迁移（连跑两次结果一样）。

另起一个临时 ui_server（端口 8795），剧本、media、导出都放在 out/_filemgmt_test（结束后删掉）；项目外的音频放在系统临时文件夹。
全部用合成的噪声，不碰 data/scripts、media/、exports/、out/ 里已有的东西。
  uv run python tests\file_mgmt_test.py          # 全部通过时最后一行是「全部通过」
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
PORT = 8795
TMP = ROOT / "out" / "_filemgmt_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []
PAGE = "test-page"


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def http(path: str, body: dict | bytes | None = None, headers: dict | None = None) -> tuple[int, bytes]:
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        r = OPENER.open(req, timeout=300)
        return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def api(action: str, client: str = PAGE, **kw) -> dict:
    code, b = http("/api/script", {"action": action, "client": client, **kw})
    j = json.loads(b or b"{}")
    return j if code == 200 else {"error": j.get("error") or str(code)}


def post(url: str, **kw) -> dict:
    code, b = http(url, kw)
    j = json.loads(b or b"{}")
    return j if code == 200 else {"error": j.get("error") or str(code), "code": code}


def wav(p: Path, seed: int, sec: float = 0.5) -> None:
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


def media_wavs() -> list[Path]:
    return sorted((TMP / "media").rglob("*.wav")) if (TMP / "media").is_dir() else []


def export(name: str, **opts) -> dict:
    r = api("export", name=name, options=opts)
    if r.get("error"):
        return r
    for _ in range(600):
        time.sleep(0.5)
        ex = json.loads(http("/api/script/progress")[1] or b"{}").get("export") or {}
        if not ex.get("busy"):
            return {"error": ex["error"]} if ex.get("error") else ex.get("result") or {}
    return {"error": "超时"}


def server_part(ext: Path, moved: Path) -> None:
    print("A Host / Origin 检查")
    code, _ = http("/api/settings", headers={"Host": "evil.example:8795"})
    check(code == 403, f"Host 不是本机 → 403（{code}）")
    code, _ = http("/api/script", {"action": "list"}, headers={"Origin": "http://evil.example"})
    check(code == 403, f"Origin 是别的网站 → 403（{code}）")
    code, _ = http("/api/script", {"action": "list"}, headers={"Origin": f"http://127.0.0.1:{PORT}"})
    check(code == 200, f"本机页面的 Origin → 200（{code}）")
    code, _ = http("/api/settings", headers={"Host": f"localhost:{PORT}"})
    check(code == 200, f"localhost:<端口> 也行（{code}）")

    print("B 原地使用（默认）：项目外的文件不拷贝，存绝对路径")
    st = json.loads(http("/api/settings")[1])
    check(st.get("audio_mode") == "inplace", f"默认原地使用（{st.get('audio_mode')}）")
    tok = post("/api/pick_files")
    check(tok.get("n") == 3, f"选文件窗口（测试用环境变量）拿到 3 个（{tok}）")
    v = api("create", title="_fm_a")
    a = v["name"]
    api("claim", name=a, take=True)
    r = api("import", name=a, files_token=tok["token"])
    ss = (r.get("view") or {}).get("sentences") or []
    k1 = next((s for s in ss if s.get("match") == "K1"), {})
    check(len(ss) == 2 and Path(k1.get("file") or "") == (ext / "K1_n1.wav").resolve(), f"K1 的主音频是原来的绝对路径（{k1.get('file')}）")
    check(len(k1.get("alts") or []) == 1 and Path(k1["alts"][0]) == (ext / "K1_n2.wav").resolve(), "K1_n2 作备选，也是原路径")
    check(not media_wavs(), "media/ 里没有拷贝")
    j = api("listen", name=a, sid=k1["id"])
    check(bool(j.get("path")) and not j.get("error"), f"能渲染（{j.get('error') or j.get('path')}）")
    res = export(a, whole=True, each=True)
    check(not res.get("error") and len(res.get("files") or []) == 3, f"能导出整段 + 逐句（{res.get('error') or len(res.get('files') or [])}）")
    check(Path(res.get("abs") or "").resolve().parent == (TMP / "exports" / a).resolve(), f"导出到 exports/<剧本>/<时间>/（{res.get('abs')}）")
    hs = post("/api/script", action="history", client=PAGE, name=a, sid=k1["id"])   # 只为确认剧本还能读
    check(not hs.get("error"), "剧本正常")
    ex = api("exports", name=a).get("exports") or []
    check(len(ex) == 1 and ex[0].get("abs"), "导出列表读到这次导出（带绝对路径）")

    print("C 按剧本取音频；项目外的路径直接问一律拒绝")
    code, b = http(f"/audio?script={a}&sid={k1['id']}")
    check(code == 200 and len(b) == (ext / "K1_n1.wav").stat().st_size, f"?script=&sid= 取到主音频（{code}，{len(b)} 字节）")
    code, b = http(f"/audio?script={a}&sid={k1['id']}&alt=0")
    check(code == 200 and len(b) == (ext / "K1_n2.wav").stat().st_size, f"&alt=0 取到备选（{code}）")
    code, _ = http("/audio?p=" + urllib.parse.quote(str((ext / "K1_n1.wav").resolve())))
    check(code == 403, f"?p=<项目外的绝对路径> → 403（{code}）")
    code, b = http(f"/api/envelope?script={a}&sid={k1['id']}")
    check(code == 200, f"包络也按剧本取（{code} {b[:120]!r}）")
    code, _ = http("/audio?p=" + urllib.parse.quote("../../etc/passwd"))
    check(code != 200, f"跳出项目的相对路径 → 拒绝（{code}）")

    print("D 拷进项目：拷到 media/<剧本>/，同一个文件不多拷")
    check(post("/api/settings", audio_mode="copy").get("audio_mode") == "copy", "设置改成拷进项目")
    for t in ("_fm_b", "_fm_c"):
        v = api("create", title=t)
        api("claim", name=v["name"], take=True)
        r = api("import", name=v["name"], files_token=tok["token"])
        ss = (r.get("view") or {}).get("sentences") or []
        check(ss and all(not Path(s["file"]).is_absolute() and "/media/" in "/" + s["file"] for s in ss), f"{t}：引用是项目里的相对路径（{[s['file'] for s in ss]}）")
    check(len(media_wavs()) == 3, f"两个剧本加同样 3 个文件，media/ 里只有 3 个（{len(media_wavs())}）")

    print("E 拖入：不管哪种设置都拷进 media/")
    check(post("/api/settings", audio_mode="inplace").get("audio_mode") == "inplace", "设置改回原地使用")
    code, b = http("/api/upload", (ext / "K2_n1.wav").read_bytes() + b"x", headers={"X-Filename": "drag.wav", "X-Dir": "_fm_a"})
    j = json.loads(b)
    check(code == 200 and "/media/" in "/" + j.get("path", ""), f"拖入的 → media/（{j.get('path')}）")

    print("F 源文件夹搬走：显示缺失；缓存里的照样播放；「指定文件夹」一次找回；撤销恢复缺失")
    os.rename(ext, moved)
    v = api("view", name=a)
    miss = v.get("missing") or []
    check(len(miss) == 3 and sum(1 for m in miss if m["alt"] is None) == 2, f"缺 3 个（主音频 2 + 备选 1）：{[(m['sid'], m['alt']) for m in miss]}")
    j = api("listen", name=a, sid=k1["id"])
    check(bool(j.get("path")) and not j.get("error"), f"缓存里有成品：照样能听（{j.get('error') or 'ok'}）")
    d = api("describe", name=a)
    check(any("找不到音频文件" in c for c in d.get("checks") or []) and any("找不到备选" in c for c in d.get("checks") or []),
          "Agent 读剧本的检查里列出缺失的主音频和备选")
    pk = post("/api/pick_folder")
    r = api("relocate", name=a, dir_token=pk.get("token"))
    check(r.get("found") == 3 and r.get("left") == 0, f"找回 3 个，还缺 0（{r.get('error') or r}）")
    v = r.get("view") or {}
    check(not v.get("missing") and Path(next(s for s in v["sentences"] if s["id"] == k1["id"])["file"]).parent == moved.resolve(),
          "引用改到新位置")
    lab = v.get("undo") or ""
    check(lab.startswith("找回 3 个音频"), f"一条修改，标签写明找回几个（{lab}）")
    u = api("undo", name=a)
    v = api("view", name=a)
    check(len(v.get("missing") or []) == 3, f"撤销后恢复成缺失（{len(v.get('missing') or [])}），也不会自动又找回")
    r = api("relocate", name=a, dir_token=post("/api/pick_folder").get("token"))
    check(r.get("found") == 3, f"再找回一次（{r.get('found')}）{u.get('error') or ''}")

    print("G 把素材收集进项目（一条可撤销的修改）")
    r = api("collect_media", name=a)
    v = r.get("view") or {}
    check(r.get("copied") == 3 and v.get("outside") == 0, f"拷进 3 个，剧本里不再有项目外的引用（{r.get('error') or r.get('copied')}，{v.get('outside')}）")
    check(all(not Path(f).is_absolute() for s in v.get("sentences") or [] for f in [s["file"]] + (s.get("alts") or [])), "引用都是相对路径")
    api("undo", name=a)
    v = api("view", name=a)
    check(v.get("outside") == 3, f"撤销后引用回到项目外（{v.get('outside')}）")

    print("H 导出位置：改到项目外的文件夹，下面还是 <剧本>/<时间>/；打开文件夹只接受导出位置")
    root2 = Path(tempfile.mkdtemp(prefix="wp_fm_exroot_"))
    try:
        check(post("/api/settings", export_root=str(root2)).get("export_root") == str(root2), "导出位置改到项目外")
        check("error" in post("/api/settings", export_root="relative/dir"), "相对路径的导出位置不接受")
        res = export(a, whole=True)
        check(not res.get("error") and Path(res["abs"]).resolve().parent == (root2 / a).resolve(), f"导出到 新位置/<剧本>/<时间>/（{res.get('abs')}）")
        ex = api("exports", name=a).get("exports") or []
        check(len(ex) == 2, f"导出列表同时读新位置和项目里的 exports/（{len(ex)}）")
        r = post("/api/open", path=str(ext.parent))
        check("error" in r and r.get("code") in (403, 500, 400), f"项目外、不在导出位置下的文件夹不让打开（{r.get('error')}）")
        post("/api/settings", export_root="")
    finally:
        shutil.rmtree(root2, ignore_errors=True)
    shutil.move(str(moved), str(ext))   # 放回去，结束时一起删


def inproc_part() -> None:
    """不经过 HTTP：清空时留下剧本在用的文件；迁移连跑两次；旧配方按 sha 找输入。全部在 TMP 里。"""
    sys.path.insert(0, str(ROOT / "ui"))
    sys.path.insert(0, str(ROOT))
    from engine import script as S  # noqa: E402
    import script_service as ss  # noqa: E402
    import ui_server as U  # noqa: E402

    base = TMP / "inproc"
    S.SCRIPTS_DIR = base / "scripts"
    U.SETTINGS_FILE = base / "settings.json"
    U.MEDIA_DIR = U.UPLOAD_DIR = base / "media"
    U.EXPORTS_DIR = base / "exports"
    U.OLD_UPLOAD_DIR = base / "old_uploads"
    U.OLD_EXPORTS_DIR = base / "old_scripts"
    U.ARCHIVE_DIR = base / "archive"
    U._apply_settings()

    print("I 清空中间结果：剧本在用的文件留下")
    sp = base / "space"
    wav(sp / "keep.wav", 1)
    wav(sp / "gone.wav", 2)
    U.CLEAR_TARGETS["_t"] = (sp, "测试")
    old_used = ss.used_files
    ss.used_files = lambda: {U.rel(sp / "keep.wav")}
    try:
        r = U.clear_outputs("_t")
    finally:
        ss.used_files = old_used
        U.CLEAR_TARGETS.pop("_t", None)
    check((sp / "keep.wav").is_file() and not (sp / "gone.wav").exists(), f"keep.wav 留下、gone.wav 清掉（{r.get('mode')}）")

    print("J 迁移：先完整拷贝、核对，改引用，再删旧的；连跑两次结果一样")
    wav(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n1.wav", 11)
    wav(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n2.wav", 12)
    wav(U.OLD_UPLOAD_DIR / "_decoded" / "x.wav", 13)
    wav(U.OLD_EXPORTS_DIR / "剧本甲" / "2026-01-01_1200" / "剧本甲.wav", 14)
    f1, f2 = U.rel(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n1.wav"), U.rel(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n2.wav")
    sha1 = S.fingerprint(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n1.wav")["sha"]
    scr = S.create_script("迁移测试", None)
    scr.commit("放音频", [(["sentences", "s1"], {"id": "s1", "file": f1, "fp": S.fingerprint(U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n1.wav"),
                                                "alts": [f2], "start": 0.0, "ov": {}, "seeds": {"bed": 0, "room": 7}, "selected": None}),
                       (["next_sid"], 2)])
    S.touch(scr)
    r1 = U.migrate()
    scr = S.open_script(scr.dir.name)
    s1 = scr.sentences["s1"]
    new1 = U.rel(U.MEDIA_DIR / "uploads" / "剧本甲" / "P1_n1.wav")
    check(r1["uploads"] == 2 and s1["file"] == new1 and s1["alts"] == [U.rel(U.MEDIA_DIR / "uploads" / "剧本甲" / "P1_n2.wav")],
          f"上传的 2 个 → media/uploads/，主音频和备选的引用都改了（{r1}）")
    check(not (U.OLD_UPLOAD_DIR / "剧本甲" / "P1_n1.wav").exists() and (U.OLD_UPLOAD_DIR / "_decoded" / "x.wav").is_file(),
          "旧的删掉；_decoded 不迁移、不动")
    check(scr.groups[-1]["label"] == "迁移：上传的音频移到 media/" and scr.groups[-1].get("by") == "system", "每个剧本一条修改，记成 system")
    bk = list(U.ARCHIVE_DIR.glob("pre-media-*/*/script.json"))
    check(len(bk) == 1 and json.loads(bk[0].read_text(encoding="utf-8"))["sentences"]["s1"]["file"] == f1, "改之前的 script.json 备份了")
    check((U.EXPORTS_DIR / "剧本甲" / "2026-01-01_1200" / "剧本甲.wav").is_file() and not (U.OLD_EXPORTS_DIR / "剧本甲" / "2026-01-01_1200" / "剧本甲.wav").exists(),
          "out/scripts → exports/")
    g = len(scr.groups)
    r2 = U.migrate()
    scr = S.open_script(scr.dir.name)
    check(r2["uploads"] == 0 and r2["exports"] == 0 and not r2["problems"] and len(scr.groups) == g and scr.sentences["s1"]["file"] == new1,
          f"再跑一次：什么都不变（{r2}）")

    print("K 旧配方（冻结快照）的路径失效：按 sha 在剧本各句的音频里找")
    p = ss.recipe_input({"input": {"path": f1, "sha": sha1}}, scr)
    check(p is not None and p.resolve() == (U.MEDIA_DIR / "uploads" / "剧本甲" / "P1_n1.wav").resolve(), f"找到新位置（{p}）")


def main() -> int:
    import urllib.parse  # noqa: F401（server_part 里用）

    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    ext = Path(tempfile.mkdtemp(prefix="wp_fm_ext_"))
    moved = ext.parent / (ext.name + "_moved")
    wav(ext / "K1_n1.wav", 1)
    wav(ext / "K1_n2.wav", 2)
    wav(ext / "K2_n1.wav", 3)
    env = {**os.environ, "WP_PICK_FILES": "\n".join(str(ext / n) for n in ("K1_n1.wav", "K1_n2.wav", "K2_n1.wav")),
           "WP_PICK_FOLDER": str(moved)}
    srv = subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT), "--no-browser",
                            "--scripts-dir", str(TMP / "scripts"), "--upload-dir", str(TMP / "media"), "--exports-dir", str(TMP / "exports")],
                           cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                api("list")
                break
            except Exception:
                time.sleep(0.5)
        server_part(ext, moved)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
    try:
        inproc_part()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(ext, ignore_errors=True)
        shutil.rmtree(moved, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
