#!/usr/bin/env python3
r"""
tests/export_test.py — 导出格式（48 kHz 固定、默认 24 bit、16 bit 加 TPDF 抖动、逐句 / 对齐逐句限幅、单句整句压低的提示）。

另起一个临时 ui_server（端口 8796，剧本和上传放在 out/_export_test，结束后删掉），用合成的噪声音频
（44.1 kHz 16 bit、48 kHz 16 bit、96 kHz 浮点各一个），不碰项目里已有的剧本。
  uv run python tests\export_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import space_chain as sc  # noqa: E402

PORT = 8796
TMP = ROOT / "out" / "_export_test"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAIL: list[str] = []
PAGE = "test-page"
LIM = 10 ** (sc.CLIP_DB / 20)
EXPORTED: set = set()   # 导出写在 TMP/exports/<剧本>/ 下（--exports-dir）；结束时和 TMP 一起删


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAIL.append(what)


def api(action: str, **kw) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script", data=json.dumps({"action": action, "client": PAGE, **kw}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(OPENER.open(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode("utf-8", "replace")}


def progress() -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/script/progress", data=b"{}", headers={"Content-Type": "application/json"})
    try:
        return json.loads(OPENER.open(req, timeout=30).read())
    except Exception:
        return json.loads(OPENER.open(f"http://127.0.0.1:{PORT}/api/script/progress", timeout=30).read())


def noise(sr: int, sec: float, seed: int, amp: float = 0.3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * sec)
    t = np.arange(n) / sr
    env = np.clip(np.minimum(t / 0.05, (sec - t) / 0.05), 0, 1)
    return (amp * rng.standard_normal(n) * env).clip(-0.99, 0.99)


def info(p: Path) -> tuple[int, str]:
    import soundfile as sf

    i = sf.info(str(p))
    return int(i.samplerate), str(i.subtype)


def peak(p: Path) -> float:
    y, _ = sc.read(p)
    return float(np.max(np.abs(y)))


def export(name: str, **opts) -> dict:
    r = api("export", name=name, options=opts)
    if r.get("error"):
        return {"error": r["error"]}
    for _ in range(600):
        time.sleep(0.5)
        ex = progress().get("export") or {}
        if not ex.get("busy"):
            res = {"error": ex["error"]} if ex.get("error") else ex.get("result") or {}
            if res.get("dir"):
                EXPORTED.add((ROOT / res["dir"]).parent)
            return res
    return {"error": "超时"}


def main() -> int:
    import soundfile as sf

    shutil.rmtree(TMP, ignore_errors=True)
    src = TMP / "in"
    src.mkdir(parents=True)
    sf.write(str(src / "E01_n1.wav"), noise(44100, 1.2, 1), 44100, subtype="PCM_16")
    sf.write(str(src / "E02_n1.wav"), noise(48000, 1.0, 2), 48000, subtype="PCM_16")
    sf.write(str(src / "E03_n1.wav"), noise(96000, 1.1, 3), 96000, subtype="FLOAT")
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
        v = api("create", title="_export_test")
        name = v["name"]
        api("claim", name=name, take=True)
        r = api("import", name=name, dir=str(src.relative_to(ROOT)).replace("\\", "/"))
        ids = [s["id"] for s in api("view", name=name)["sentences"]]
        check(len(ids) == 3, f"三句（{r.get('summary') or r.get('error')}）")
        api("params", name=name, sids=[ids[0]], values={"gain_db": 12})
        api("params", name=name, sids=[ids[1]], values={"vol": [{"t": 0, "db": 12}]})

        print("单句整句压低：网页能看到压低了多少")
        j = api("listen", name=name, sid=ids[1])
        check(bool(j.get("peak_scaled")) and (j.get("peak_db") or 0) > 0.5, f"音量轨道 +12 dB 的句子：整句压低 {j.get('peak_db')} dB")
        j0 = api("listen", name=name, sid=ids[2])
        check(not j0.get("peak_scaled") and j0.get("peak_db") == 0.0, "没超的句子：不提示")
        j1 = api("listen", name=name, sid=ids[0])
        check(peak(ROOT / j1["path"]) <= LIM + 1e-3, f"增益 +12 dB 的单句试听也限幅（峰值 {20 * np.log10(peak(ROOT / j1['path'])):.2f} dBFS）")

        print("默认导出：48 kHz、24 bit；逐句 / 对齐逐句限幅")
        res = export(name, whole=True, each=True, aligned=True, sr=44100)
        check(not res.get("error"), f"导出成功 {res.get('error') or res.get('dir')}")
        files = [ROOT / f for f in res.get("files") or [] if f.endswith(".wav")]
        check(len(files) == 7, f"整段 1 + 逐句 3 + 对齐逐句 3 = {len(files)}")
        fmts = {info(f) for f in files}
        check(fmts == {(48000, "PCM_24")}, f"全部 48 kHz / 24 bit（传了 sr=44100 也不用）：{fmts}")
        pk = max(peak(f) for f in files)
        check(pk <= LIM + 2e-4, f"所有文件峰值 ≤ −1 dBFS（最大 {20 * np.log10(pk):.2f} dBFS）")
        check(res.get("limit_each", 0) > 0 and res.get("limit_each_files") == 2, f"逐句的保护次数（{res.get('limit_each')} 处，{res.get('limit_each_files')} 个文件）")
        rec = json.loads((ROOT / res["dir"] / "设置记录.json").read_text(encoding="utf-8"))
        check(rec["sr"] == 48000 and rec["subtype"] == "PCM_24" and len(rec.get("limit_spans_each") or {}) == 2, "导出记录：48000、PCM_24、逐句的保护时间段")

        print("16 bit：TPDF 抖动、两次导出逐位相同")
        a = export(name, whole=True, subtype="PCM_16")
        time.sleep(1.1)
        b = export(name, whole=True, subtype="PCM_16")
        fa, fb = ROOT / a["files"][0], ROOT / b["files"][0]
        check(info(fa) == (48000, "PCM_16"), f"16 bit 导出：{info(fa)}")
        check(fa.read_bytes() == fb.read_bytes(), "两次导出逐位相同")
        c = export(name, whole=True, subtype="FLOAT")
        check(info(ROOT / c["files"][0]) == (48000, "FLOAT"), "32 bit 浮点导出")
        y16, _ = sf.read(str(fa), dtype="float64")
        yf, _ = sf.read(str(ROOT / c["files"][0]), dtype="float64")
        e = (y16 - yf) * 32768   # 16 bit 相对浮点的误差，单位 LSB：TPDF 抖动 + 量化 ≈ 标准差 0.5 LSB（只截断约 0.29）
        check(0.4 < float(np.std(e)) < 0.65 and float(np.max(np.abs(e))) <= 2.5, f"16 bit 的误差是平坦的抖动底噪（标准差 {np.std(e):.2f} LSB，最大 {np.max(np.abs(e)):.2f}）")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        shutil.rmtree(TMP, ignore_errors=True)
        for d in EXPORTED:
            if d.name.startswith("_export_test") or d.name.startswith("export_test"):
                shutil.rmtree(d, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
