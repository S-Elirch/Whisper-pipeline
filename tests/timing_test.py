#!/usr/bin/env python3
r"""
tests/timing_test.py — Agent 批量调句间停顿（set_params 的 timing）：

  - gap = 上一句说完到这一句开口（去掉首尾静音、按裁剪）；start = 开始时间
  - ripple（默认）后面的句子跟着移、各自的停顿不变；ripple=false 只移这一句
  - 一次调用改多处 = 历史里一步，撤销一步全部回去
  - preview 不写入；小于 0、同一句写两次、gap 和 start 都写 → 整批不写入
  - 和「停顿太赶 / 重叠」检查、写作格式导入的 gap 是同一个算法

不启动后台，剧本和音频都在 out/_timing_test 里（结束后删掉）。音频是合成的：0.3 s 静音 + 1.0 s 噪声 + 0.2 s 静音。
  uv run python tests\timing_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import random
import shutil
import struct
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import script as S  # noqa: E402
import ui_server as U  # noqa: E402  （只导入，不启动后台）

TMP = ROOT / "out" / "_timing_test"
FAIL: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def wav(p: Path, seed: int, lead: float = 0.3, body: float = 1.0, tail: float = 0.2) -> Path:
    sr = 16000
    rnd = random.Random(seed)
    n0, n1, n2 = int(sr * lead), int(sr * body), int(sr * tail)
    fr = b"\0\0" * n0 + b"".join(struct.pack("<h", int(8000 * (rnd.random() * 2 - 1))) for _ in range(n1)) + b"\0\0" * n2
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(fr)
    return p


def api(action: str, **kw) -> dict:
    return U.ss.handle(action, {"client": "agent:test:1", **kw})


def starts(name: str) -> dict:
    S._OPEN.clear()
    sc = S.open_script(name)
    return {sid: round(float(s.get("start") or 0), 3) for sid, s in sc.sentences.items()}


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    S.SCRIPTS_DIR = TMP / "scripts"
    S._OPEN.clear()
    try:
        files = [wav(TMP / "media" / f"T{i}_1.wav", i) for i in range(1, 6)]
        out = api("create", title="timing", defaults={"bank": "field_x"})
        name = out["name"]
        sc = S.open_script(name)
        ch = []
        for i, f in enumerate(files, 1):   # 开始时间 0、2、4、6、8（每句 1.5 s 长，说话在 0.3–1.3 s）
            ch.append((["sentences", f"s{i}"], {"id": f"s{i}", "file": U.rel(f), "fp": S.fingerprint(f), "alts": [], "text": "",
                                                 "match": f"T{i}", "start": float(2 * (i - 1))}))
        ch.append((["next_sid"], 6))
        sc.commit("加五句", ch)
        bounds = U.ss._speech_bounds(sc.sentences["s1"])
        check(abs(bounds[0] - 0.3) < 0.05 and abs(bounds[1] - 1.3) < 0.05, f"开口 / 说完的时刻按去掉首尾静音算（{bounds[0]:.2f}–{bounds[1]:.2f} s）")

        print("预览")
        r = api("timing", name=name, items=[], preview=True)
        gaps = [round(x["gap"], 1) for x in r["rows"]]
        check(r["moved"] == 0 and gaps[1:] == [1.0] * 4, f"不给 items：只列出现在的停顿（{gaps}）")
        before = starts(name)
        r = api("timing", name=name, items=[{"sid": "s2", "gap": 2.0}], preview=True)
        check(r["moved"] == 4 and starts(name) == before, "preview：算出会移动 4 句，但什么都没写")

        print("ripple（默认）")
        r = api("timing", name=name, items=[{"sid": "s2", "gap": 2.0}])
        st = starts(name)
        check(r.get("g") and abs(st["s2"] - 3.0) < 0.06 and abs(st["s5"] - 9.0) < 0.06 and abs(st["s1"]) < 1e-6,
              f"s2 前停顿改成 2 s：s2 和后面三句一起后移 1 s，s1 不动（{st}）")
        gaps = [round(x["gap"], 1) for x in api("timing", name=name, items=[], preview=True)["rows"]]
        check(gaps[1:] == [2.0, 1.0, 1.0, 1.0], f"后面几句之间的停顿不变（{gaps}）")

        print("一次改多处 = 一步")
        n0 = len(S.open_script(name).groups)
        r = api("timing", name=name, items=[{"sid": "s5", "gap": 0.5}, {"sid": "s3", "gap": 3.0}])
        S._OPEN.clear()
        sc = S.open_script(name)
        gaps = [round(x["gap"], 1) for x in api("timing", name=name, items=[], preview=True)["rows"]]
        check(len(sc.groups) == n0 + 1, "两处一起改：历史里只多一步")
        check(gaps[1:] == [2.0, 3.0, 1.0, 0.5], f"按时间先后依次算：s3 前 3 s、s5 前 0.5 s，其余不变（{gaps}）")
        api("undo", name=name)
        gaps = [round(x["gap"], 1) for x in api("timing", name=name, items=[], preview=True)["rows"]]
        check(gaps[1:] == [2.0, 1.0, 1.0, 1.0], f"撤销一步：两处一起回去（{gaps}）")

        print("ripple=false、start、裁剪")
        before = starts(name)
        api("timing", name=name, items=[{"sid": "s3", "gap": 0.2}], ripple=False)
        st = starts(name)
        check(st["s4"] == before["s4"] and st["s3"] < before["s3"], "ripple=false：只移这一句，后面的不动")
        api("timing", name=name, items=[{"sid": "s1", "start": 1.0}])
        st = starts(name)
        check(abs(st["s1"] - 1.0) < 1e-6 and abs(st["s5"] - before["s5"] - 1.0) < 1e-3, "start：第一句改到 1 s，后面整体后移 1 s")
        S._OPEN.clear()
        sc = S.open_script(name)
        sc.commit("裁剪", [(["sentences", "s1", "trim"], {"in": 0.0, "out": 0.8})])   # s1 在 0.8 s 截断：说完的时刻提前到 0.8 s
        gaps = {x["sid"]: x["gap"] for x in api("timing", name=name, items=[], preview=True)["rows"]}
        api("timing", name=name, items=[{"sid": "s2", "gap": 1.0}])
        gaps2 = {x["sid"]: x["gap"] for x in api("timing", name=name, items=[], preview=True)["rows"]}
        check(abs(gaps["s2"] - gaps2["s2"]) > 0.3 and abs(gaps2["s2"] - 1.0) < 0.06, f"停顿按裁剪后的结尾算（裁剪后 {gaps['s2']:.2f} → 改成 {gaps2['s2']:.2f} s）")

        print("出错时整批不写入")
        before = starts(name)

        def err(**kw) -> str:
            try:
                api("timing", name=name, **kw)
                return ""
            except S.ScriptError as e:
                return str(e)
        e = err(items=[{"sid": "s2", "gap": 1.0}, {"sid": "s1", "start": -5}])
        check(e != "" and starts(name) == before, f"有一项不合法：整批不写入（{e[:40]}）")
        e = err(items=[{"sid": "s2", "gap": 1.0}, {"sid": "s2", "gap": 2.0}])
        check("不止一次" in e, "同一句写两次：报错")
        e = err(items=[{"sid": "s2", "gap": 1.0, "start": 3}])
        check("写一个" in e, "gap 和 start 都写：报错")
        e = err(items=[{"sid": "s1", "gap": -30}])
        check("小于 0" in e and starts(name) == before, "第一句会被移到 0 之前：报错，不写入")

        print("网页开着时（编辑权在网页）")
        U.ss._claim(name, "page-test")   # 模拟网页正开着这个剧本
        try:
            r = U._script_call({"action": "timing", "name": name, "client": "agent:test:1", "items": [], "preview": True})
            check(r.get("preview") and len(r.get("rows") or []) == 5, "Agent 预览停顿：不需要编辑权，照常列出")
        except Exception as e:  # noqa: BLE001
            check(False, f"Agent 预览停顿：被挡住了（{e}）")
        r = U._script_call({"action": "timing", "name": name, "client": "agent:test:1", "items": [{"sid": "s2", "gap": 1.5}]})
        check(bool(r.get("g")), "Agent 写入停顿：照常接过编辑权再改")
        U.ah.end("测试结束", who="agent:test:1")   # 这一轮结束，编辑权还给网页

        print("和检查、导入同一个口径")
        api("timing", name=name, items=[{"sid": "s3", "gap": -0.5}])
        S._OPEN.clear()
        ws = U.ss.checks(S.open_script(name))
        check(any("s3" in w or "T3" in w for w in ws if "重叠" in w), f"停顿设成负数：read_script 的检查报重叠（{[w for w in ws if '重叠' in w]}）")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print()
    if FAIL:
        print(f"有 {len(FAIL)} 项没通过：{FAIL}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
