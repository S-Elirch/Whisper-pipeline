#!/usr/bin/env python3
r"""
tests/comp_test.py — 对比与拼接页的拼接和参考录音、Agent 的句序：

  拼接
  - 从主音频和备选里各取一段，按顺序原样首尾相接；每段两端 10 ms 淡入淡出；接缝可另加停顿；每段可带增益
  - 结果写成 media/<剧本名>/<名字>_wpseq1.wav、_wpseq2…，不覆盖；加成这一句的备选，历史里一步
  - 撤销只从剧本里移除，文件留在磁盘上
  - 段太短、停顿超范围、增益超范围、没有段、项目外的文件（网页） → 报错，不写文件
  - comp_info：波形包络 + 短句块
  参考录音
  - 判别对比没有默认参考；upload_ref 存到 data/ref/<名字>/，不覆盖，ref_dirs 列出来
  句序
  - order：按开始时间排的句子（网页上的「第 N 句」）

不启动后台，剧本、音频和参考都在 out/_comp_test 里（结束后删掉）。
  uv run python tests\comp_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import random
import shutil
import struct
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import script as S  # noqa: E402
from engine import space_chain as sc  # noqa: E402
import ui_server as U  # noqa: E402  （只导入，不启动后台）

TMP = ROOT / "out" / "_comp_test"
FAIL: list[str] = []
SR = 16000


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def wav(p: Path, seed: int, lead: float = 0.3, body: float = 1.0, tail: float = 0.3, amp: int = 8000) -> Path:
    rnd = random.Random(seed)
    n0, n1, n2 = int(SR * lead), int(SR * body), int(SR * tail)
    fr = b"\0\0" * n0 + b"".join(struct.pack("<h", int(amp * (rnd.random() * 2 - 1))) for _ in range(n1)) + b"\0\0" * n2
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(fr)
    return p


def api(action: str, client: str = "agent:test:1", **kw) -> dict:
    return U.ss.handle(action, {"client": client, **kw})


def err(action: str, client: str = "agent:test:1", **kw) -> str:
    try:
        api(action, client=client, **kw)
    except S.ScriptError as e:
        return str(e)
    return ""


def sent(name: str, sid: str) -> dict:
    S._OPEN.clear()
    return S.open_script(name).sentences[sid]


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    S.SCRIPTS_DIR = TMP / "scripts"
    S._OPEN.clear()
    U.UPLOAD_DIR = TMP / "media"
    U.REF_DIR = TMP / "ref"
    try:
        main_f = wav(TMP / "media" / "拼接" / "L1_1.wav", 1)
        alt_f = wav(TMP / "media" / "拼接" / "L1_2.wav", 2, amp=16000)
        f2 = wav(TMP / "media" / "拼接" / "L2_1.wav", 3)
        out = api("create", title="拼接", defaults={"bank": "field_x"})
        name = out["name"]
        scr = S.open_script(name)
        scr.commit("测试：放音频", [
            (["sentences", "s1"], {"id": "s1", "file": U.rel(main_f), "fp": S.fingerprint(main_f), "alts": [U.rel(alt_f)], "text": "",
                                   "match": "L1", "start": 3.0}),
            (["sentences", "s2"], {"id": "s2", "file": U.rel(f2), "fp": S.fingerprint(f2), "alts": [], "text": "",
                                   "match": "L2", "start": 0.0})])

        print("句序")
        o = api("order", name=name)["order"]
        check([x["sid"] for x in o] == ["s2", "s1"], f"order 按开始时间：网页上的第 1 句是 s2（{o}）")

        print("拼接")
        info = U.comp_info(main_f)
        check(abs(info["dur"] - 1.6) < 0.01 and len(info["env"]) > 100, f"comp_info：时长和包络（{info['dur']} s，{len(info['env'])} 点）")
        check(len(info["phrases"]) == 1 and 0.25 < info["phrases"][0][0] < 0.35, f"comp_info：短句块（{info['phrases']}）")
        segs = [{"file": U.rel(main_f), "a": 0.0, "b": 0.8}, {"file": U.rel(alt_f), "a": 0.8, "b": 1.6, "gain_db": -6}]
        r = api("comp", name=name, sid="s1", segs=segs, gaps=[0.25])
        p1 = TMP / "media" / "拼接" / "L1_wpseq1.wav"
        check(r["name"] == "L1_wpseq1.wav" and p1.is_file(), f"生成 L1_wpseq1.wav（{r.get('name')}）")
        y, sr = sc.read(p1)
        check(sr == SR and abs(len(y) / sr - (0.8 + 0.25 + 0.8)) < 0.002, f"长度 = 两段 + 0.25 s 停顿（{len(y) / sr:.3f} s）")
        check(abs(y[0, 0]) < 1e-6, "开头淡入（第一个采样为 0）")
        gap = y[int(0.82 * SR):int(1.03 * SR), 0]
        check(float(np.max(np.abs(gap))) < 1e-6, "接缝处加的停顿是静音")
        seg2 = y[int(1.2 * SR):int(1.5 * SR), 0]
        ref2 = sc.read(alt_f)[0][int(1.0 * SR) - int(0.05 * SR):int(1.3 * SR) - int(0.05 * SR), 0]
        rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
        check(abs(20 * np.log10(rms(seg2) / rms(ref2)) + 6) < 1.0, f"第二段 −6 dB（{20 * np.log10(rms(seg2) / rms(ref2)):+.1f} dB）")
        s1 = sent(name, "s1")
        check(s1["alts"] == [U.rel(alt_f), U.rel(p1)] and s1["file"] == U.rel(main_f), "加成这一句的备选，主音频不变")
        r2 = api("comp", name=name, sid="s1", segs=[{"file": U.rel(p1), "a": 0.0, "b": 1.0}])
        check(r2["name"] == "L1_wpseq2.wav" and p1.is_file(), "再拼一次（用上一次的结果作来源）：_wpseq2，不覆盖 _wpseq1")
        api("undo", name=name)
        s1 = sent(name, "s1")
        check(U.rel(TMP / "media" / "拼接" / "L1_wpseq2.wav") not in s1["alts"] and (TMP / "media" / "拼接" / "L1_wpseq2.wav").is_file(),
              "撤销：只从备选里移除，文件留着")
        before = sorted(x.name for x in (TMP / "media" / "拼接").iterdir())
        check("太短" in err("comp", name=name, sid="s1", segs=[{"file": U.rel(main_f), "a": 0.5, "b": 0.51}]), "段太短：报错")
        check("0–10 s" in err("comp", name=name, sid="s1", segs=segs, gaps=[11]), "停顿超范围：报错")
        check("±24" in err("comp", name=name, sid="s1", segs=[{"file": U.rel(main_f), "a": 0, "b": 1, "gain_db": 30}]), "增益超范围：报错")
        check("还没有加入" in err("comp", name=name, sid="s1", segs=[]), "没有段：报错")
        outside = str(Path(TMP.anchor) / "elsewhere" / "x.wav")
        U.ss.CLAIMS.clear()   # 让网页拿到编辑权，只测路径检查
        check("拷进项目" in err("comp", client="web:t", name=name, sid="s1", segs=[{"file": outside, "a": 0, "b": 1}]), "网页：项目外的文件要先拷进项目")
        check(sorted(x.name for x in (TMP / "media" / "拼接").iterdir()) == before, "报错时不写文件")
        U.ss.CLAIMS.clear()
        loud = api("comp", name=name, sid="s1", segs=[{"file": U.rel(alt_f), "a": 0.3, "b": 1.3, "gain_db": 12}])
        y3, _ = sc.read(TMP / "media" / "拼接" / loud["name"])
        check(loud["lowered_db"] > 0 and float(np.max(np.abs(y3))) <= 1.0, f"增益后削波：整条压低（{loud['lowered_db']} dB）")

        print("只生成文件（轨道不是从某一句进来的）")
        U.ss.CLAIMS.clear()
        r = U.ss.comp_file([{"file": U.rel(f2), "a": 0.2, "b": 1.4}], [])
        pf = TMP / "media" / "uploads" / "L2_wpseq1.wav"
        check(r["name"] == "L2_wpseq1.wav" and pf.is_file(), f"写到 media/uploads/<第一段的名字>_wpseq1.wav（{r.get('file')}）")
        try:
            U.ss.comp_file([{"file": str(Path(TMP.anchor) / "elsewhere" / "x.wav"), "a": 0, "b": 1}], [])
            check(False, "只生成文件：项目外的文件被拒")
        except S.ScriptError:
            check(True, "只生成文件：项目外的文件被拒")

        print("设为主版并加星")
        S._OPEN.clear()
        n0 = len(S.open_script(name).groups)
        U.ss.render_for = lambda scr, sid, rec: {"key": "k-" + str(rec["input"]["path"]), "seconds": 0.1, "rendered": True}   # 不真的渲染
        r = api("main_star", name=name, sid="s1", file=U.rel(alt_f))
        s1 = sent(name, "s1")
        check(s1["file"] == U.rel(alt_f) and U.rel(main_f) in s1["alts"] and s1["selected"] == r["n"] and r["made"], f"备选变主版、原主版进备选、新生成一版并加星（v{r['n']}）")
        S._OPEN.clear()
        groups = S.open_script(name).groups
        check(len(groups) == n0 + 1, f"换音频和加星是历史里一步（{n0} → {len(groups)} 步）")
        r2 = api("main_star", name=name, sid="s1", file=U.rel(alt_f))
        check(not r2["made"] and r2["n"] == r["n"], "已有这条音频的版本：直接加星，不再生成")
        check("不是这一句" in err("main_star", name=name, sid="s1", file=U.rel(f2)), "不是这一句的音频：报错")
        print("参考录音")
        check(all(v == "" for v in U.DEFAULT_REFS.values()), "判别对比没有默认参考")
        body = main_f.read_bytes()
        a = U.upload_ref("我的 气声", "x.wav", body)
        b = U.upload_ref("我的 气声", "x.wav", body)
        check(a["dir"].endswith("我的_气声") and a["path"].endswith("x.wav") and b["path"].endswith("x_2.wav"), f"存到 data/ref/<名字>/，同名不覆盖（{a['path']}、{b['path']}）")
        check(any(d.endswith("我的_气声") for d in U.ref_dirs()), "参考下拉框列出这一组")
        (U.REF_DIR / "空的").mkdir(parents=True, exist_ok=True)
        check(not any(d.endswith("空的") for d in U.ref_dirs()), "没有音频的文件夹不列出")
    finally:
        S._OPEN.clear()
        shutil.rmtree(TMP, ignore_errors=True)
    print("全部通过" if not FAIL else f"有 {len(FAIL)} 项没通过：{FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
