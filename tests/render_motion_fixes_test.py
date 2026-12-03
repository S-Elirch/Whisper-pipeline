#!/usr/bin/env python3
r"""
tests/render_motion_fixes_test.py — 12-02 核查第五 / 六 / 七部分修好之后的回归检查（不启动后台）：

  - R1 短于约 0.17 秒的音频能渲染（以前 soften 的卷积长度不对，单句底噪的淡入淡出也会对不上）
  - R6 几乎没有声音的输入不做统一响度；含 NaN 的输入直接报错，不写缓存
  - R7 路径里有的关键帧带距离、有的不带：没写的沿用上一帧
  - M1 词表的「快」不比「正常」慢
  - M2「耳间来回」按 经前方 / 经后方 走，起点在身后也会动
  - M5 词表里的数字有范围检查，拒绝 true / false
  - M7 坏的时间写法报中文错误；schema 和编译器对「40%+1」一致
  - A2 data\room_ir 下的房间尾声不出现在文件栏

  uv run python tests\render_motion_fixes_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import motion as mo  # noqa: E402
from engine import space_chain as sc  # noqa: E402
from engine import spatial as sp  # noqa: E402
from engine import vocab as V  # noqa: E402

TMP = ROOT / "out" / "_render_motion_fix_test"
FIELD = ROOT / "data" / "hrir" / "field_ku100_nf_3d_ext2"
FAIL: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def write(name: str, x: np.ndarray, sr: int = 48000, float32: bool = False) -> Path:
    p = TMP / "in" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if float32:   # 32 bit 浮点 WAV：sc.write 有 soundfile 时写 24 bit 整数，存不下 NaN
        from scipy.io import wavfile
        wavfile.write(str(p), sr, x.astype(np.float32))
    else:
        sc.write(p, x.astype(np.float32), sr)
    return p


def render(p: Path, *extra: str) -> tuple[int, str]:
    out = TMP / "out"
    try:
        rc = sc.main(["apply", str(p), "--field", str(FIELD), "-o", str(out), *extra])
        return rc or 0, str(out / f"{p.stem}_sp.wav")
    except Exception as e:   # noqa: BLE001
        return 1, f"{type(e).__name__}: {e}"


def rms_db(f: str) -> float:
    y, _ = sc.read(f)
    return float(10 * np.log10(np.mean(np.asarray(y, float) ** 2) + 1e-30))


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    rng = np.random.default_rng(7)
    sr = 48000
    try:
        print("R1 很短的音频")
        for d in (0.003, 0.02, 0.05, 0.1, 0.15, 0.19):
            p = write(f"short_{int(d * 1000)}ms.wav", 0.1 * rng.standard_normal(int(d * sr)))
            rc, msg = render(p, "--dist", "0.25", "--az", "90", "--level-db", "-20")
            check(rc == 0 and Path(msg).is_file(), f"{d * 1000:g} ms 能渲染（{msg if rc else 'ok'}）")
        y, n_on = sc.soften(0.1 * rng.standard_normal(int(0.05 * sr)), sr, 10, 50)
        check(len(y) == int(0.05 * sr), "soften 输出长度和输入一样")

        print("R6 几乎没有声音 / NaN")
        p = write("quiet.wav", 1e-5 * rng.standard_normal(sr))
        rc, f = render(p, "--dist", "0.25", "--az", "90", "--level-db", "-20")
        check(rc == 0 and rms_db(f) < -80, f"−100 dBFS 的输入没有被放大（输出 {rms_db(f):.1f} dBFS）" if rc == 0 else f"渲染失败：{f}")
        p = write("normal.wav", 0.1 * rng.standard_normal(sr))
        rc, f = render(p, "--dist", "0.25", "--az", "90", "--level-db", "-20")
        check(rc == 0 and rms_db(f) > -40, "正常音量照常统一响度")
        x = 0.1 * rng.standard_normal(sr)
        x[100] = np.nan
        p_nan = write("nan.wav", x, float32=True)
        xin, _ = sc.read(p_nan)
        check(bool(np.isnan(xin).any()), "测试输入里确实有 NaN（32 bit 浮点 WAV）")
        rc, msg = render(p_nan, "--dist", "0.25")
        check(rc != 0 and "无效的采样值" in msg, f"含 NaN 报中文错误（{msg[:60]}）")

        print("R7 关键帧有的带距离、有的不带")
        P = sp.Path3({"keys": [{"t": 0, "az": 0, "dist": 0.5}, {"t": 1, "az": 90, "dist": None}, {"t": 2, "az": 0, "dist": 1.0}]})
        check([k["dist"] for k in P.keys] == [0.5, 0.5, 1.0], "没写的沿用上一帧")
        P = sp.Path3({"keys": [{"t": 0, "az": 0}, {"t": 1, "az": 90, "dist": 0.6}]})
        check([k["dist"] for k in P.keys] == [0.6, 0.6], "开头没写的用第一个写了的")
        P = sp.Path3({"keys": [{"t": 0, "az": 0}, {"t": 1, "az": 90}]})
        check([k["dist"] for k in P.keys] == [None, None], "都没写时照旧（用库的参考距离）")
        rc, msg = render(p, "--path", json.dumps({"keys": [{"t": 0, "az": 0, "dist": 0.5}, {"t": 1, "az": 90, "dist": None}]}))
        check(rc == 0, f"混写距离的路径能渲染（{msg if rc else 'ok'}）")

        print("M1 快慢")
        for dur in (1.5, 2.0, 2.5, 3.0, 4.0, 8.0):
            for mult in (1, 2):
                t = [V._one_way(s, dur, mult * V.FAST_SEC) for s in ("慢", "正常", "快")]
                check(t[0] > t[1] > t[2], f"句长 {dur} s、{'靠近再离开' if mult == 2 else '走到'}：慢 > 正常 > 快（{[round(v * dur / 100, 2) for v in t]} s）")
        check(abs(V._one_way("快", 6.0, 2 * V.FAST_SEC) * 6.0 / 100 - 2.0) < 1e-6, "长句子上「快」仍是固定秒数（6 s 句子靠近再离开 2 s）")

        print("M2 耳间来回")
        info = {"duration": 4.0, "onsets": [], "offsets": []}

        def azs(a0, via):
            b = V.build({"where": a0, "dist": "贴耳", "action": "耳间来回", "via": via, "times": 1}, 4.0)
            path, _ = mo.compile_clip(b["clip"]["keys"], info, "upright", "head", None, None)
            return [k["az"] for k in path["keys"]]

        def passes(seq, through):   # 路线有没有经过某个方位
            return any(min(a, b) <= through + 360 * k <= max(a, b) for a, b in zip(seq, seq[1:]) for k in range(-3, 4))
        for a0 in (90, 45, 135, -120, 30):
            check(passes(azs(a0, "前方"), 0) and not passes(azs(a0, "前方"), 180), f"起点 {a0}° 经前方：走前面")
            check(passes(azs(a0, "后方"), 180) and not passes(azs(a0, "后方"), 0), f"起点 {a0}° 经后方：走后面")
        for a0 in (180, 170, -175, 5):
            s = azs(a0, "前方")
            check(max(s) - min(s) > 150, f"起点 {a0}°（太靠正前 / 正后）按右耳，会动（{[round(v) for v in s]}）")

        print("M6 靠近再离开的描述")
        for d, far in (("贴耳", "一臂"), ("近", "近"), ("远", "远")):
            sp_ = V.normalize({"where": "右", "dist": d, "action": "靠近再离开"})
            ks = [k.get("dist") for k in V.build(sp_, 3.0)["clip"]["keys"]]
            check(f"（{far} ⇄ 贴耳" in V.describe(sp_) and ks[0] == V.DISTS[far], f"写「{d}」：描述是「{V.describe(sp_)}」，起点 {ks[0]} m")

        print("M3 给移动的路径加晃动")
        keys = [{"t": 0, "az": 90, "el": 0, "dist": 0.25, "ease": "ease"}, {"t": 2.0, "az": -90, "el": 0, "dist": 0.25, "ease": "hold"},
                {"t": 3.0, "az": -90, "el": 0, "dist": 0.25, "ease": "ease"}, {"t": 5.0, "az": 90, "el": 0, "dist": 0.25, "ease": "ease"}]
        tt = np.linspace(0, 5, 2001)
        ev = lambda ks, q="az": sp.Path3({"time": "sec", "keys": ks}).eval(tt, 5.0)[q]   # noqa: E731
        a0 = ev(keys)
        k0 = mo.add_sway([dict(k) for k in keys], {"deg": 0, "period": 2.5}, {"duration": 5.0}, [])
        check(float(np.abs(ev(k0) - a0).max()) < 1.0, f"幅度 0 的晃动不改路径（最大偏差 {float(np.abs(ev(k0) - a0).max()):.2f}°）")
        k5 = mo.add_sway([dict(k) for k in keys], {"deg": 5, "period": 2.5}, {"duration": 5.0}, [])
        check(float(np.abs(ev(k5) - a0).max()) <= 5.0 + 0.5, f"幅度 5° 的晃动只在原路径两侧 5° 内（{float(np.abs(ev(k5) - a0).max()):.2f}°）")
        check(any(abs(k["t"] - 2.0) < 1e-6 for k in k5) and float(ev(k5)[(tt >= 2.0) & (tt < 3.0)].max()) < -85, "原关键帧保留、停住的那段仍停在左耳附近")
        st = [{"t": 0, "az": 90, "el": 0, "dist": 0.25, "ease": "ease"}]
        ks = mo.add_sway([dict(k) for k in st], {"deg": 6, "period": 2.0}, {"duration": 5.0}, [])
        check([(k["t"], k["az"]) for k in ks] == [(0.0, 90.0), (1.0, 96.0), (2.0, 84.0), (3.0, 96.0), (4.0, 84.0), (5.0, 90.0)],
              "静止的路径加晃动：结果和以前一样")

        print("M5 词表数字范围")
        for k, v in (("dist", 100), ("dist", 0), ("dist", -1), ("height", 200), ("where", True), ("dist", float("nan")), ("where", float("nan"))):
            try:
                V.normalize({k: v})
                check(False, f"{k}: {v!r} 被拒绝")
            except V.VocabError as e:
                check(True, f"{k}: {v!r} 被拒绝（{str(e)[:30]}）")
        check(V.normalize({"dist": 0.4, "height": 30, "where": 45})["dist"] == 0.4, "范围内的数字照常")

        print("M7 时间写法")
        inf2 = {"duration": 4.0, "phrases": [(0.5, 1.0), (1.5, 3.0)]}
        for at in ("1.2.3%", "40%+1", "onset:2+1.2.3", float("nan")):
            try:
                mo.resolve_time(at, inf2, [])
                check(False, f"{at!r} 报错")
            except mo.MotionError:
                check(True, f"{at!r} 报中文错误（MotionError）")
            t, e = mo._time_strict(at, inf2)
            check(t is None and bool(e), f"严格校验也拒绝 {at!r}")
        pat = re.compile(mo.schema()["properties"]["keys"]["items"]["properties"]["at"]["oneOf"][1]["pattern"])
        if True:
            check(all(pat.fullmatch(s) for s in ("40%", "start", "onset:2-0.3", "end+1")) and not pat.fullmatch("40%+1"),
                  "schema 和编译器一致：认 40%、onset:2-0.3，不认 40%+1")

        print("A2 文件栏")
        import ui_server as U   # noqa: E402  （只导入，不启动后台）
        ri = ROOT / "data" / "room_ir"
        if any(ri.glob("*.wav")):
            check(not any(x["path"].replace("\\", "/").startswith("data/room_ir/") for x in U.tree()), "房间尾声不在文件栏里")
        else:
            print("  （data\\room_ir 下没有 wav，跳过）")
        old = dict(U.SETTINGS)
        try:
            U.SETTINGS = {**old, "extra_scan_dirs": []}
            check(U.scan_dirs() == ["media", "exports", "out", "data"], "代码里只有通用的扫描文件夹（另加的写在本机设置里）")
            U.SETTINGS = {**old, "extra_scan_dirs": ["my_extra_audio"]}
            check(U.scan_dirs()[-1] == "my_extra_audio", "本机设置里另加的文件夹会被扫描")
        finally:
            U.SETTINGS = old
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("全部通过" if not FAIL else f"{len(FAIL)} 项没通过：" + "；".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
