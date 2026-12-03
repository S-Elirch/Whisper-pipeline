#!/usr/bin/env python3
r"""
tests/review_fixes_test.py — 12-02 第二次核查报的问题（N1–N10 和 #06 #12）修好之后的回归检查：

  - 句子的名字：后台去掉 < > " 和控制字符（N1）
  - 路径：UNC、项目外的绝对路径在解析前就拒绝；HRTF 库名只认简单名字；跨站 GET 被拒（N2）
  - 对不存在的句子改字段（取消加星等）报错、不写日志；已经坏掉的剧本照样能打开（N3）
  - Agent 输出里的「第 N 句」不改台词、文件名、JSON、「」里的 sN（N6）
  - 上传的文件名去掉冒号等 Windows 不允许的字符（N7）
  - 时间表 CSV 里以 = + - @ 开头的单元格前面加 '（N10）
  - 版本记录读坏的剧本，缓存清理不碰它的文件夹（#06）

不启动后台，文件都在 out/_review_fix_test 里（结束后删掉）。
  uv run python tests\review_fixes_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import script as S  # noqa: E402
import ui_server as U  # noqa: E402  （只导入，不启动后台）
import wp_mcp as W  # noqa: E402

TMP = ROOT / "out" / "_review_fix_test"
FAIL: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def raises(fn, *a) -> str:
    try:
        fn(*a)
    except Exception as e:   # noqa: BLE001
        return str(e) or type(e).__name__
    return ""


def _exc(fn, *a):
    try:
        fn(*a)
    except (Exception, SystemExit) as e:   # noqa: BLE001  命令行的检查以 SystemExit 报错
        return e
    return None


def api(action: str, **kw) -> dict:
    return U.ss.handle(action, {"client": "agent:test:1", **kw})


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    S.SCRIPTS_DIR = TMP / "scripts"
    S._OPEN.clear()
    try:
        print("N1 句子的名字")
        check(S.clean_match("<img src=x onerror=alert(1)>") == "img src=x onerror=alert(1)", "去掉 < >")
        check(S.clean_match('a"b\x07c') == "abc", "去掉双引号和控制字符")
        check(S.clean_match("rock&roll's") == "rock&roll's", "文件名里合法的 & ' 留着")
        check(S.clean_match("   ") is None and S.clean_match("x" * 99, 40) == "x" * 40, "空的是 None；限长")
        name = api("create", title="核查回归")["name"]
        api("add_slots", name=name, lines=[{"text": "一", "match": "<b>A1</b>"}])
        scr = S.open_script(name)
        check([x.get("match") for x in scr.ordered()] == ["bA1/b"], f"add_slots 存进去的名字已清理（{[x.get('match') for x in scr.ordered()]}）")

        print("EQ 默认 = 柔和（12-02）")
        dq = (scr.state.get("defaults") or {}).get("eq") or []
        check([(b["type"], b["f"], b["g"]) for b in dq] == [(b["type"], b["f"], b["g"]) for b in S.EQ_SOFT], "新剧本的默认 EQ 是柔和")
        html = (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        m = re.search(r"soft: \[(.*?)\],\n", html, re.S)
        js = [(t, float(f), float(g)) for t, f, g in re.findall(r"type:'(\w+)',f:([\d.]+),g:(-?[\d.]+)", m.group(1))] if m else []
        check(js == [(b["type"], float(b["f"]), float(b["g"])) for b in S.EQ_SOFT], "script.py 的 EQ_SOFT 和网页的柔和预设一致")
        m2 = re.search(r"clear: \[(.*?)\],\n\}", html, re.S)
        cl = re.findall(r"type:'(\w+)',f:([\d.]+),g:(-?[\d.]+)", m2.group(1)) if m2 else []
        check(cl == [("highpass", "90", "0"), ("bell", "300", "-1"), ("bell", "5000", "2"), ("highshelf", "10000", "2.5")],
              f"清晰 = 12-02 选的 C（300 Hz −1、5 kHz +2）（{cl}）")
        print("引导模板的变体")
        err = raises(U.ss._template_init, "heikan57_guide", "start")   # 网页「开始引导」用的就是 start 变体（data/guide/heikan57_guide/start.json）
        check(err == "", f"引导模板的 start 变体能用（{err or '有'}）")
        if not err:
            p3 = U.ss._template_init("heikan57_guide", "start")["sentences"]["s3"]["ov"]["pos"]
            check(abs(p3["dist"] - 0.9) < 1e-9, f"start 变体把 G03 设回一臂（{p3['dist']}）")
        check(raises(U.ss._template_init, "heikan57_guide", "nope") != "", "不存在的变体报错")
        dq[0]["g"] = 99
        check(S.DEFAULTS["eq"][0]["g"] == 0, "改剧本里的 EQ 不会改到 DEFAULTS")

        print("N2 路径和跨站请求")
        bads = ["//evil.example/share/a.wav", "\\\\evil\\share\\a.wav", "/etc/passwd"]
        if sys.platform == "win32":   # Linux 上 C:\… 只是一个奇怪的相对文件名
            bads.append("C:\\Windows\\win.ini")
        for bad in bads:
            check("不在项目" in raises(U.safe, bad), f"safe 拒绝 {bad}")
        check(U.safe("ui/index.html") == (U.ROOT / "ui" / "index.html").resolve(), "项目里的相对路径照常")
        check(U.safe(str(U.ROOT / "ui" / "index.html")) == (U.ROOT / "ui" / "index.html").resolve(), "项目里的绝对路径照常")
        check("不在项目" in raises(U.safe, "../x"), "safe 拒绝 ..")
        for bad in ("../ref", "//evil/x", ".x", "a/b"):
            check("没有这个 HRTF 库" in raises(U.field_of, bad), f"field_of 拒绝 {bad}")

        def origin_ok(**hd):
            fake = SimpleNamespace(server=SimpleNamespace(server_address=("127.0.0.1", 8765)),
                                   headers={"Host": "127.0.0.1:8765", **hd})
            return U.H._origin_ok(fake)
        check(origin_ok(), "不带 Origin、不带 Sec-Fetch-Site（MCP、脚本）放行")
        check(origin_ok(**{"Sec-Fetch-Site": "same-origin"}), "本页面自己的请求放行")
        check(origin_ok(**{"Sec-Fetch-Site": "none"}), "地址栏直接打开放行")
        check(not origin_ok(**{"Sec-Fetch-Site": "cross-site"}), "别的网站的 <img> 请求被拒")
        check(not origin_ok(**{"Sec-Fetch-Site": "same-site"}), "同站不同端口被拒")

        print("N3 不存在的句子")
        n_before = len(scr.groups)
        e = raises(lambda: api("star", name=name, sid="s99", n=None))
        S._OPEN.clear()
        scr = S.open_script(name)
        check("没有这一句" in e and len(scr.groups) == n_before and "s99" not in scr.sentences, f"取消加星报错、不写日志（{e}）")
        e = raises(lambda: scr.commit("测试", [(["sentences", "s98", "gain_db"], 3.0)]))
        check("没有这一句" in e, "commit 拒绝改不存在的句子的字段")
        sid = scr.ordered()[0]["id"]
        r = scr.commit("测试：同一步里新建再改", [(["sentences", "s50"], {"id": "s50", "start": 9.0}), (["sentences", "s50", "gain_db"], 2.0)])
        check(bool(r) and scr.sentences["s50"]["gain_db"] == 2.0, "同一步里新建的句子可以接着改字段")
        # 模拟旧版留下的坏日志：一条只有 selected 的句子
        scr._append("edit", "旧版取消加星", [{"p": ["sentences", "s97", "selected"]}])
        S._OPEN.clear()
        scr = S.open_script(name)
        check("s97" not in scr.sentences and [x["id"] for x in scr.ordered()][:1] == [sid], "坏掉的剧本照样能打开（没有 id 的条目略过）")
        check(bool(api("view", name=name)), "view 不报错")

        print("N6 Agent 输出的句子序号")
        order = ["s1", "s3", "s2"]
        t = "\n".join([W._fmt_sent({"sid": "s1", "file": "x/s1 (2).wav", "line": "把 s3 念慢一点"}),
                       "词表：" + json.dumps({"presets": ["s3 绕圈"], "v": "s1"}, ensure_ascii=False),
                       "- s3（A1）：a → b", "检查：s2 太赶", W._notes({"user_notes": ["改 s2"]})])
        o = W._label(t, order)
        check(o.startswith("第 1 句（s1） [s1 (2).wav"), "句首的 s1 加序号，文件名不动")
        check("台词：把 s3 念慢一点" in o, "台词不动")
        check('"s3 绕圈"' in o and '"v": "s1"' in o, "JSON 里的值不动")
        check("- 第 2 句（s3，A1）" in o and "第 3 句（s2） 太赶" in o, "普通文字里的照常加序号、并进匹配名")
        check("- 改 s2" in o and W._RAW_A not in o and W._RAW_B not in o, "留言不动，标记都去掉了")

        print("N7 上传的文件名")
        check(U._clean_fname("a.wav:b.wav") == "a.wav_b.wav", "冒号换掉（NTFS 备用数据流）")
        check(U._clean_fname('x*?"<>|.wav') == "x______.wav", "* ? \" < > | 换掉")
        check(U._clean_fname("my take 2.wav") == "my take 2.wav", "空格留着")

        print("N10 时间表 CSV")
        src = (ROOT / "ui" / "script_service.py").read_text(encoding="utf-8")
        check("cell(s.get(\"text\") or \"\")" in src, "台词单元格经过 cell()")

        print("#06 版本记录读坏的剧本")
        scr = S.open_script(name)
        vf = scr.vfile(sid)
        vf.parent.mkdir(parents=True, exist_ok=True)
        vf.write_text("{坏的", encoding="utf-8")
        un = U.ss._unsure_dirs()
        cd = (S.SCRIPTS_DIR / name / "cache").resolve()
        check(cd in un, "读坏的剧本的缓存文件夹不参与清理")
        check(U.ss._in_dirs(cd / "ab" / "x.wav", un) and not U.ss._in_dirs(TMP / "other.wav", un), "_in_dirs 判断子文件")
        vf.unlink()

        print("B03 在用的文件以日志为准；有剧本读不了时不动文件")
        mat = U.ROOT / "out" / "_review_b03_test" / "m.wav"
        mat.parent.mkdir(parents=True, exist_ok=True)
        mat.write_bytes(b"RIFF")
        rel = mat.relative_to(U.ROOT).as_posix()
        scr = S.open_script(name)
        scr.commit("测试：素材", [(["sentences", sid, "file"], rel)])
        (S.SCRIPTS_DIR / name / "script.json").unlink()   # 快照丢了，日志还在
        S._OPEN.clear()
        check(rel in U.ss.used_files(), "快照没了也认得出在用的素材（从日志重建）")
        junk = S.SCRIPTS_DIR / "只有快照"
        junk.mkdir()
        (junk / "script.json").write_text(json.dumps({"sentences": {"s1": {"id": "s1", "file": "out/x.wav"}}}), encoding="utf-8")
        check(isinstance(_exc(U.ss.used_files), U.ss.Unverified), "有剧本读不了：used_files 报错")
        check("out/x.wav" in U.ss.used_files(strict=False), "不严格时用快照补上")
        check("读不了" in raises(U.delete_file, rel), "有剧本读不了时，删文件整批不动")
        shutil.rmtree(junk)
        check("正被剧本用着" in raises(U.delete_file, rel), "在用的素材删不了")

        print("B04 缓存清理")
        old_loose = U.ss.LOOSE_CACHE
        U.ss.LOOSE_CACHE = TMP / "preview"
        try:
            cc = U.ss._cache_dir(None)
            cc.mkdir(parents=True)
            (cc / "k1.wav").write_bytes(b"RIFF")
            bad = U.ss.LOOSE_CACHE / "某个源文件"
            bad.mkdir()
            (bad / "versions.json").write_text("{坏的", encoding="utf-8")
            r = U.ss._clear_cache(True)
            check(r["files"] == 0 and r["unsure"] >= 1, f"试听版本记录读坏时，共用缓存一个都不删（{r['files']} 个）")
            (bad / "versions.json").write_text("[]", encoding="utf-8")
            r = U.ss._clear_cache(True)
            check(r["files"] == 1, f"记录正常时照常清理（{r['files']} 个）")
            scr = S.open_script(name)
            scr.commit("测试：拿缓存 WAV 当素材", [(["sentences", sid, "file"], str(cc / "k1.wav"))])
            act = U.ss._active_paths()
            check((cc / "k1.wav").resolve() in act, "缓存 WAV 被当成素材时认得出")
            r = U.ss._clear_cache(True)
            check(r["files"] == 0, f"被当成素材的缓存 WAV 不删（{r['files']} 个）")
        finally:
            U.ss.LOOSE_CACHE = old_loose

        print("B02 命令行不覆盖输入、同批不重名")
        tb = TMP / "b02"
        (tb / "a").mkdir(parents=True)
        (tb / "b").mkdir()
        xa, xb = tb / "a" / "x.wav", tb / "b" / "x.wav"
        xa.write_bytes(b"RIFF")
        xb.write_bytes(b"RIFF")
        e = _exc(U.sc.check_outputs, [xa, xb], [tb / "o" / "x_sp.wav", tb / "o" / "x_sp.wav"], [xa, xb])
        check(isinstance(e, SystemExit) and "都会写成" in str(e), "两个同名输入写到同一个输出：拒绝")
        e = _exc(U.sc.check_outputs, [xa], [xa])
        check(isinstance(e, SystemExit) and "不能被覆盖" in str(e), "输出就是输入：拒绝")
        check(_exc(U.sc.check_outputs, [xa], [tb / "o" / "x_sp.wav"]) is None, "正常情况照常")

        print("20261202e 日志空了、快照还在")
        e2 = S.create_script("空日志测试").dir.name
        scr2 = S.open_script(e2)
        sid2 = "s1"
        cwav = S.SCRIPTS_DIR / e2 / "cache" / "k9.wav"
        cwav.parent.mkdir(parents=True, exist_ok=True)
        cwav.write_bytes(b"RIFF")
        scr2.commit("测试：素材", [(["sentences", sid2], {"id": sid2, "start": 0.0, "file": str(cwav)})])
        (S.SCRIPTS_DIR / e2 / "log.jsonl").write_bytes(b"")   # 日志变成 0 字节，快照完好
        S._OPEN.clear()
        check("日志是空的" in raises(S.open_script, e2), "日志空了、快照有内容：不打开（不会拿空状态覆盖快照）")
        check(isinstance(_exc(U.ss.used_files), U.ss.Unverified), "used_files 严格模式报错，不是悄悄少一个文件")
        check(str(cwav) in U.ss.used_files(strict=False), "不严格时从快照补上这个素材")
        check((S.SCRIPTS_DIR / e2 / "cache").resolve() in U.ss._unsure_dirs(), "它的缓存文件夹不参与清理")
        check(cwav.resolve() in U.ss._active_paths() and U.ss._in_dirs(cwav, U.ss._unsure_dirs()), "清理时这个素材 WAV 既算在用、所在文件夹也受保护")
        shutil.rmtree(S.SCRIPTS_DIR / e2)
        S._OPEN.clear()

        print("20261202e 命令行：辅助输入和认不出的旧文件")
        tone = tb / "tone.wav"
        tone.write_bytes(b"RIFF")
        e = _exc(U.sc.check_outputs, [xa, tone], [tone], [xa], None, True)
        check(isinstance(e, SystemExit) and "不能被覆盖" in str(e), "底噪这类辅助输入：加了 --overwrite 也不覆盖")
        old = tb / "o" / "x_sp.wav"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_bytes(b"RIFF")
        e = _exc(U.sc.check_outputs, [xa], [old], [xa], lambda o, i: False)
        check(isinstance(e, SystemExit) and "已经存在" in str(e), "已有的同名文件认不出是上次的结果：停下")
        check(_exc(U.sc.check_outputs, [xa], [old], [xa], lambda o, i: True) is None, "认得出是上次的结果：照常覆盖")
        check(_exc(U.sc.check_outputs, [xa], [old], [xa], lambda o, i: False, True) is None, "加 --overwrite：照常覆盖")

        print("音频核查 P1/P2")
        import numpy as np
        from scipy.io import wavfile
        # P1-2 底噪素材太短
        for L in (1, 2, 4800, 14400, 14401):
            y = U.sc.loop_bed(np.ones((L, 1)) * 0.1, 48000, 48000)
            check(y.shape == (48000, 2) and np.isfinite(y).all(), f"底噪素材 {L} 帧也能循环到 1 秒")
        check("空的" in raises(U.sc.loop_bed, np.zeros((0, 1)), 100, 48000), "空的底噪素材：报清楚")
        # P1-1 剧本底噪的实录文件找不到
        check("找不到" in raises(U.ss._bed_raw, {"on": True, "tone": "out/没有这个文件.wav", "native": True, "seed": 1}, 100, 48000),
              "剧本底噪的实录文件找不到：报错，不悄悄换成满幅的合成底噪")
        # P1-6「按文件原电平叠加」已移除：设置里写了 true 也按比语音低多少 dB
        check(U._options_ns({"bed_native": True, "bank": "field_ku100_nf_3d_ext2"})[0].bed_native is False, "句内底噪的原电平开关恒为关")
        check('id="native"' not in (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8"), "网页上没有原电平的勾选框了")

        print("12-03 界面：库说明并入「?」、底噪放进「环境」、去掉备注")
        h = (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        env = h[h.index('data-fold="g_env"'):h.index('data-fold="g_lvl"')]
        check('class="bankinfo help" id="bankInfo"' in h and "<summary>库说明与数据范围" not in h, "库说明只在「?」展开时出现")
        check("scrollbar-gutter:stable" in h, "左右栏预留滚动条位置（悬停说明不抽搐）")
        check('id="sbBed"' in env and h.count('id="sbBed"') == 1, "剧本底噪只在「环境」里")
        check("底噪<select id=\"tone\"" in env and "粉红噪声" in env, "底噪下拉框改名并写明合成底噪是什么")
        check("p:['bed', 'tone']" in h, "整段设置里选的底噪也用于剧本底噪")
        check('id="note"' not in h and "g_note" not in h, "备注去掉了")
        import re as _re
        m = _re.search(r"const JUMP_RED_DB = (\d+(?:\.\d+)?);", h)
        check(m is not None and float(m.group(1)) == U.ss.JUMP_DB, "网页标红的落差和后台导出确认用同一个 18 dB")
        check("'_quiet'" in h and "↓" in h, "落差两句都标：较响「↑」、较轻「↓」")
        check("VOL = s.VOL" in h and "saved:{PATH, VOL," in h and "VIEW ? VIEW.saved.VOL : VOL" in h,
              "播放视图：音量轨道和路径一起切到播放中的那一段，回到编辑时一起回来；处理选项仍取正在编辑的音量点")
        check('"vol": (rec.get("settings") or {}).get("vol") or []' in (U.ROOT / "ui" / "script_service.py").read_text(encoding="utf-8"),
              "整段试听的每段带上这一句实际用的音量点")
        # P1-5 统一响度往上补有上限、门限附近连续
        mb = U.sc.max_boost_db
        check(mb(-71) == 0 and abs(mb(-69) - 3) < 1e-9 and mb(-60) == 30 and mb(-40) == 30, "最多补：−71→0、−69→3、−60 起 30 dB")
        xs = [mb(-75 + i * 0.1) for i in range(300)]
        check(max(abs(b - a) for a, b in zip(xs, xs[1:])) <= 0.31, "门限附近连续（每 0.1 dB 最多变 0.3 dB）")
        # 音量提示（导出前确认用）
        lname = S.create_script("音量提示测试").dir.name
        ls = S.open_script(lname)
        fa = U.ROOT / "out" / "_review_b03_test" / "la.wav"
        fb = U.ROOT / "out" / "_review_b03_test" / "lb.wav"
        for f, amp in ((fa, 0.1), (fb, 0.11)):
            wavfile.write(str(f), 48000, (amp * np.sin(np.arange(4800) / 7)).astype(np.float32))
        ls.commit("测试：两句", [(["sentences", "s1"], {"id": "s1", "start": 0.0, "file": fa.relative_to(U.ROOT).as_posix(), "match": "A1"}),
                              (["sentences", "s2"], {"id": "s2", "start": 1.0, "file": fb.relative_to(U.ROOT).as_posix(), "match": "A2"})])
        cdl = U.ss._cache_dir(ls)
        cdl.mkdir(parents=True, exist_ok=True)
        for sid_, meta in (("s1", {"level": -20.0, "level_short_db": 6.5}), ("s2", {"level": -45.0})):
            rec_ = U.ss.which_recipe(ls, sid_)[0]
            (cdl / f"{S.cache_key(rec_)}.json").write_text(json.dumps(meta), encoding="utf-8")
        lr = U.ss.level_report(ls)
        kinds = sorted(x["kind"] for x in lr["items"])
        check(kinds == ["jump", "short"] and lr["pending"] == 0, f"音量提示：补到上限还差、和上一句差太多（{kinds}）")
        check(any("还差 6.5 dB" in x for x in U.ss.checks(ls)), "给 AI 的检查里也有这条")
        shutil.rmtree(S.SCRIPTS_DIR / lname)
        S._OPEN.clear()
        # P1-7 无效采样值不会写进 WAV、坏底噪报清楚
        nanw = np.zeros((480, 2)); nanw[100, 1] = np.nan
        check("无效的采样值" in raises(U.sc.write, U.ROOT / "out" / "_review_b03_test" / "nan.wav", nanw, 48000)
              and not (U.ROOT / "out" / "_review_b03_test" / "nan.wav").exists(), "带 NaN 的结果不写出")
        bt = U.ROOT / "out" / "_review_b03_test" / "bad_tone.wav"
        tz = np.zeros(4800, np.float32); tz[10] = np.nan
        wavfile.write(str(bt), 48000, tz)
        U.ss._BED.clear()
        check("无效的采样值" in raises(U.ss._bed_raw, {"on": True, "tone": bt.relative_to(U.ROOT).as_posix(), "seed": 1}, 100, 48000),
              "底噪文件里有 NaN：报错并写明文件")
        # P1-3 冻结版本的源文件被同名替换
        pa = U.ROOT / "out" / "_review_b03_test" / "src.wav"
        pa.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(pa), 48000, (0.1 * np.sin(np.arange(4800) / 10)).astype(np.float32))
        rel_a = pa.relative_to(U.ROOT).as_posix()
        rec = {"input": {"path": rel_a, **S.fingerprint(pa)}, "settings": {}}
        wavfile.write(str(pa), 48000, np.zeros(4800, np.float32))   # 同名换成静音
        S._FP.clear()
        check(U.ss.recipe_input(rec, None, strict=True) is None and U.ss.recipe_input(rec, None) is not None,
              "内容换了：严格模式找不到（不拿新内容冒充），一般模式仍报得出是哪个文件")
        check("内容变了" in raises(U.ss.render_a, rec, None), "冻结版本的源文件被替换：重新生成时报错")
        # 12-03 冻结版本用到的 HRTF 库 / 实录底噪后来变了：重建时报错（用户定）
        pb = pa.parent / "src2.wav"
        wavfile.write(str(pb), 48000, (0.1 * np.sin(np.arange(4800) / 7)).astype(np.float32))
        pt = pa.parent / "tone.wav"
        wavfile.write(str(pt), 48000, (0.01 * np.random.default_rng(1).standard_normal(48000)).astype(np.float32))
        stb = {"bank": "field_ku100_nf_3d_ext2", "room_tone": pt.relative_to(U.ROOT).as_posix(), "bed": 50}
        recb = {"input": {"path": pb.relative_to(U.ROOT).as_posix(), **S.fingerprint(pb)}, "settings": stb,
                "bank_fp": U.ss.bank_fp(stb), "aux_fp": U.ss.aux_fp(stb)}
        check(set(recb["aux_fp"]) == {"room_tone"} and U.ss.frozen_mismatch(recb) == [], "配方记下实录底噪的指纹；没变时不报")
        check(S.cache_key(recb) == S.cache_key({k: v for k, v in recb.items() if k != "aux_fp"}), "辅助文件指纹不进缓存 key（现有缓存不失效）")
        wavfile.write(str(pt), 48000, (0.02 * np.random.default_rng(2).standard_normal(48000)).astype(np.float32))
        S._FP.clear()
        check(U.ss.frozen_mismatch(recb) == [f"实录底噪 {stb['room_tone']}"] and U.ss.recipe_state(recb)["aux_changed"],
              "实录底噪换了内容：认得出，版本标「尾声 / 底噪文件已变」")
        check("后来变了" in raises(U.ss.render_a, recb, None), "实录底噪变了：冻结版本重建时报错停下")
        recc = {**recb, "aux_fp": {}, "bank_fp": "0" * 16}
        e = raises(U.ss.render_a, recc, None)
        check("HRTF 库 field_ku100_nf_3d_ext2" in e and "后来变了" in e, "HRTF 库指纹对不上：重建时报错停下")
        recd = {k: v for k, v in recb.items() if k != "aux_fp"}
        recd["bank_fp"] = U.ss.bank_fp(stb)
        check(U.ss.frozen_mismatch(recd) == [], "旧配方没记辅助文件指纹：不查")
        # P2-1 / P2-2 整段固定在 48 kHz 上混
        check("sr = EXPORT_SR" in (U.ROOT / "ui" / "script_service.py").read_text(encoding="utf-8"), "整段按导出采样率混（不跟第一句的渲染采样率）")
        try:
            import soundfile  # noqa: F401
            has_sf = True
        except ImportError:
            has_sf = False
        if has_sf:
            t = np.tile([0.89, 0.89, -0.89, -0.89], 1000)
            yy = np.stack([t, t], axis=1)
            f = U.ROOT / "out" / "_review_b03_test" / "pk.wav"
            U.ss._write_fmt(f, yy, 32000, 48000, "FLOAT")
            z, _ = U.sc.read(f)
            check(float(np.max(np.abs(z))) <= 10 ** (-1 / 20) + 1e-4, f"32 → 48 kHz 写出时峰值不超过 −1 dBFS（{float(np.max(np.abs(z))):.3f}）")
        # P2-4 缓存写到一半中断
        cdir = TMP / "cache_atomic"
        old_ra, old_w, old_cd = U.ss.render_a, U.sc.write, U.ss._cache_dir
        U.ss._cache_dir = lambda scr: cdir
        U.ss.render_a = lambda recipe, scr=None: (np.zeros((480, 2), np.float32), 48000, {})
        def boom(*a, **k):
            raise OSError("模拟写到一半断电")
        U.sc.write = boom
        rec2 = {"input": {"sha": "x"}, "settings": {"vol": []}, "renderer": 3}
        try:
            raises(U.ss.ensure_render, rec2, None)
            key = S.cache_key(rec2)
            check(not (cdir / f"{key}.wav").exists(), "写成品 WAV 时中断：最终位置没有残缺文件")
            U.sc.write = old_w
            r2 = U.ss.ensure_render(rec2, None)
            check(r2["wav"].is_file() and not list(cdir.glob(".*.tmp.*")), "下次照常生成完整的成品，没有留下临时文件")
        finally:
            U.ss.render_a, U.sc.write, U.ss._cache_dir = old_ra, old_w, old_cd

        print("Codex 20261203 F00–F07")
        import hashlib
        import subprocess
        # F00 房间尾声工具不写到输入上
        d0 = TMP / "f00"
        d0.mkdir(parents=True, exist_ok=True)
        hh = np.zeros((9600, 2), np.float32)
        hh[100] = 1
        hh[100:] += (np.random.default_rng(0).standard_normal((9500, 2)) * np.exp(-np.arange(9500) / 960)[:, None] * 0.1).astype(np.float32)
        wavfile.write(str(d0 / "hall.wav"), 48000, hh)
        m0 = hashlib.md5((d0 / "hall.wav").read_bytes()).hexdigest()
        r = subprocess.run([sys.executable, str(U.ROOT / "tools" / "room_ir.py"), "extract", str(d0 / "hall.wav"), "--name", "hall", "-o", str(d0)],
                           capture_output=True, text=True, cwd=str(U.ROOT), encoding="utf-8", errors="replace")
        check(r.returncode != 0 and "是输入文件" in (r.stderr + r.stdout) and hashlib.md5((d0 / "hall.wav").read_bytes()).hexdigest() == m0,
              "room_ir extract 输出和输入同名：整批不写，原文件不变")
        r = subprocess.run([sys.executable, str(U.ROOT / "tools" / "room_ir.py"), "extract", str(d0 / "hall.wav"), "--name", "tail", "-o", str(d0)],
                           capture_output=True, text=True, cwd=str(U.ROOT), encoding="utf-8", errors="replace")
        r2 = subprocess.run([sys.executable, str(U.ROOT / "tools" / "room_ir.py"), "extract", str(d0 / "hall.wav"), "--name", "tail", "-o", str(d0)],
                            capture_output=True, text=True, cwd=str(U.ROOT), encoding="utf-8", errors="replace")
        check(r.returncode == 0 and r2.returncode == 0 and (d0 / "tail.wav").is_file(), "正常输出照常；重跑认得出是自己上次的结果")
        shutil.copy(d0 / "tail.wav", d0 / "x__0_无.wav")
        shutil.copy(d0 / "hall.wav", d0 / "x.wav")
        m1 = hashlib.md5((d0 / "x__0_无.wav").read_bytes()).hexdigest()
        r = subprocess.run([sys.executable, str(U.ROOT / "tools" / "room_ir.py"), "ab", str(d0 / "x.wav"), "--rooms", str(d0 / "x__0_无.wav"), "-o", str(d0)],
                           capture_output=True, text=True, cwd=str(U.ROOT), encoding="utf-8", errors="replace")
        check(r.returncode != 0 and hashlib.md5((d0 / "x__0_无.wav").read_bytes()).hexdigest() == m1, "room_ir ab 的成品名撞上尾声输入：整批不写")
        # F01 实录底噪的内容进缓存 key；没有实录底噪时 key 和以前一样
        tdir = U.ROOT / "out" / "_review_f01"
        tdir.mkdir(parents=True, exist_ok=True)
        tf = tdir / "tone.wav"
        wavfile.write(str(tf), 48000, (0.01 * np.random.default_rng(3).standard_normal(48000)).astype(np.float32))
        st1 = {"room_tone": tf.relative_to(U.ROOT).as_posix(), "bed": 50, "room": 0}
        base = {"input": {"sha": "y"}, "settings": st1, "seeds": {"bed": 0, "room": 7}, "bank_fp": "b", "renderer": 3}
        ra = {**base, **U.ss._aux_fields(st1)}
        wavfile.write(str(tf), 48000, (0.02 * np.random.default_rng(4).standard_normal(48000)).astype(np.float32))
        S._FP.clear()
        rb = {**base, **U.ss._aux_fields(st1)}
        check(ra.get("aux_key", {}).get("room_tone") and S.cache_key(ra) != S.cache_key(rb) and S.cache_key(ra, "a") != S.cache_key(rb, "a"),
              "同名换了实录底噪：成品和 A 级的缓存 key 都变（不再命中旧声音）")
        st0 = {"room": 0}
        r0 = {**base, "settings": st0, **U.ss._aux_fields(st0)}
        check("aux_key" not in r0 and S.cache_key(r0) == S.cache_key({k: v for k, v in r0.items() if k != "aux_fp"}),
              "没用实录底噪、不缺尾声：key 和以前完全相同（现有缓存不失效）")
        # F02 / F04 房间尾声
        old_dir = U.sc.ROOM_IR_DIR
        idir = TMP / "room_ir"
        idir.mkdir(parents=True, exist_ok=True)
        tail = (np.random.default_rng(5).standard_normal((4800, 2)) * 0.01).astype(np.float32)
        wavfile.write(str(idir / "air_office.wav"), 48000, tail)
        try:
            U.sc.ROOM_IR_DIR = idir
            st2 = {"room": 0.5, "room_ir": "air_office"}
            S._FP.clear()
            f2 = U.ss._aux_fields(st2)
            check("room_ir" in f2["aux_fp"] and "aux_key" not in f2, "自带尾声记指纹，但不进缓存 key（约定：不在原地改）")
            rec3 = {"settings": st2, **f2}
            (idir / "air_office.wav").rename(idir / "air_office.bak")
            check(any("找不到了" in x for x in U.ss.frozen_mismatch(rec3)) and U.ss.recipe_state(rec3)["aux_changed"],
                  "冻结版本记过的尾声找不到了：算变了，不悄悄改用合成房间")
            check(U.ss.aux_key(st2).get("room_ir_missing") == "air_office", "当前设置该用实测尾声却缺文件：key 记一笔，不命中当初用实测尾声的成品")
            (idir / "air_office.bak").rename(idir / "air_office.wav")
            bad = tail.copy()
            bad[10, 0] = np.nan
            wavfile.write(str(idir / "nan_ir.wav"), 48000, bad)
            check("NaN" in raises(U.sc.load_room_tail, "nan_ir", 48000) or "无效" in raises(U.sc.load_room_tail, "nan_ir", 48000)
                  or "房间尾声" in raises(U.sc.load_room_tail, "nan_ir", 48000), "尾声里有 NaN：报错写明文件，不当成缺文件")
            t1 = U.sc.load_room_tail("air_office", 48000)[0].copy()
            import os as _os, time as _time
            wavfile.write(str(idir / "air_office.wav"), 48000, tail * 2)
            _os.utime(idir / "air_office.wav", ns=(_time.time_ns(), _time.time_ns() + 10_000_000))
            t2 = U.sc.load_room_tail("air_office", 48000)[0]
            check(not np.allclose(t1, t2), "同一个后台里尾声文件被换了：重新读，不用内存里的旧数据")
        finally:
            U.sc.ROOM_IR_DIR = old_dir
        # F05 / F06 网页
        h5 = (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        check("'bank_changed','aux_changed'].includes(f)" in h5, "库 / 尾声 / 底噪文件变了：剧本条上也有红色「!」")
        check("if (b.flags.includes('empty')) continue;" in h5 and "比${no(lo)}响" in h5, "网页的「相邻」跳过空位、和后台同一规则，提示写明和第几句比")
        check('for k in ([sel["key"]] if sel else ([cur_key] if cur_key else [])):' in (U.ROOT / "ui" / "script_service.py").read_text(encoding="utf-8"),
              "剧本条的电平取会被播放的那份成品：只试听、没生成版本的也算")
        # F07 WAV 在、成品记录没写完
        cdir = TMP / "cache_f07"
        old_ra, old_cd = U.ss.render_a, U.ss._cache_dir
        U.ss._cache_dir = lambda scr: cdir
        U.ss.render_a = lambda recipe, scr=None: (np.full((4800, 2), 0.05, np.float32), 48000, {})
        rec7 = {"input": {"sha": "f07"}, "settings": {"vol": []}, "renderer": 3}
        try:
            U.ss.ensure_render(rec7, None)
            k7 = S.cache_key(rec7)
            (cdir / f"{k7}.json").unlink()
            r7 = U.ss.ensure_render(rec7, None)
            check((cdir / f"{k7}.json").is_file() and r7["meta"].get("level") is not None, "成品记录丢了：从 A 级补完，电平照常有")
            (cdir / f"{k7}.json").unlink()
            for f in cdir.glob(f"{S.cache_key(rec7, 'a')}.*"):
                f.unlink()
            U.ss.render_a = lambda recipe, scr=None: (_ for _ in ()).throw(AssertionError("不该重新渲染"))
            r7 = U.ss.ensure_render(rec7, None)
            check(r7["meta"].get("recovered") and r7["meta"].get("level") is not None, "记录和 A 级都没了、WAV 还在：从 WAV 补记录，不重新渲染")
        finally:
            U.ss.render_a, U.ss._cache_dir = old_ra, old_cd
        shutil.rmtree(tdir, ignore_errors=True)

        print("12-03 实测里记下的五条：导入提示、负的开始时间、对比页、晃动、底噪纹理")
        h9 = (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        check("function msgList(" in h9 and "class=\"pmx\"" in h9 and "if (EDIT.kind !== 'sentence' || EDIT.sid !== sid) showPathMsg('');" in h9,
              "导入提示：「没对上音频」合成一句、可以关、换一句时清掉")
        sid0 = S.open_script(name).ordered()[0]["id"]
        e = raises(lambda: api("commit", name=name, label="x", changes=[{"p": ["sentences", sid0, "start"], "v": -1.5}]))
        check("负数" in e, f"开始时间不能是负数：后台拒绝（{e}）")
        check(not raises(lambda: api("commit", name=name, label="x", changes=[{"p": ["sentences", sid0, "start"], "v": 0}])), "开始时间 0 照常")
        check("Math.max(0, Math.round((d.s0 + dt)*100)/100)" in h9, "剧本条拖句块卡在 0:00")
        from engine import motion as MO
        chk = MO.validate_doc({"format": "whisper-pipeline/motion", "version": 2, "clips": [{"match": "A1", "start": -2, "keys": [{"at": "start", "where": "right"}]}]})
        check(any("start" in json.dumps(x, ensure_ascii=False) for x in chk.get("errors", [])), f"写作格式里负的 start 报错（{chk.get('errors')}）")
        check("原始音频，未处理" in h9 and 'id="jraw"' in h9, "对比页工具栏上常驻「原始音频，未处理」，轨道上也标明")
        from engine import vocab as VV
        check(VV.SWAY_PERIOD["快"] == 2.0, "词表「轻轻晃 · 快」的周期是 2 s")
        ww: list = []
        kk = [{"t": 0.0, "az": 90.0, "el": 5.0, "dist": 0.32, "ease": "ease"}, {"t": 15.48, "az": 90.0, "el": 5.0, "dist": 0.28, "ease": "ease"}]
        out = MO.add_sway(kk, {"deg": 5, "period": 2.8}, {"duration": 15.48}, ww)
        azs, tts = [k["az"] for k in out], [k["t"] for k in out]
        vmax = max(abs(azs[i + 1] - azs[i]) / (tts[i + 1] - tts[i]) for i in range(len(out) - 1))
        check(len(out) < 60 and not ww, f"慢慢移动 + 晃动的 15.5 s 句子：{len(out)} 个点（以前约 130 个）")
        check(vmax <= MO.SWAY_MAX_DPS + 1, f"晃动最快的转动不超过上限，包括结尾不跳回（{vmax:.1f}°/s）")
        ww = []
        MO.add_sway(kk, {"deg": 12, "period": 1.0}, {"duration": 15.48}, ww)
        check(len(ww) == 2 and "按 2 s" in ww[0] and "6.4°" in ww[1], f"太快 / 太大的晃动夹到人能做到的范围并提示（{ww}）")
        check("换一种底噪纹理" not in h9, "右键菜单去掉「换一种底噪纹理」")

        print("Codex 20261203b：加星版冷重建的房间、提取工具的 JSON、A/B 的合成版、旧指纹")
        cap = {}
        o_chain = U.sc.chain
        U.sc.chain = lambda x, sr, ns, **k: (cap.setdefault("ir", ns.room_ir), (np.zeros((480, 2)), 48000, {}))[1]
        try:
            stm = {"bank": "field_ku100_nf_3d_ext2", "room": 0.5, "room_ir": "air_office"}
            recm = {"input": {"path": pb.relative_to(U.ROOT).as_posix(), **S.fingerprint(pb)}, "settings": stm,
                    "bank_fp": U.ss.bank_fp(stm), "aux_key": {"room_ir_missing": "air_office"}}
            U.ss.render_a(recm, None)
            check(cap.get("ir") == "synth", f"生成时没找到实测尾声的版本：重建也用合成房间，尾声文件放回来也不变（{cap.get('ir')}）")
        finally:
            U.sc.chain = o_chain
        check(U.ss._fp_same("a" * 16, "a" * 16 + "b" * 8) and not U.ss._fp_same("a" * 16, "c" * 24),
              "12-03 下午旧格式的尾声指纹（只有 WAV）：只比 WAV 那部分，不误报「已变」")
        dj = TMP / "f00b"
        dj.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(dj / "hall.wav"), 48000, hh)
        (dj / "report.json").write_text('{"note": "别的东西"}', encoding="utf-8")
        r = subprocess.run([sys.executable, str(U.ROOT / "tools" / "room_ir.py"), "extract", str(dj / "hall.wav"), "--name", "report", "-o", str(dj)],
                           capture_output=True, text=True, cwd=str(U.ROOT), encoding="utf-8", errors="replace")
        check(r.returncode != 0 and "别的东西" in (dj / "report.json").read_text(encoding="utf-8"), "room_ir extract：同名的无关 .json 不覆盖")
        check('room_ir="synth")' in (U.ROOT / "tools" / "room_ir.py").read_text(encoding="utf-8"), "room_ir ab 的「1_合成」明确用合成房间")

        print("放音频时不再写空的音量轨道；和整段默认一样的设定不算「已改」")
        st_d = {"defaults": {"vol": [], "room": 0.0}}
        check(U.ss._ov_groups({"ov": {"vol": {"vol": []}, "room": {"room": 0.0}}}, st_d) == [], "空的音量轨道、和默认一样的空间量：不标「已改」")
        check(U.ss._ov_groups({"ov": {"vol": {"vol": [{"t": 1, "db": -3}]}, "pos": {"mode": "az", "az": 90}}}, st_d) == ["pos", "vol"],
              "真的调过音量轨道、位置照常标「已改」")
        scr_v = S.open_script(name)
        sid_v = scr_v.ordered()[0]["id"]
        ch_v, _ = U.ss.fill_changes(scr_v, sid_v, pb)
        check(not any(list(c[0])[-2:] == ["ov", "vol"] for c in ch_v), "这一句没调过音量：放音频时不写音量轨道")
        scr_v.commit("x", [(["sentences", sid_v, "ov", "vol"], {"vol": [{"t": 0.5, "db": -6}]})])
        ch_v, _ = U.ss.fill_changes(scr_v, sid_v, pb)
        check(any(list(c[0])[-2:] == ["ov", "vol"] and len(c) > 2 and c[2] is False for c in ch_v), "调过音量轨道的：换音频时去掉（改回整段默认）")

        hv = (U.ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        check("if (seg.sid && EDIT.kind === 'sentence' && EDIT.sid === seg.sid){" in hv, "整段放到正在编辑的这一句：不切只读，直接回到编辑")
        check("b.classList.toggle('viewing', !!VIEW);" in hv and "正在显示播放中的 <b>" in hv and hv.count('id="viewExit"') == 1,
              "左栏顶上那一栏在播放视图时写「正在显示播放中的…：路径和音量只读。回到编辑」，「回到编辑」只在左栏")
        check("setPathRef(viewRefLine(seg));" in hv and "if (seg.sid && scSent(seg.sid)) return refLine(seg.sid, null);" in hv and "`参考：${p.split" not in hv and "单独设定：${" not in hv,
              "「运动路径 ?」旁纯显示「第 N 句 · 文件 · 时长」，编辑和播放同一格式（剧本句子用句子的音频，不用整段缓存的文件名）")
        check(": effLabel(PATH) ? `「${effLabel(PATH)}」` : '';" in hv, "运动路径展开时也显示路径标签")

        print("设置页「导出位置 · 打开」：还没导出过时文件夹不存在")
        import subprocess as _sp
        import shutil as _sh
        dx = U.ROOT / "out" / "_review_open_exports"
        _sh.rmtree(dx, ignore_errors=True)
        import os as _os
        o_dir, o_set, o_pop, o_which = U.EXPORTS_DIR, U.SETTINGS.get("export_root"), _sp.Popen, _sh.which
        o_sf = getattr(_os, "startfile", None)
        U.EXPORTS_DIR, U.SETTINGS["export_root"] = dx, ""
        _sp.Popen = lambda *a, **k: None   # 不真的打开资源管理器（Windows 走 os.startfile，其他系统走 Popen）
        _os.startfile = lambda *a, **k: None
        _sh.which = lambda x: "/usr/bin/" + x
        try:
            U.open_in_os(str(dx.relative_to(U.ROOT)))
            check(dx.is_dir(), "导出文件夹不存在时先建好再打开，不报错")
            check("不存在" in raises(U.open_in_os, "out/_review_no_such_dir"), "别的不存在的路径照样报「不存在」")
        finally:
            U.EXPORTS_DIR, _sp.Popen, _sh.which = o_dir, o_pop, o_which
            if o_sf is None:
                del _os.startfile
            else:
                _os.startfile = o_sf
            U.SETTINGS["export_root"] = o_set
            _sh.rmtree(dx, ignore_errors=True)

        print("B03 清理的根目录本身是链接")
        real = U.ROOT / "out" / "_review_b03_test" / "real"
        real.mkdir(parents=True, exist_ok=True)
        (real / "a.wav").write_bytes(b"RIFF")
        link = U.ROOT / "out" / "_review_b03_test" / "link"
        try:
            link.symlink_to(real, target_is_directory=True)
            made = True
        except OSError:   # Windows 没有建链接的权限时跳过这一项
            made = False
        if made:
            check("经过链接" in raises(U._guard_paths, [link / "a.wav"], [link]), "根目录是链接：整批不动")
            U.CLEAR_TARGETS["_t"] = (link, "测试")
            try:
                check("经过链接" in raises(U.clear_outputs, "_t") and (real / "a.wav").is_file(), "设置页清空的文件夹本身是链接：不动，文件还在")
            finally:
                U.CLEAR_TARGETS.pop("_t", None)
        check(U._guard_paths([real / "a.wav"], [real])[0] == [real / "a.wav"], "普通根目录照常")
    finally:
        S._OPEN.clear()
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(U.ROOT / "out" / "_review_b03_test", ignore_errors=True)
    print("全部通过" if not FAIL else f"{len(FAIL)} 项没通过：" + "；".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
