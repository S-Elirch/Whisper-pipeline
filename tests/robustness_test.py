#!/usr/bin/env python3
r"""
tests/robustness_test.py — 提交前核查（12-01）里两项的回归测试：

  A. 更改日志写到一半（崩溃 / 断电）之后，剧本照样能打开，之后的修改重开两次都还在（核查 #02）
  B. 新建剧本没给 HRTF 库时用默认库；没选库 / 库不存在时说清楚，不再悄悄用旧的拟合 IR（核查 #05）
  C. 剧本名太长时新建不卡死、Windows 保留名（核查 #11）；缓存超上限时加星的绝对不删（核查 #06）
  D. 删除 / 改名之前查文件在哪、是不是链接、有没有剧本在用（核查 #03 #15）

不启动后台、不读音频，剧本都建在系统临时文件夹里，几秒钟跑完：
  uv run python tests\robustness_test.py          # 全部通过时最后一行是「全部通过」
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import script as S  # noqa: E402

FAIL: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def fresh(tmp: Path, name: str) -> S.Script:
    S.SCRIPTS_DIR = tmp
    S._OPEN.clear()
    sc = S.create_script(name, {"bank": "field_x"})
    sc.commit("改名", [(["name"], "before")])
    return sc


def reopen(name: str) -> S.Script:
    S._OPEN.clear()
    return S.open_script(name)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="wp_robust_"))
    try:
        print("A. 日志写到一半")
        # A1：最后一行写了一半（没有换行），之后正常改一次，重开两次都还在（Codex 复现的那个场景）
        sc = fresh(tmp, "a1")
        with open(sc.log_path, "ab") as f:
            f.write(b'{"g":3,"i":0,"p":["name"],"f":"before","t":"half')
        sc = reopen("a1")
        check(sc.state.get("name") == "before", "残行被忽略，状态停在最后一个完整组")
        sc.commit("改名", [(["name"], "after")])
        check(reopen("a1").state.get("name") == "after", "残行之后的修改：重开一次还在")
        check(reopen("a1").state.get("name") == "after", "残行之后的修改：重开两次还在")
        check(any(p.name.startswith("log.jsonl.broken-") for p in sc.dir.iterdir()), "原日志备份成 log.jsonl.broken-<时间>")
        check(reopen("a1")._tail is None, "截掉残尾后不再有残尾")

        # A2：半个汉字（UTF-8 多字节被截断）：整个剧本不能打不开
        sc = fresh(tmp, "a2")
        line = json.dumps({"g": 3, "i": 0, "p": ["name"], "t": "汉字"}, ensure_ascii=False).encode("utf-8")
        with open(sc.log_path, "ab") as f:
            f.write(line[: line.index("汉".encode("utf-8")) + 2])
        try:
            sc = reopen("a2")
            check(sc.state.get("name") == "before", "半个汉字：剧本照样打开，停在最后一个完整组")
        except Exception as e:  # noqa: BLE001
            check(False, f"半个汉字：剧本打不开（{type(e).__name__}: {e}）")

        # A3：中间有一行坏行（换行完整），后面的完整组照样算数
        sc = fresh(tmp, "a3")
        with open(sc.log_path, "ab") as f:
            f.write(b"not json\n")
        sc = reopen("a3")
        sc.commit("改名", [(["name"], "after")])
        check(reopen("a3").state.get("name") == "after", "中间的坏行不影响之后的完整组")

        # A4：一组缺了中间一行（i 不连续）：整组作废，不能只应用一部分
        sc = fresh(tmp, "a4")
        g = sc.groups[-1]["g"] + 1
        rows = [{"g": g, "i": 0, "kind": "edit", "label": "两项", "p": ["name"], "f": "before", "t": "x"},
                {"g": g, "i": 2, "p": ["created"], "t": "y", "end": True}]
        with open(sc.log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        sc = reopen("a4")
        check(sc.state.get("name") == "before" and sc.state.get("created") != "y", "缺中间一行的组整组不用")

        # A5：没写完的组（没有 end）后面接着同一个组号的完整组：用后面那组
        sc = fresh(tmp, "a5")
        g = sc.groups[-1]["g"] + 1
        rows = [{"g": g, "i": 0, "kind": "edit", "label": "半组", "p": ["name"], "f": "before", "t": "half"},
                {"g": g, "i": 0, "kind": "edit", "label": "改名", "p": ["name"], "f": "before", "t": "whole", "end": True}]
        with open(sc.log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        check(reopen("a5").state.get("name") == "whole", "同组号重写：没写完的那组作废，用完整的那组")

        # A6：Windows 旧版写的 CRLF 日志照样读
        sc = fresh(tmp, "a6")
        raw = sc.log_path.read_bytes().replace(b"\n", b"\r\n")
        sc.log_path.write_bytes(raw)
        sc = reopen("a6")
        check(sc.state.get("name") == "before" and sc._tail is None, "CRLF 换行的日志照样读，不算残尾")
        sc.commit("改名", [(["name"], "after")])
        check(reopen("a6").state.get("name") == "after", "CRLF 日志后面追加的修改重开还在")

        print("B. 默认 HRTF 库")
        import ui_server as U  # noqa: E402  （只导入，不启动后台）
        S.SCRIPTS_DIR = tmp
        S._OPEN.clear()
        db = U.default_bank()
        fields = [f["id"] for f in U.ir_status()["fields"]]
        if not fields:
            print("  （data/hrir 下没有 HRTF 场，跳过 B）")
        else:
            check(db in fields, f"默认库是装好的 HRTF 场（{db}）")
            out = U.ss.handle("create", {"title": "b1", "client": "test"})
            got = (S.open_script(out["name"]).state.get("defaults") or {}).get("bank")
            check(got == db, f"新建时没给库：用默认库（{got}）")
            out = U.ss.handle("create", {"title": "b2", "client": "test", "defaults": {"bank": fields[-1]}})
            got = (S.open_script(out["name"]).state.get("defaults") or {}).get("bank")
            check(got == fields[-1], "新建时给了库：照用给的")

            def err_of(o: dict) -> str:
                try:
                    U._options_ns(o)
                    return ""
                except S.ScriptError as e:
                    return str(e)
                except Exception as e:  # noqa: BLE001
                    return f"（不是 ScriptError）{type(e).__name__}: {e}"

            e = err_of({"bank": "", "mode": "az", "az": 90})
            check(e.startswith("没有选 HRTF 库"), f"没选库：明确报错，不悄悄用拟合 IR（{e or '没报错'}）")
            e = err_of({"bank": "field_does_not_exist", "mode": "az", "az": 90})
            check(e.startswith("找不到 HRTF 库「field_does_not_exist」"), f"库不存在：写明是哪个库（{e or '没报错'}）")
            check(err_of({"bank": db, "mode": "az", "az": 90}) == "", "选了装好的库：正常")

        print("C. 剧本名、缓存上限")
        S.SCRIPTS_DIR = tmp / "c"
        S._OPEN.clear()
        long = "长" * 60
        ds = [S.create_script(long).dir.name for _ in range(3)]
        check(len(set(ds)) == 3 and all(len(d) <= 60 for d in ds), f"60 字的同名剧本建三次：三个不同的文件夹（{[d[-3:] for d in ds]}）")
        check(S.safe_name("CON") == "CON_" and S.safe_name("nul.txt") == "nul.txt_" and S.safe_name("CONx") == "CONx",
              "Windows 保留名（CON、NUL…）后面加 _，普通名字不动")
        check(S.safe_name("a\tb") == "a_b" and S.safe_name("a\x01b") == "ab", "空白换成 _，控制字符去掉")

        import script_service as SS  # noqa: E402
        cdir = tmp / "c" / "cachetest" / "cache"
        cdir.mkdir(parents=True)
        for k in ("star", "recent", "old1", "old2"):
            (cdir / f"{k}.wav").write_bytes(b"\0" * 1000)
        real = SS.protected_keys
        SS.protected_keys = lambda: ({"star"}, {"recent"})
        try:
            r = SS.enforce_cap(1500)
            left = sorted(f.stem for f in cdir.glob("*.wav"))
            check(left == ["star"], f"超上限：先删没保护的、再删最近的，加星的留着（剩 {left}）")
            check(r["over"] == 0, "剩下的加星文件没超上限：不提示")
            r = SS.enforce_cap(500)
            check((cdir / "star.wav").is_file() and r["over"] == 500, f"只剩加星的仍超上限：不删，报超出 {r['over']} 字节")
        finally:
            SS.protected_keys = real

        print("D. 删除 / 改名前的检查")
        out = ROOT / "out" / "_robust_test"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        outside = tmp / "outside.wav"   # 项目外的「原始录音」
        outside.write_bytes(b"RIFF-original")
        try:
            S.SCRIPTS_DIR = tmp / "d"
            S._OPEN.clear()
            used = out / "used.wav"
            used.write_bytes(b"x")
            free = out / "free.wav"
            free.write_bytes(b"x")
            sc = S.create_script("d1", {"bank": "field_x"})
            sc.commit("加音频", [(["sentences", "s1"], {"id": "s1", "file": U.rel(used), "alts": []})])

            def err(f, *a) -> str:
                try:
                    f(*a)
                    return ""
                except Exception as e:  # noqa: BLE001
                    return str(e)
            e = err(U.delete_file, U.rel(used))
            check("正被剧本用着" in e and used.is_file(), f"删剧本正在用的文件：拒绝，文件还在（{e or '没拒绝'}）")
            e = err(U.rename_output, U.rel(used), "renamed")
            check("正被剧本用着" in e and used.is_file(), f"改名剧本正在用的文件：拒绝（{e or '没拒绝'}）")
            check(err(U.delete_file, U.rel(free)) == "" and not free.exists(), "没被用到的文件照常删")
            try:
                link = out / "link.wav"
                link.symlink_to(outside)
                ok_link = True
            except OSError:   # Windows 上没有创建链接的权限：跳过
                ok_link = False
            if ok_link:
                e = err(U._guard_paths, [link], [ROOT / "out"], set())
                check("链接" in e or "不在允许" in e, f"链接（指向项目外）：整批不动（{e or '没拒绝'}）")
                e = err(U.delete_file, "out/_robust_test/link.wav")
                check(e != "" and outside.read_bytes() == b"RIFF-original", "右键删链接：拒绝，项目外的原文件完好")
            vd = U.PREVIEW_OUT / "_robust_test"
            vd.mkdir(parents=True, exist_ok=True)
            try:   # versions.json 被改坏：file 指到项目外
                bad = {"n": 1, "file": "../../../" + "../" * 8 + str(outside).lstrip("/\\")}
                e = err(U._remove_files, U._ver_files(vd, [bad], {vd: []}) or [vd / bad["file"]], False)
                check(outside.read_bytes() == b"RIFF-original", f"版本记录里的路径被改到项目外：不删（{e or '没有可删的'}）")
            finally:
                shutil.rmtree(vd, ignore_errors=True)
        finally:
            shutil.rmtree(out, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAIL:
        print(f"有 {len(FAIL)} 项没通过：{FAIL}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
