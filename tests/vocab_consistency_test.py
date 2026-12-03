#!/usr/bin/env python3
r"""
词表层（vocab.py：Lite 按钮、Agent 的 set_motion）和写作格式层（motion.py：write_motion、导入）对同一个意图必须编译出同样的数字。
只用 motion / vocab（不启动工具、不读音频），几秒钟跑完：
  uv run python tests\vocab_consistency_test.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import motion as mo  # noqa: E402
from engine import vocab as V  # noqa: E402

INFO = {"duration": 4.0, "phrases": [(0.1, 1.2), (1.8, 3.6)]}
FAIL = []


def check(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAIL.append(what)


def wf(keys: list) -> list[tuple]:
    """写作格式编译 → [(方位 −180…180, 仰角, 距离)]"""
    p, _ = mo.compile_clip(keys, INFO, "upright", "head", None, None)
    return [(round(V.wrap(k["az"]), 1), round(k["el"], 1), round(k["dist"], 3)) for k in p["keys"]]


def vs(spec: dict, base: dict | None = None) -> tuple:
    """词表（不动）→ (方位, 仰角, 距离)"""
    st = V.build(V.normalize({**spec, "action": "不动"}, base or {}), 4.0)["static"]
    return (round(V.wrap(st["az"]), 1), round(st["el"], 1), round(st["dist"], 3))


print("1. 词 → 数只有一份（词表的词在写作格式里同值）")
check(all(mo.WHERE[w] == V.DIR_AZ[w] for w in V.DIRS), "方向")
check(all(mo.HEIGHT[w] == v for w, v in V.HEIGHTS.items()), "高度")
check(all(mo.DIST[w] == v for w, v in V.DISTS.items()), "距离")

print("2. 同一个静止位置：两层编译结果相同（8 方向 × 4 高度 × 5 距离）")
bad = [(d, h, r) for d in V.DIRS for h in V.HEIGHTS for r in V.DISTS
       if vs({"where": d, "height": h, "dist": r}) != wf([{"at": "start", "where": d, "height": h, "dist": r}])[0]]
check(not bad, f"160 个组合{'；不一致：' + str(bad[:3]) if bad else ''}")

print("3. 耳边：两层同一个意思（方位 ±90°，没写的高度、距离按平视、贴耳；另写的优先）")
for w, az in (("右耳边", 90), ("左耳边", -90), ("右耳", 90), ("right-ear", 90), ("left_ear", -90), ("左耳", -90)):
    want = (az, 0.0, 0.25)
    got_v = vs({"place": w}, {"where": "左后", "height": "下方", "dist": "远"})
    check(got_v == want, f"词表 {w} → {got_v}")
    if w not in V.QUICK:   # 写作格式没有「右耳边」这个词（它是 Lite 的快捷位置名）
        got_w = wf([{"at": "start", "where": "behind", "height": "below", "dist": "far"}, {"at": "end", "where": w}])[-1]
        check(got_w == want, f"写作格式 {w}（前一帧在身后 · 下方 · 远）→ {got_w}")
check(vs({"where": "right-ear", "dist": "一臂", "height": "上方"}) == wf([{"at": "start", "where": "right-ear", "dist": "arm", "height": "above"}])[0] == (90, 40, 0.9),
      "耳边 + 另写的高度、距离：两层都以写的为准")

print("4. 方向词只管方向（不带距离、高度）")
check(vs({"where": "右"}, {"where": "左后", "height": "上方", "dist": "远"}) == (90, 40, 1.5), "词表：where=右 时高度、距离沿用")
check(wf([{"at": "start", "where": "behind", "height": "above", "dist": "far"}, {"at": "end", "where": "right"}])[-1] == (90, 40, 1.5),
      "写作格式：where=right 时高度、距离沿用上一帧")

print("5. 动作的目标也一样：走到 右耳边 = 走到 right-ear")
b = V.build(V.normalize({"where": "左", "dist": "一臂", "action": "走到", "to": {"where": "right-ear"}}, {}), 4.0)["clip"]
p, _ = mo.compile_clip(b["keys"], INFO, "upright", "head", None, None)
k = p["keys"][-1]
check((round(V.wrap(k["az"]), 1), round(k["el"], 1), k["dist"]) == (90, 0, 0.25), "终点 = 90° / 0° / 0.25 m")

print("6. 同一个意图换写法（中文规范词 / 中文同义词 / 英文 / 动作别名），存下来的值和描述完全相同（规范词是内部 ID）")
forms = [{"where": "右", "height": "平视", "dist": "近", "action": "绕圈", "speed": "慢"},
         {"where": "右侧", "height": "同高", "dist": "近", "action": "绕一圈", "speed": "slow"},
         {"where": "right", "height": "level", "dist": "near", "action": "orbit", "speed": "slow"}]
outs = [V.normalize(f, {}) for f in forms]
check(all(o == outs[0] for o in outs), f"存下来的值相同：{outs[0]}")
check(len({V.describe(o) for o in outs}) == 1, f"描述相同：{V.describe(outs[0])}")
to = [V.normalize({"where": w, "action": "走到", "to": {"where": t, "dist": d}}, {}) for w, t, d in (("左后", "正前", "远"), ("left-behind", "front", "far"), ("后左", "前方", "很远"))]
check(all(o == to[0] for o in to), "走到的目标也换成规范词")
check(V.normalize({"action": "still"}, {})["action"] == "不动" and V.normalize({"where": "30°"}, {})["where"] == 30.0, "still = 不动；\"30°\" 存成数字")

print("7. explain 只是说明：给不给它，编译结果逐帧相同（data/motion 里的示例）")
n = same = 0
for f in sorted(glob.glob(str(ROOT / "data" / "motion" / "*.json"))):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    pose = (d.get("listener") or {}).get("pose", "upright")
    frame = d.get("frame") or ("world" if pose != "upright" else "head")
    for c in d.get("clips") or []:
        if not c.get("keys"):
            continue
        a = mo.compile_clip(c["keys"], INFO, pose, frame, None, c.get("sway"))
        ex: list = []
        bb = mo.compile_clip(c["keys"], INFO, pose, frame, None, c.get("sway"), explain=ex)
        n += 1
        same += a == bb and len(ex) == len(bb[0]["keys"])
check(n > 0 and same == n, f"{same}/{n} 段相同，说明条数 = 帧数")

print("\n" + ("全部通过" if not FAIL else f"{len(FAIL)} 项失败"))
sys.exit(1 if FAIL else 0)
