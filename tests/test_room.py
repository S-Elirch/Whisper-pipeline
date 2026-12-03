r"""
tests/test_room.py — 房间声（渲染器 v2）：实测尾声、尾声长度系数、近距离自动减少房间声、统一响度修正。

  uv run python -m pytest tests\test_room.py -q

用合成的耳语样噪声（不用任何真人声音）。需要 data\hrir\field_ku100_nf_3d_ext2 和 data\room_ir\air_office.*。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))
from engine import space_chain as sc  # noqa: E402
from engine import spatial as sp  # noqa: E402

FIELD = ROOT / "data" / "hrir" / "field_ku100_nf_3d_ext2"
SR = 48000
pytestmark = pytest.mark.skipif(not FIELD.is_dir() or not (ROOT / "data" / "room_ir" / "air_office.wav").is_file(),
                                reason="缺 HRTF 场或房间尾声")


@pytest.fixture(scope="module")
def field():
    return sp.Field.load(str(FIELD))


def whisper(sec: float = 2.4, seed: int = 3) -> np.ndarray:
    """耳语样测试信号：带通噪声，两个短句、中间停顿。"""
    from scipy import signal
    rng = np.random.default_rng(seed)
    n = int(SR * sec)
    x = signal.sosfilt(signal.butter(4, [300, 7000], "bandpass", fs=SR, output="sos"), rng.standard_normal(n))
    t = np.arange(n) / SR
    env = np.where(t < sec * 0.45, np.sin(np.pi * t / (sec * 0.45)), np.where(t > sec * 0.55, np.sin(np.pi * (t - sec * 0.55) / (sec * 0.45)), 0.0))
    return 0.1 * x * np.clip(env, 0, None)


def opts(**k):
    d = dict(eq=None, attack_ms=0, release_ms=40, comp=0.0, comp_max_db=4.0, df_eq=0.0, df_max_db=12.0, dist_atten=0.0,
             room=0.5, room_ir="air_office", level_by="near", bed_db=None, bed_native=False, level_db=None)
    d.update(k)
    return SimpleNamespace(**d)


def run(field, x, path, **k):
    y, _, meta = sc.chain(x, SR, opts(**k), field=field, path=path, sr_ir=SR)
    return y, meta


def split(on: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, float]:
    """开房间的结果 = a × 不开房间的结果 + 湿声：最小二乘求 a，返回（湿声，a）。"""
    offp = np.vstack([off, np.zeros((len(on) - len(off), 2))])
    a = float(np.sum(on[: len(off)] * off) / np.sum(off * off))
    return on - a * offp, a


def db(v: float) -> float:
    return 20 * np.log10(v)


rms = lambda v: float(np.sqrt(np.mean(v ** 2)))  # noqa: E731


# 1
@pytest.mark.parametrize("rid", ["air_office", "synth"])
def test_amount_zero_is_dry(field, rid):
    x = whisper()
    p = sp.static_path(90, 0, 0.5)
    y0, m0 = run(field, x, p, room=0.0, room_ir="air_office")
    y1, m1 = run(field, x, p, room=0.0, room_ir=rid)
    assert m1["room"] is None and np.array_equal(y0, y1)


# 2
@pytest.mark.parametrize("rid", ["air_office", "synth"])
def test_wet_level_at_1m(field, rid):
    x = whisper()
    p = sp.static_path(90, 0, 1.0)
    on, m = run(field, x, p, room=0.5, room_ir=rid)
    off, _ = run(field, x, p, room=0.0)
    wet, a = split(on, off)
    offp = np.vstack([off, np.zeros((len(on) - len(off), 2))])
    assert m["room"]["ir"] == rid and m["room"]["w_min"] == 1.0
    assert abs(db(rms(wet) / rms(offp)) - (-24.0)) < 0.3


# 3
def _wet_rel(field, x, d):
    p = sp.static_path(90, 0, d)
    on, _ = run(field, x, p, room=0.5)
    off, _ = run(field, x, p, room=0.0)
    wet, _ = split(on, off)
    return db(rms(wet) / rms(np.vstack([off, np.zeros((len(on) - len(off), 2))])))


def test_near_reduction_default(field):
    x = whisper()
    assert abs(_wet_rel(field, x, 1.0) - _wet_rel(field, x, 0.25) - 12.0) < 0.5


def test_near_reduction_alt(field, monkeypatch):
    monkeypatch.setattr(sc, "ROOM_NEAR_REF", 0.6)
    monkeypatch.setattr(sc, "ROOM_NEAR_EXP", 1.58)
    x = whisper()
    assert abs(_wet_rel(field, x, 0.6) - (-24.0)) < 0.3
    assert abs(_wet_rel(field, x, 0.25) - (-36.0)) < 0.5


# 4
def test_moving_path_smooth(field):
    x = whisper(3.0)
    p = sp.Path3({"time": "ratio", "keys": [{"t": 0, "az": 90, "el": 0, "dist": 1.5, "ease": "linear"},
                                            {"t": 1, "az": 90, "el": 0, "dist": 0.25, "ease": "linear"}]})
    on, m = run(field, x, p, room=0.5)
    off, _ = run(field, x, p, room=0.0)
    wet, _ = split(on, off)
    n = len(x)
    seg = lambda v, a, b: rms(v[int(a * n): int(b * n)])  # noqa: E731
    first = seg(wet, 0.05, 0.35) / seg(off, 0.05, 0.35)    # 湿声 / 干声（dist_atten = 0：干声不随距离变）
    last = seg(wet, 0.6, 0.9) / seg(off, 0.6, 0.9)
    assert db(first / last) > 4.0          # 越走越近，房间声越来越少（1.5→1.1 m 不减，0.6→0.4 m 约 −4…−8 dB）
    assert m["room"]["w_min"] < 0.3 and m["room"]["w_max"] == 1.0
    assert np.max(np.abs(np.diff(on, axis=0))) <= 1.1 * np.max(np.abs(np.diff(off, axis=0)))   # 没有咔嗒声


# 5
def test_tail_scale():
    tail, T, _ = sc.load_room_tail("air_office", SR)
    assert sc.scale_tail(tail, SR, T, 1.0) is tail
    from tools import room_ir as ri
    t20 = ri.decay_time(np.sum(sc.scale_tail(tail, SR, T, 0.7) ** 2, axis=0), SR, -5, -25)
    assert t20 is not None and abs(t20 / (0.7 * T) - 1) < 0.10
    long = sc.scale_tail(tail, SR, T, 1.3)
    assert long.shape == tail.shape and np.max(np.abs(long)) <= np.max(np.abs(tail)) * 10 ** (12 / 20) + 1e-12
    assert np.all(long[:, -1] == 0)        # 末尾淡出
    assert sc.room_params(0.25)["rt_scale"] == pytest.approx(0.7) and sc.room_params(1.0)["rt_scale"] == pytest.approx(1.3)


# 6
@pytest.mark.parametrize("rid", ["air_office", "synth"])
def test_level_not_shifted_by_room(field, rid):
    x = whisper()
    p = sp.static_path(90, 0, 0.5)
    on, m1 = run(field, x, p, room=0.5, room_ir=rid, level_db=-20.0)
    off, m0 = run(field, x, p, room=0.0, level_db=-20.0)
    assert abs(m1["level_gain_db"] - m0["level_gain_db"]) < 0.05
    _, a = split(on, off)
    assert abs(db(a)) < 0.05


# 7
def test_deterministic(field):
    x = whisper()
    p = sp.Path3({"time": "ratio", "keys": [{"t": 0, "az": 60, "el": 0, "dist": 1.0, "ease": "ease"},
                                            {"t": 1, "az": -60, "el": 0, "dist": 0.4, "ease": "ease"}]})
    for rid in ("air_office", "synth"):
        a, _ = run(field, x, p, room=0.7, room_ir=rid, level_db=-20.0)
        b, _ = run(field, x, p, room=0.7, room_ir=rid, level_db=-20.0)
        assert np.array_equal(a, b)


# 8
def test_renderer_v2_and_old_scripts(tmp_path):
    from engine import script as S
    assert sc.RENDERER_VERSION >= 2 and S.RENDERERS[2]["changes_sound"]   # 渲染器 3（HRTF 插值修正）之后仍保留 v2 的房间声行为
    import ui_server  # noqa: F401  （初始化 script_service 的依赖）
    import script_service as ss
    r = ss.upgrade_recipe({"renderer": 1, "input": {"path": "out/none.wav"}, "settings": {"room": 0.5}})
    assert ss.recipe_state(r)["stale_renderer"]
    assert not ss.recipe_state({**r, "renderer": sc.RENDERER_VERSION})["stale_renderer"]
    # 旧剧本：整段设置里没有 room_ir、某句的 ov.room 只有 room → 都按实测办公室
    st = {"defaults": {k: v for k, v in S.DEFAULTS.items() if k != "room_ir"}, "inherit": "once",
          "sentences": {"s1": {"id": "s1", "start": 0, "ov": {"room": {"room": 0.4}}}, "s2": {"id": "s2", "start": 5}}}
    scr = S.Script(tmp_path / "old")
    scr.state = st
    assert scr.resolve("s2")["room_ir"] == "air_office"
    res = scr.resolve("s1")
    bank = next(d.name for d in (ROOT / "data" / "hrir").glob("field_ku100*"))
    ns = ui_server._options_ns({**res, "bank": bank})[0]
    assert ns.room == 0.4 and ns.room_ir == "air_office"


# 9
def test_missing_tail_falls_back(field, monkeypatch, tmp_path):
    x = whisper()
    p = sp.static_path(90, 0, 0.5)
    syn, _ = run(field, x, p, room=0.5, room_ir="synth")
    monkeypatch.setattr(sc, "ROOM_IR_DIR", tmp_path)
    y, m = run(field, x, p, room=0.5, room_ir="air_office")
    assert m["room"]["ir"] == "synth" and "缺房间尾声" in m["room"]["warning"]
    assert np.array_equal(y, syn)
    import ui_server  # noqa: F401
    import script_service as ss
    st = ss.recipe_state({"renderer": 2, "input": {"path": "x.wav"}, "settings": {"room": 0.5, "room_ir": "air_office"}})
    assert any("房间尾声" in s for s in st["missing"])
