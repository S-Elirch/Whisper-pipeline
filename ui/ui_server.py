#!/usr/bin/env python3
r"""
ui_server.py — Whisper Pipeline（本地网页工具，Demo）：耳语判别与对比 + 空间化处理

  cd <项目文件夹>
  uv run python ui\ui_server.py            # 打开 http://127.0.0.1:8765
  uv run python ui\ui_server.py --port 9000 --no-browser

只监听 127.0.0.1；只读写本项目目录内的文件。依赖与项目一致：numpy、scipy、soundfile。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import base64
import re
import json
import mimetypes
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import signal

UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "whisper_judge"))
sys.path.insert(0, str(UI_DIR))

import whisper_judge as wj  # noqa: E402
from engine import space_chain as sc  # noqa: E402
import timbre_dist as td  # noqa: E402
import loudness as ld  # noqa: E402
from engine import eq as peq  # noqa: E402
from engine import spatial as sp  # noqa: E402
from engine import motion as mo  # noqa: E402
from engine import eq_match as em  # noqa: E402
from engine import script as S  # noqa: E402
import script_service as ss  # noqa: E402
import agent_hub as ah  # noqa: E402

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}
SCAN_DIRS = ["media", "exports", "out", "data"]   # 另加的（项目里的文件夹名）写在 data/settings.json 的 extra_scan_dirs，见 scan_dirs()
MEDIA_DIR = ROOT / "media"         # 用户素材：拷进项目的、拖入的音频。工具不自动删
EXPORTS_DIR = ROOT / "exports"     # 导出成品的默认根目录（设置里可以改）
OLD_UPLOAD_DIR = ROOT / "out" / "ui_uploads"   # 以前的上传位置（启动时迁移到 media/uploads）
OLD_EXPORTS_DIR = ROOT / "out" / "scripts"     # 以前的导出位置（启动时迁移到 exports）
UPLOAD_DIR = MEDIA_DIR             # 拖入 / 拷进项目的音频：media/<剧本名>/；不建剧本时 media/uploads/
DECODED_DIR = ROOT / "out" / "_decoded"   # mp3 / ogg 转出来的 wav（可以随时重新生成）
SETTINGS_FILE = ROOT / "data" / "settings.json"
ARCHIVE_DIR = ROOT / "archive"     # 迁移前的剧本备份放这里（archive/pre-media-<时间>/）
SETTINGS_DEFAULT = {"audio_mode": "inplace", "export_root": "", "search_dirs": []}
SETTINGS: dict = dict(SETTINGS_DEFAULT)
SPACE_OUT = ROOT / "out" / "space_ui"
SEQ_OUT = ROOT / "out" / "sequence"   # 以前网页拼接导出的位置（已去掉；命令行 sequence.py 照旧可用）。启动时把这里留下的旧文件移到回收站
PREVIEW_OUT = ROOT / "out" / "preview"  # 自动试听的版本（每个源文件一个文件夹，最多保留 20 个未加星的版本）
PREVIEW_KEEP = 20
DEFAULT_REFS = {"normal": "", "breathy": "", "full": ""}   # 对比与拼接的参考：不带默认，由使用者在页面上放入（存到 data/ref/<名字>/，EQ 的「按参考匹配」也用这一份）
REF_DIR = ROOT / "data" / "ref"
API_VERSION = 29  # 与 index.html 中的 NEED_API 对应；前端发现不一致会提示重启
_lock = threading.RLock()
_cache: dict = {}
_ref_cache: dict = {}
_field_cache: dict = {}
_env_cache: dict = {}
PATHS_DIR = ROOT / "data" / "paths"
MOTION_DIR = ROOT / "data" / "motion"
_info_cache: dict = {}


def log(m: str) -> None:
    print(m, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 路径安全
# --------------------------------------------------------------------------- #
def safe(rel: str) -> Path:
    s = str(rel)
    # 核查 N2：先按文字判断，再 resolve()。UNC（\\主机\共享、//主机/共享）一律拒绝；其他绝对路径、盘符路径
    # 先在不碰文件系统的前提下核对是不是在项目里，不在就不去解析——Windows 上解析 UNC 会向对方主机发起连接。
    if s.startswith(("\\\\", "//", "\\/", "/\\")):
        raise ValueError("路径不在项目目录内")
    if Path(s).is_absolute() or re.match(r"^[A-Za-z]:", s):
        q = Path(os.path.normpath(os.path.abspath(s)))
        if q != ROOT and ROOT not in q.parents:
            raise ValueError("路径不在项目目录内")
    p = (ROOT / s).resolve()
    if ROOT not in p.parents and p != ROOT:
        raise ValueError("路径不在项目目录内")
    return p


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------- #
# 音频引用：项目内存相对路径，项目外（原地引用）存本机绝对路径
# --------------------------------------------------------------------------- #
def ref_str(p: Path) -> str:
    """文件 → 剧本里存的引用：项目内 = 相对路径（posix），项目外 = 本机绝对路径（Windows 原样）。"""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def media_path(s: str | None) -> Path | None:
    """解析音频引用（只用于句子的音频、备选、配方的输入）：相对路径按项目解析，绝对路径原样；文件不存在返回 None。
    其他地方（HRTF 库、参考录音、剧本文件……）一律还用 safe()，不放宽。"""
    if not s:
        return None
    try:
        q = Path(str(s))
        if q.is_absolute():
            p = q.resolve()
        else:
            p = safe(str(s))
            if not p.is_file() and str(s).replace("\\", "/").startswith("out/ui_uploads/"):   # 迁移前的引用（旧配方是冻结快照，不改）
                p = safe("media/uploads/" + str(s).replace("\\", "/")[len("out/ui_uploads/"):])
    except Exception:
        return None
    return p if p.is_file() else None


def safe_media(q: dict) -> Path:
    """网页取音频（播放、包络、响度、频谱）。两种问法：
    - ?p=<项目里的相对路径>：照旧经过 safe()，项目外的路径一律拒绝；
    - ?script=<剧本>&sid=<句子>[&alt=<备选序号>]：服务端从剧本里查出这一句的音频再读——项目外的（原地使用的）音频只能这样取，
      前端不传路径。本机任何网页都能访问 127.0.0.1，这样它们没法借这个服务读任意文件（另外还有 Host / Origin 检查）。"""
    if q.get("script"):
        scr = S.open_script(q["script"][0])
        sid = (q.get("sid") or [""])[0]
        if sid not in scr.sentences:
            raise FileNotFoundError("没有这一句")
        x = scr.sentences[sid]
        alt = (q.get("alt") or [""])[0]
        alts = list(x.get("alts") or [])
        if alt in ("", "-1"):
            ref = x.get("file")
        elif alt.isdigit() and int(alt) < len(alts):
            ref = alts[int(alt)]
        else:
            raise FileNotFoundError("没有这个备选")
        p = media_path(ref)
        if p is None:
            raise FileNotFoundError(f"找不到音频：{ref}")
    else:
        s = (q.get("p") or [""])[0]
        if Path(s).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", s) or s.startswith(("\\\\", "//")):
            raise PermissionError("项目外的音频要按剧本和句子取（?script=…&sid=…），不接受路径")
        p = media_path(s)
        if p is None:
            p = safe(s)   # 不存在时让后面照常报「找不到」
    if p.suffix.lower() not in AUDIO_EXTS:
        raise PermissionError("只能读音频文件")
    return p


def settings_path() -> Path:
    return SETTINGS_FILE


def load_settings() -> dict:
    out = dict(SETTINGS_DEFAULT)
    try:
        out.update(json.loads(settings_path().read_text(encoding="utf-8")))
    except Exception:
        pass
    if out.get("cache_cap") is None:   # 以前缓存上限单独存在 data/scripts/_cache.json
        try:
            out["cache_cap"] = int(json.loads((S.SCRIPTS_DIR / "_cache.json").read_text(encoding="utf-8"))["cap"])
        except Exception:
            pass
    if out.get("audio_mode") not in ("inplace", "copy"):
        out["audio_mode"] = "inplace"
    out["search_dirs"] = [str(x) for x in (out.get("search_dirs") or []) if str(x).strip()][:20]
    out["export_root"] = str(out.get("export_root") or "")
    out["extra_scan_dirs"] = [str(x) for x in (out.get("extra_scan_dirs") or []) if re.fullmatch(r"[^\\/:*?\"<>|]+", str(x)) and str(x) not in (".", "..")][:20]
    return out


def scan_dirs() -> list[str]:
    """文件栏扫描的文件夹：通用的几个 + 本机设置里另加的（项目根下的文件夹名，只能手改 data/settings.json）。"""
    return SCAN_DIRS + [d for d in (SETTINGS.get("extra_scan_dirs") or []) if d not in SCAN_DIRS]


def save_settings(new: dict) -> dict:
    global SETTINGS
    cur = load_settings()
    for k in ("audio_mode", "export_root", "search_dirs", "cache_cap"):
        if k in new:
            cur[k] = new[k]
    if cur.get("audio_mode") not in ("inplace", "copy"):
        raise ValueError("audio_mode 只能是 inplace / copy")
    if cur.get("export_root"):
        d = Path(cur["export_root"])
        if not d.is_absolute():
            raise ValueError("导出位置要写完整路径（例如 D:\\作品\\导出），留空 = 项目里的 exports")
    cur["search_dirs"] = [str(Path(x)) for x in (cur.get("search_dirs") or []) if str(x).strip()][:20]
    if cur["search_dirs"] != (SETTINGS.get("search_dirs") or []):
        ss._RELOC_TRIED.clear()   # 素材搜索文件夹变了：之前自动找不到的再自动找一次
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    S._write_atomic(settings_path(), json.dumps(cur, ensure_ascii=False, indent=1))
    SETTINGS = cur
    if cur.get("cache_cap"):
        S.CACHE_CAP = int(cur["cache_cap"])
    return public_settings()


def mcp_config() -> dict:
    """接入 AI 应用（MCP）的配置：用运行这个工具的同一个 Python 和项目里的 wp_mcp.py，路径按这台电脑上的真实位置填好。"""
    py = Path(sys.executable)
    win_venv = ROOT / ".venv" / "Scripts" / "python.exe"
    nix_venv = ROOT / ".venv" / "bin" / "python"
    for c in (win_venv, nix_venv):   # 有项目自己的环境就用它（工具关着时 AI 应用也能自己把它启动起来）
        if c.is_file():
            py = c
            break
    mcp = ROOT / "wp_mcp.py"
    # 每个 AI 应用用不同的 WP_AGENT_NAME：网页上写「Claude 正在编辑」「DSH 正在编辑」，历史里每一步标着是谁改的
    desktop = {"mcpServers": {"whisper-pipeline": {"command": str(py), "args": [str(mcp)], "env": {"WP_AGENT_NAME": "claude"}}}}
    toml = (f'[mcp_servers.whisper-pipeline]\ncommand = {json.dumps(str(py), ensure_ascii=False)}\nargs = [{json.dumps(str(mcp), ensure_ascii=False)}]\n'
            'env = { WP_AGENT_NAME = "codex" }\n')
    yq = lambda x: "'" + str(x).replace("'", "''") + "'"   # noqa: E731  YAML 单引号：反斜杠原样，单引号写两个
    dsh = ("- insert:\n    - id: mcp-whisper-pipeline\n      name: \"@deepseek-ai/dsh-mcp-client\"\n      config:\n"
           f"        serverName: whisper-pipeline\n        transport: stdio\n        command: {yq(py)}\n        args:\n          - {yq(mcp)}\n"
           "        env:\n          WP_AGENT_NAME: dsh\n")
    return {"python": str(py), "mcp": str(mcp), "exists": mcp.is_file(),
            "desktop": json.dumps(desktop, ensure_ascii=False, indent=2),
            "code": f'claude mcp add whisper-pipeline --env WP_AGENT_NAME=claude -- "{py}" "{mcp}"',
            "codex": toml, "dsh": dsh, "dsh_file": str(Path.home() / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml")}


def export_root() -> Path:
    r = (SETTINGS.get("export_root") or "").strip()
    return Path(r) if r else EXPORTS_DIR


def public_settings() -> dict:
    return {"audio_mode": SETTINGS.get("audio_mode", "inplace"), "export_root": SETTINGS.get("export_root") or "",
            "export_root_shown": ref_str(export_root()) if export_root().is_absolute() else str(export_root()),
            "search_dirs": SETTINGS.get("search_dirs") or [], "media_dir": ref_str(UPLOAD_DIR)}


# --------------------------------------------------------------------------- #
# 分析
# --------------------------------------------------------------------------- #
def ref_files(spec: str) -> list[Path]:
    out: list[Path] = []
    for part in [s for s in spec.split(";") if s.strip()]:
        p = safe(part.strip())
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS)
        elif p.is_file():
            out.append(p)
    return out


def ref_profile(kind: str, spec: str) -> dict | None:
    files = ref_files(spec)
    if not files:
        return None
    key = (kind, spec, tuple((str(f), f.stat().st_mtime) for f in files))
    v = _ref_cache.get(key)
    if v is None:
        v = _ref_cache[key] = {
            "judge": wj.profile_of(files, "mix"),
            "timbre": [td.features_file(f) for f in files],
            "files": [rel(f) for f in files],
        }
    return v


def spectro(x: np.ndarray, sr: int, cols: int = 640, rows: int = 140) -> dict:
    nper = 1024 if sr >= 32000 else 512
    hop = max(1, int(sr * 0.008))
    f, t, S = signal.spectrogram(x, sr, nperseg=nper, noverlap=nper - hop, mode="psd")
    L = 10 * np.log10(S + 1e-14)
    fmax = min(16000, sr / 2 * 0.98)
    edges = np.geomspace(80, fmax, rows + 1)  # 对数频率轴，兼顾低频谐波与耳语高频
    M = np.empty((rows, L.shape[1]))
    for i in range(rows):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        M[i] = L[sel].mean(axis=0) if sel.any() else L[np.argmin(np.abs(f - edges[i]))]
    if M.shape[1] > cols:
        idx = np.linspace(0, M.shape[1], cols + 1).astype(int)
        M = np.stack([M[:, a:b].mean(axis=1) for a, b in zip(idx[:-1], idx[1:])], axis=1)
    top = np.percentile(M, 99.5)
    q = np.clip((M - (top - 62)) / 62, 0, 1) ** 1.6  # 62 dB 动态范围 + gamma，避免整片饱和
    q = (q[::-1] * 255).astype(np.uint8)  # 高频在上
    return {"w": int(q.shape[1]), "h": int(q.shape[0]), "data": base64.b64encode(q.tobytes()).decode(), "fmax": float(fmax)}


def voicing_track(f0: np.ndarray, t: np.ndarray, act: np.ndarray, dur: float, step: float = 0.05) -> list:
    out = []
    for s in np.arange(0, dur, step):
        m = (t >= s) & (t < s + step) & act
        out.append(-1.0 if m.sum() < 3 else round(float(np.mean(f0[m] > 0)), 2))
    return out


def decodable(path: Path) -> Path:
    """wav/flac 直接用；其他格式先试 soundfile，读不了再用 ffmpeg（若在 PATH 上）转成 wav 缓存。"""
    if path.suffix.lower() in (".wav", ".flac"):
        return path
    try:
        import soundfile as sf

        sf.info(str(path))
        return path
    except Exception:
        pass
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"{path.suffix} 读不了，且没有找到 ffmpeg；请先转成 wav")
    dst = DECODED_DIR / (path.stem + "_" + __import__("hashlib").sha1(str(path).encode("utf-8")).hexdigest()[:8] + ".wav")
    if not dst.is_file() or dst.stat().st_mtime < path.stat().st_mtime:
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path), "-ar", "48000", str(dst)], check=True)
    return dst


_lufs_cache: dict = {}


def lufs_of(path: Path) -> dict:
    """积分响度（LUFS）与采样峰值（dBFS），按路径 + 修改时间缓存。"""
    if not path.is_file():
        raise FileNotFoundError(ref_str(path))
    key = (str(path), path.stat().st_mtime_ns)
    r = _lufs_cache.get(key)
    if r is None:
        x, sr = sc.read(decodable(path))
        v = ld.integrated_lufs(x, sr)
        pk = ld.sample_peak_db(x)
        r = _lufs_cache[key] = {"lufs": None if v is None else round(v, 2),
                                "peak_db": None if not np.isfinite(pk) else round(pk, 2)}
    return {"path": ref_str(path), **r}


_spec_cache: dict = {}


def spectrum_of(path: Path, n: int = 220) -> dict:
    """长时平均频谱（各声道功率平均，Welch），在 20 Hz–20 kHz 对数频点上做 1/6 倍频程平滑；单位 dB（相对值）。"""
    if not path.is_file():
        raise FileNotFoundError(ref_str(path))
    key = (str(path), path.stat().st_mtime_ns, n)
    if key not in _spec_cache:
        x, sr = sc.read(decodable(path))
        # 各声道分别算功率谱再平均：双耳文件先混成单声道会因耳间时差产生梳状假凹口
        f, pw = signal.welch(x, sr, nperseg=min(8192, max(256, len(x))), axis=0)
        pw = pw.mean(axis=1)
        fc = np.geomspace(20, min(20000, sr / 2 * 0.98), n)
        out = []
        for c in fc:
            sel = (f >= c * 2 ** (-1 / 12)) & (f <= c * 2 ** (1 / 12))
            v = pw[sel].mean() if sel.any() else np.interp(c, f, pw)
            out.append(10 * np.log10(v + 1e-20))
        _spec_cache[key] = {"f": [round(float(v), 2) for v in fc], "db": [round(float(v), 2) for v in out]}
    r = _spec_cache.get(key) or {}
    return {"path": ref_str(path), **r}


def analyze_one(path: Path, refs: dict) -> dict:
    key = (str(path), path.stat().st_mtime, json.dumps(refs, sort_keys=True))
    if key in _cache:
        return _cache[key]
    src = decodable(path)
    x, sr = wj.read_audio(src, "mix")
    r = wj.analyze(src, "mix")
    N = ref_profile("normal", refs["normal"])
    B = ref_profile("breathy", refs["breathy"])
    F = ref_profile("full", refs["full"])
    if N and B:
        r["whisper_score"] = round(wj.whisper_score(r, N["judge"], B["judge"]), 2)
    verdict = wj.verdict(r)
    tf = td.features_array(x, sr)
    dist = {}
    for k, P in (("normal", N), ("breathy", B), ("full", F)):
        if P:
            dist[k] = round(min(td.mfcc_dist(tf, rf) for rf in P["timbre"]), 2)
    act = wj.active_mask(x, sr, np.arange(len(r["_f0"])) * 0.005)
    res = {
        "path": rel(path),
        "name": path.name,
        "sr": sr,
        "duration": round(len(x) / sr, 2),
        "verdict": verdict,
        "voiced_ratio": r["voiced_ratio"],
        "per": {k.replace("per_", ""): r[k] for k in r if k.startswith("per_")},
        "whisper_score": r.get("whisper_score"),
        "f0_median": r["f0_median"],
        "hf_2_8k": r["hf_2_8k"],
        "formants": [round(float(v)) for v in tf["fm"]],
        "dist": dist,
        "spec": spectro(x, sr),
        "voicing": voicing_track(r["_f0"], np.arange(len(r["_f0"])) * 0.005, act, len(x) / sr),
    }
    _cache[key] = res
    return res


# --------------------------------------------------------------------------- #
# 空间化
# --------------------------------------------------------------------------- #
def field_of(fid: str) -> "sp.Field":
    if not re.fullmatch(r"[\w.-]+", str(fid or "")) or str(fid).startswith("."):   # 库名直接拼进路径，只认简单名字（核查 N2）
        raise ValueError("没有这个 HRTF 库：%s" % fid)
    d = ROOT / "data" / "hrir" / fid
    f = d / "field.npz"
    key = (fid, f.stat().st_mtime_ns if f.is_file() else 0)
    v = _field_cache.get(key)
    if v is None:
        _field_cache.clear() if len(_field_cache) > 6 else None
        v = _field_cache[key] = sp.Field.load(d)
    lt = d / "label.txt"   # 显示名：改它不改库指纹（field_info.json 算在指纹里，改了会让已有版本都显示「库文件已变」）
    if lt.is_file():
        v.info["label"] = lt.read_text(encoding="utf-8").strip() or v.info.get("label")
    return v


def hrir_resp(fid: str, az: float, el: float, dist: float | None) -> dict:
    """左栏小图：某个方位的左右耳幅频响应（1/6 倍频程平滑，以近耳 1 kHz 为 0 dB）和这个距离的扩散场曲线。"""
    F = field_of(fid)
    d = F.describe()
    el_in = float(el or 0.0)
    if not F.has_el:
        el = 0.0
    r = None if not d["dist_adjustable"] or dist is None else float(np.clip(dist, d["dists"][0], d["dists"][-1]))
    ir, _ = F.query(float(az), float(el), r)
    n = 4096
    fr = np.fft.rfftfreq(n, 1 / F.sr)
    P = np.abs(np.fft.rfft(ir, n, axis=1)) ** 2
    fc = np.geomspace(100, min(18000, F.sr / 2 * 0.95), 110)
    out = []
    for c in range(2):
        v = [P[c][(fr >= x * 2 ** (-1 / 12)) & (fr <= x * 2 ** (1 / 12))].mean() for x in fc]
        out.append(10 * np.log10(np.asarray(v) + 1e-20))
    k1 = int(np.argmin(np.abs(fc - 1000)))
    near = 0 if out[0][k1] > out[1][k1] else 1
    ref = out[near][k1]
    df = F.df_curve(r if r is not None else F.r_ref)
    dfc = np.interp(fc, df[0], df[1]).round(2).tolist() if df is not None else None
    # 这个距离实际可用的仰角（两档距离之间按较窄的一档）
    eff = None
    if F.has_el and d["dists"]:
        rr = r if r is not None else F.r_ref
        cov = d["coverage"]
        lo = max([c for c in cov if c["d"] <= rr + 1e-9] or cov[:1], key=lambda c: c["d"])
        hi = min([c for c in cov if c["d"] >= rr - 1e-9] or cov[-1:], key=lambda c: c["d"])
        rngs = [c["el"] for c in (lo, hi)]
        eff = None if any(x is None for x in rngs) else [max(x[0] for x in rngs), min(x[1] for x in rngs)]
    return {"f": fc.round(1).tolist(), "L": (out[0] - ref).round(2).tolist(), "R": (out[1] - ref).round(2).tolist(),
            "near": "L" if near == 0 else "R", "df": dfc, "dist": r, "el_in": el_in, "el_cover": eff,
            "el_clamped": bool(eff is not None and not (eff[0] - 1e-6 <= el_in <= eff[1] + 1e-6))}


_match_cache: dict = {}


def eq_refs() -> list[dict]:
    """可作对照 / EQ Match 参考的录音：data/ref 下含音频的文件夹。"""
    base = ROOT / "data" / "ref"
    out = []
    if base.is_dir():
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            fs = em.ref_files(d)
            if fs:
                out.append({"dir": rel(d), "name": d.name, "files": [f.name for f in fs]})
    return out


def eq_match_req(req: dict) -> dict:
    fid = str(req.get("bank") or "")
    if not fid.startswith("field_"):
        raise ValueError("EQ Match 需要 HRTF 场（KU100 / KEMAR），方位库不支持")
    files = [safe(p) for p in (req.get("files") or [])][:12]
    if not files:
        raise ValueError("先在左侧勾选要处理的音频，EQ Match 按它们的平均音色计算")
    ref = safe(str(req.get("ref") or ""))
    df = float(np.clip(float(req.get("df") or 0), 0, 1))
    max_db = float(np.clip(float(req.get("max_db") or 9), 3, 12))
    stamp = lambda p: (str(p), p.stat().st_mtime_ns) if p.exists() else (str(p), 0)
    key = (fid, tuple(stamp(f) for f in files), tuple(stamp(f) for f in em.ref_files(ref)), round(df, 3), max_db)
    r = _match_cache.get(key)
    if r is None:
        if len(_match_cache) > 8:
            _match_cache.clear()
        r = em.match([decodable(f) for f in files], ref, field_of(fid), df, 12.0, max_db)
        r["ref"]["files"] = [Path(f).name for f in r["ref"]["files"]]
        _match_cache[key] = r
    return {**r, "ref_dir": rel(ref)}


def ir_status() -> dict:
    """列出 data/hrir 下的 HRTF 场（field_*/field.npz：可调距离、仰角，支持动态路径）
    和方位库（bank*/ 目录，含 az_<角度>.wav）。"bank" 是本机自测的方位库，不随公开版提供。
    有 KU100 场时，不再单独列出同一数据转出的 bank_ku100_* 方位库（命令行仍可用）。"""
    import re

    base = ROOT / "data" / "hrir"
    fields = []
    if base.is_dir():
        for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("field_") and (p / "field.npz").is_file()):
            try:
                fields.append({"id": d.name, "kind": "field", **field_of(d.name).describe()})
            except Exception as e:  # 坏文件不影响其他库
                log(f"读取 {d.name} 失败：{e}")
    banks = []
    if base.is_dir():
        for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("bank")):
            angles = []
            for f in d.glob("az_*.wav"):
                m = re.match(r"az_([+-]?\d+(?:\.\d+)?)$", f.stem)
                if m:
                    angles.append(float(m.group(1)))
            if not angles:
                continue
            label = "实测方位库（bank）" if d.name == "bank" else d.name
            info = d / "bank_info.json"
            dist_m = None
            if info.is_file():
                try:
                    j = json.loads(info.read_text(encoding="utf-8"))
                    label = f"{j.get('label') or j.get('source', d.name)}（{j.get('distance_m', '?')} m）"
                    dist_m = float(j["distance_m"]) if j.get("distance_m") is not None else None
                except Exception:
                    pass
            if d.name.startswith("bank_ku100") and any(f["id"].startswith("field_ku100") for f in fields):
                continue
            banks.append({"id": d.name, "kind": "bank", "label": label, "angles": sorted(angles), "distance_m": dist_m})
    tones = [rel(f) for f in base.glob("*.wav") if "tone" in f.stem.lower() or "room" in f.stem.lower()] if base.is_dir() else []
    rt = ROOT / "data" / "room_tone"  # 放实录 / 开源底噪的地方（任意文件名）
    if rt.is_dir():
        tones += [rel(f) for f in sorted(rt.iterdir()) if f.suffix.lower() in (".wav", ".flac")]
    return {"ir": (base / "hrir_sim_ir.wav").is_file(), "banks": banks, "fields": fields, "room_tones": tones}


DEFAULT_BANKS = ("field_ku100_nf_3d_ext2", "field_ku100_nf_3d_ext", "field_ku100_nf_3d")   # 新剧本的默认 HRTF 库（和网页第一次打开时的选择一致）


def default_bank() -> str:
    """新建剧本用的库：推荐的 KU100 场优先，没有就用第一个装好的 HRTF 场；一个都没有时返回空字符串。"""
    base = ROOT / "data" / "hrir"
    for b in DEFAULT_BANKS:
        if (base / b / "field.npz").is_file():
            return b
    st = ir_status()
    return st["fields"][0]["id"] if st["fields"] else ""


def _bank_short(bank_id: str | None, legacy: bool) -> str:
    if legacy or not bank_id or bank_id == "bank":
        return "ir"   # 单个 IR / 本机自测的方位库
    if bank_id.startswith("field_"):
        m = re.match(r"field_ku100_nf_(\w+)$", bank_id)
        return f"ku{m.group(1)}" if m else re.sub(r"[^A-Za-z0-9]+", "", bank_id[6:])[:10]
    m = re.search(r"nf(\d+)", bank_id)
    return f"ku{m.group(1)}" if m else re.sub(r"[^A-Za-z0-9]+", "", bank_id.replace("bank_", ""))[:10]


def _safe_name(name: str) -> str:
    """文件名用：规则同 script.safe_name（保留名、控制字符），最长 120 字。"""
    return S.safe_name(name, 120, "untitled")


# --------------------------------------------------------------------------- #
# 不在剧本里的文件（处理所选、试听版本）：和剧本同一种配方，走同一个渲染与缓存（ss.ensure_render）
# --------------------------------------------------------------------------- #
LOOSE_DROP = ("note", "path_map")   # 只影响命名 / 按文件分配的界面项，不进配方


def loose_recipe(src_rel: str, o: dict, *, renderer: int | None = None, input_sha: str | None = None,
                 seeds: dict | None = None) -> dict:
    """一个文件 + 界面设置 → 和剧本同一种配方（规格「配方与更改记录」）。种子按文件名定，和以前的处理结果相同。"""
    src = safe(src_rel)
    st = {k: v for k, v in (o or {}).items() if k not in LOOSE_DROP}
    fp = S.fingerprint(src) if src.is_file() else {}
    if input_sha:   # 旧记录：按当时记下的输入内容
        fp = {**fp, "sha": input_sha}
    return {"format": S.RECIPE_FORMAT, "renderer": int(renderer or sc.RENDERER_VERSION),
            "input": {"path": rel(src), **fp}, "settings": st,
            "seeds": seeds or {"bed": int(zlib.crc32(src.stem.encode("utf-8"))), "room": sc.ROOM_SEED},
            "bank_fp": ss.bank_fp(st), **ss._aux_fields(st)}


def _result_json(rec: dict, key: str, meta: dict) -> dict:
    """处理结果旁边的 .json：配方本身 + 播放和拼接要读的几项（运动路径、时长、底噪……）。"""
    st = rec["settings"]
    ns = _options_ns(st)[0]
    fld = bool(ns.field or (ns.irbank and ns.path))
    return {"format": "whisper-pipeline/result", "key": key, "recipe": rec,
            "input": str(safe(rec["input"]["path"])), "options": st, "renderer": rec["renderer"], "seeds": rec["seeds"],
            "input_sha": (rec.get("input") or {}).get("sha"), "ir": meta.get("ir"), "side": ns.side,
            "az": ns.az if (ns.irbank and not fld) else None, "field": st.get("bank") if fld else None,
            "path": meta.get("path"), "duration": meta.get("duration"), "onsets": meta.get("onsets"), "render": meta.get("render"),
            "eq": meta.get("eq"), "room": meta.get("room"), "df_eq": meta.get("df_eq"), "room_ir": ns.room_ir,
            "bed_db": ns.bed_db, "room_tone": ns.room_tone, "bed_native": ns.bed_native, "attack_ms": ns.attack_ms,
            "release_ms": ns.release_ms, "level_db": ns.level_db, "level_by": ns.level_by if fld else None,
            "dist_atten": ns.dist_atten if fld else None, "peak_scaled": meta.get("peak_scaled"),
            "peak_scaled_db": meta.get("peak_scaled_db")}


def _copy_result(src: Path, dst: Path, rec: dict, key: str, meta: dict) -> None:
    """处理结果是成品：从缓存复制一份（之后缓存清理不碰它），旁边写配方。都是先写临时文件再替换。"""
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    S._write_atomic(dst.with_suffix(".json"), json.dumps(_result_json(rec, key, meta), ensure_ascii=False, indent=2))


def _side_key(wav: Path) -> str | None:
    try:
        return json.loads(wav.with_suffix(".json").read_text(encoding="utf-8")).get("key")
    except Exception:
        return None


def _result_suffix(st: dict, key: str, note: str | None) -> str:
    """输出名带上设置：<原名>__<位置>_<库>[_peq][_rm50][_df25][_nobed]_<配方指纹>[_备注]，便于在文件树里分辨。"""
    ns, fld, bank, path, legacy, az, el, dist, mode = _options_ns(st)
    if mode == "path":
        lab = _safe_name(path.label)[:16] if path and path.label else ""
        pos = "path" + (f"-{lab}" if lab else "")
    else:
        pos = ("R" if mode == "R" else "L") if mode in ("R", "L") else f"az{int(round(az)):+d}"
        if el:
            pos += f"_el{int(round(el)):+d}"
        if dist is not None:
            pos += f"_d{int(round(dist * 100)):03d}"
    suf = f"__{pos}_{_bank_short(bank['id'] if bank else None, legacy)}"
    if ns.eq:
        suf += "_peq"
    if ns.room > 0:
        suf += f"_rm{round(ns.room * 100)}" + ("s" if ns.room_ir == "synth" else "")
    if ns.comp > 0:
        suf += f"_eq{ns.comp:g}"
    if ns.df_eq > 0:
        suf += f"_df{round(ns.df_eq * 100)}"
    if ns.bed_db is None:
        suf += "_nobed"
    suf += "_" + key[:8]   # 配方指纹（输入内容、全部设置、种子、HRTF 库、渲染器版本）：任何一项变了名字一定变
    if note:
        suf += "_" + _safe_name(str(note))[:30]
    return suf


def save_result(src_rel: str, o: dict) -> dict:
    """「处理所选」的一个文件：按配方渲染（有缓存就直接用），复制到 out/space_ui/。同一文件同一套设置只留一份。"""
    src = safe(src_rel)
    if not src.is_file():
        raise ValueError(f"找不到 {src_rel}")
    rec = loose_recipe(rel(src), o)
    key = S.cache_key(rec)
    suf = _result_suffix(rec["settings"], key, o.get("note"))
    out, k = SPACE_OUT / f"{src.stem}{suf}.wav", 2
    while out.exists() and _side_key(out) != key:   # 名字被别的东西占用（例如手动放进来的同名文件）时加序号
        out, k = SPACE_OUT / f"{src.stem}{suf}_{k}.wav", k + 1
    if not out.exists():
        r = ss.ensure_render(rec, None)
        _copy_result(r["wav"], out, rec, r["key"], r["meta"])
    j = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    return {"input": src_rel, "output": rel(out), "path": j.get("path"), "duration": j.get("duration")}


def run_space(paths: list[str], o: dict) -> list[dict]:
    """处理所选。path_map（文件 → 路径）存在时，每个文件用各自的路径（导入的多片段写作格式）。"""
    pm = o.get("path_map") or {}
    res = []
    for p in paths:
        oo = {**o, "path": pm.get(p) or o.get("path")} if (o.get("mode") == "path" and pm) else o
        res.append(save_result(p, oo))
    if res:
        threading.Thread(target=ss.enforce_cap, daemon=True).start()
    return res


def _options_ns(o: dict, inputs: list[str] | None = None, out_dir: Path | None = None) -> tuple:
    """界面设置（buildOptions 的结果，也是配方里的 settings）→ space_chain 的参数。返回 (ns, fld, bank, path, legacy, az, el, dist, mode)。"""
    st = ir_status()
    bank_id = o.get("bank") or ""
    fld = next((f for f in st["fields"] if f["id"] == bank_id), None)
    bank = fld or next((b for b in st["banks"] if b["id"] == bank_id), None)
    mode = o.get("mode", "az")
    az = float(o.get("az", 90) if o.get("az") is not None else 90)
    # 拟合的单个 IR（hrir_sim_ir.wav，本机自测，不随公开版提供）只在明确选了「bank」、或者除了它什么库都没有时才用；
    # 没选库不再悄悄落到它上面（以前空的 bank 会这样，换到没有这个文件的环境就报错）
    has_lib = bool(st["fields"] or [b for b in st["banks"] if b["id"] != "bank"])
    own = (bank is not None and bank["id"] == "bank") or (bank is None and not bank_id and not has_lib)
    if mode == "az" and own and st["ir"] and abs(abs(az) - 90) < 0.5:
        mode = "R" if az > 0 else "L"   # 没有方位数据的库（本机自测的单个 IR）：±90° 就是左右耳侧
    legacy = mode in ("R", "L") and own and st["ir"]
    if not legacy and bank is None:   # ScriptError：渲染剧本时原样报出来，不被说成「音频读不了」
        if bank_id:
            raise S.ScriptError(f"找不到 HRTF 库「{bank_id}」：data/hrir/ 下没有这个文件夹"
                                "（KEMAR 库不在公开仓库里，要从 Releases 另外下载，解压到 data/hrir/）。换一个库，或把它放回去")
        if not has_lib:
            raise S.ScriptError("data/hrir/ 下没有可用的 HRTF 库（field_*/field.npz）")
        raise S.ScriptError("没有选 HRTF 库：在 HRIR 库的下拉框里选一个（剧本在「整段设置」里改）")
    if mode in ("R", "L") and not legacy:  # 公开 HRTF 库：左右耳侧 = ±90°
        az = 90.0 if mode == "R" else -90.0
    dist = el = None
    path = None
    if fld:
        if fld["dist_adjustable"] and o.get("dist") not in (None, ""):
            dist = float(np.clip(float(o["dist"]), fld["dists"][0], fld["dists"][-1]))
        if fld["has_el"] and o.get("el") not in (None, ""):
            el = float(np.clip(float(o["el"]), *fld["el_range"]))
    if mode == "path":
        if legacy or bank is None:
            raise ValueError("动态路径需要 HRTF 场或方位库")
        pj = o.get("path") or {}
        path = sp.Path3(pj, {"az": az, "el": el or 0.0, "dist": dist})  # 校验
        if not (fld and fld["dist_adjustable"]):
            for k in path.keys:
                k["dist"] = None
        if not (fld and fld["has_el"]):
            for k in path.keys:
                k["el"] = 0.0
    ns = SimpleNamespace(
        inputs=list(inputs or []),
        out=str(out_dir or SPACE_OUT),
        ir=str(ROOT / "data" / "hrir" / "hrir_sim_ir.wav"),
        side="L" if (legacy and mode == "L") else "R",
        irbank=None if (legacy or fld) else str(ROOT / "data" / "hrir" / bank["id"]),
        field=str(ROOT / "data" / "hrir" / fld["id"]) if fld else None,
        dist=dist,
        el=el or 0.0,
        path=path.to_json() if path else None,
        level_by="actual" if o.get("level_by") == "actual" else "near",
        dist_atten=max(0.0, min(1.0, float(o.get("dist_atten", 1.0) if o.get("dist_atten") is not None else 1.0))),
        az=az,
        channel="mix",
        attack_ms=float(o.get("attack_ms", 10)),
        release_ms=float(o.get("release_ms", 40)),
        comp=float(o.get("comp", 0)),  # 旧的「补偿 EQ」：界面已改为 EQ 里的「按参考匹配」，这里只为旧调用保留
        comp_max_db=4.0,
        df_eq=float(np.clip(float(o.get("df_eq") or 0), 0, 1)) if fld else 0.0,
        df_max_db=12.0,
        bed_db=None if o.get("bed") == "off" else float(o.get("bed_db", 55)),
        bed_native=False,   # 「按文件原电平叠加」12-03 移除：底噪一律按比语音低多少 dB（音频核查 P1-6）
        room_tone=str(safe(o["room_tone"])) if o.get("room_tone") else None,
        level_db=float(o["level_db"]) if o.get("level_db") not in (None, "", "off") else None,
        eq=peq.clean(o.get("eq")) if o.get("eq_on", True) else [],
        room=max(0.0, min(1.0, float(o.get("room", 0) or 0))),
        room_ir=o.get("room_ir") if o.get("room_ir") in sc.ROOM_IR_CHOICES else sc.ROOM_IR_DEFAULT,   # 缺这一项（旧剧本 / 旧配方）= 实测办公室
        room_dist=(bank or {}).get("distance_m") if not fld else None,   # 单距离方位库：近距离权重用库的测量距离
        suffix="",
    )
    if fld:
        ns.field_obj = field_of(fld["id"])
    vol = o.get("vol")
    ns.options = {k: v for k, v in o.items() if k not in ("note", "path_map")}
    ns.vol = vol if isinstance(vol, list) else None
    return ns, fld, bank, path, legacy, az, el, dist, mode


MEM_BASE_MB, MEM_PER_SEC_MB = 140, 7   # 文件模式空间化的内存：约 140 MB + 每秒音频 7 MB（容器实测）


def mem_available() -> tuple[int | None, int | None]:
    """本机可用 / 总内存（字节）。Windows 用系统调用，Linux 读 /proc/meminfo；拿不到时返回 None。"""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullAvailPhys), int(m.ullTotalPhys)
            return None, None
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) * 1024
        return info.get("MemAvailable"), info.get("MemTotal")
    except Exception:
        return None, None



def proc_rss() -> int | None:
    """后台程序自己占用的物理内存（字节）。Windows 用 GetProcessMemoryInfo，Linux 读 /proc/self/statm。"""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            if fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return int(c.WorkingSetSize)
            return None
        import os
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None


def _nbytes(o, depth: int = 0) -> int:
    """缓存里大致占了多少（只数 numpy 数组和字符串，往下最多 4 层）。"""
    if isinstance(o, np.ndarray):
        return int(o.nbytes)
    if depth > 4:
        return 0
    if isinstance(o, dict):
        return sum(_nbytes(v, depth + 1) for v in list(o.values()))
    if isinstance(o, (list, tuple)):
        return sum(_nbytes(v, depth + 1) for v in list(o)) + (8 * len(o) if depth else 0)
    if isinstance(o, str):
        return len(o)
    d = getattr(o, "__dict__", None)
    return sum(_nbytes(v, depth + 1) for v in list(d.values())) if isinstance(d, dict) else 0


MEM_WARN_SHARE, MEM_LOW_FREE = 0.25, 0.10   # 后台占本机内存 ≥ 25%，或整台电脑剩余 < 10% 时提醒


def _mem_parts() -> list[dict]:
    return [
        {"k": "bank", "label": "已加载的 HRIR 库", "n": len(_field_cache), "bytes": _nbytes(_field_cache)},
        {"k": "audio", "label": "分析、波形、响度缓存", "n": len(_cache) + len(_ref_cache) + len(_spec_cache) + len(_lufs_cache) + len(_env_cache),
         "bytes": sum(_nbytes(c) for c in (_cache, _ref_cache, _spec_cache, _lufs_cache, _env_cache))},
        {"k": "bed", "label": "底噪缓存", "n": len(ss._BED), "bytes": _nbytes(ss._BED)},
    ]


def mem_status() -> dict:
    rss = proc_rss()
    avail, total = mem_available()
    warn = []
    if rss and total and rss >= MEM_WARN_SHARE * total:
        warn.append("share")
    if avail is not None and total and avail < MEM_LOW_FREE * total:
        warn.append("low")
    return {"rss": rss, "avail": avail, "total": total, "warn": warn, "parts": _mem_parts(),
            "share": MEM_WARN_SHARE, "low": MEM_LOW_FREE}


PICKED: dict = {}   # 令牌 → 你在系统窗口里亲手选的文件夹（网页只拿令牌，不能自己塞路径进来）
PICK_TTL = 3600     # 令牌一小时后失效（核查 #14）：选完一直不用的，过后要重新选
_PICK_TIME: dict = {}


def _pick_put(store: dict, tok: str, val) -> None:
    now = time.time()
    for k in [k for k, t in _PICK_TIME.items() if now - t > PICK_TTL]:   # 顺手清掉过期的
        _PICK_TIME.pop(k, None)
        PICKED.pop(k, None)
        PICKED_FILES.pop(k, None)
    store[tok] = val
    _PICK_TIME[tok] = now


def picked_dir(tok) -> str | None:
    tok = str(tok or "")
    return PICKED.get(tok) if time.time() - _PICK_TIME.get(tok, 0) <= PICK_TTL else None


def picked_files(tok) -> list | None:
    tok = str(tok or "")
    return PICKED_FILES.get(tok) if time.time() - _PICK_TIME.get(tok, 0) <= PICK_TTL else None
_PICK_LOCK = threading.Lock()
_PICK_TK = r"""
import sys, tkinter as tk, tkinter.filedialog as fd
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True); r.update()
p = fd.askdirectory(parent=r, initialdir=sys.argv[1] or None, title="选择要加入的音频文件夹", mustexist=True)
sys.stdout.buffer.write((p or "").encode("utf-8"))
"""
_PICK_PS = (r"[Console]::OutputEncoding=[Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
            r"$f=New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description='选择要加入的音频文件夹'; $f.ShowNewFolderButton=$false; "
            r"if($env:WP_PICK_START){$f.SelectedPath=$env:WP_PICK_START}; $t=New-Object System.Windows.Forms.Form -Property @{TopMost=$true}; "
            r"if($f.ShowDialog($t) -eq 'OK'){ $f.SelectedPath }")


def pick_folder(start: str = "") -> dict:
    """弹出系统的选文件夹窗口（置顶）：先用 Python 自带的 tkinter，不行再用 PowerShell。
    返回 {token, path, name, rel}；取消时 {cancel: true}。测试时可用环境变量 WP_PICK_FOLDER 代替弹窗。"""
    if not _PICK_LOCK.acquire(blocking=False):
        return {"error": "选文件夹的窗口已经开着（可能在别的窗口后面）"}
    try:
        st = start if start and Path(start).is_dir() else str(ROOT)
        fake = os.environ.get("WP_PICK_FOLDER")
        if fake is not None:
            got = fake
        else:
            got, err = None, ""
            try:
                r = subprocess.run([sys.executable, "-c", _PICK_TK, st], capture_output=True, timeout=1800)
                if r.returncode == 0:
                    got = r.stdout.decode("utf-8", "replace").strip()
                else:
                    err = r.stderr.decode("utf-8", "replace")[-300:]
            except Exception as e:   # noqa: BLE001
                err = str(e)
            if got is None and os.name == "nt":
                try:
                    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", _PICK_PS], capture_output=True, timeout=1800,
                                       env={**os.environ, "WP_PICK_START": st})   # 起始路径走环境变量：-Command 后面的参数会被拼进命令里执行（核查 #14）
                    got = r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else None
                    err = err or r.stderr.decode("utf-8", "replace")[-300:]
                except Exception as e:   # noqa: BLE001
                    err = err or str(e)
            if got is None:
                return {"error": "这台电脑上弹不出选文件夹的窗口" + (f"（{err.strip().splitlines()[-1]}）" if err.strip() else "")
                        + "；可以把文件夹拖进时间线，或在「文件」栏里右键项目里的文件夹"}
        if not got:
            return {"cancel": True}
        d = Path(got).expanduser().resolve()
        if not d.is_dir():
            return {"error": f"找不到文件夹：{got}"}
        tok = hashlib.sha1(f"{d}|{time.time()}".encode("utf-8")).hexdigest()[:16]
        _pick_put(PICKED, tok, str(d))
        try:
            rel_ = rel(d)
        except Exception:
            rel_ = None
        return {"token": tok, "path": str(d), "name": d.name, "rel": rel_}
    finally:
        _PICK_LOCK.release()


_PICK_TK_FILES = r"""
import sys, tkinter as tk, tkinter.filedialog as fd
r = tk.Tk(); r.withdraw(); r.attributes("-topmost", True); r.update()
ps = fd.askopenfilenames(parent=r, initialdir=sys.argv[1] or None, title="选择要加入的音频文件",
                         filetypes=[("音频", "*.wav *.flac *.mp3 *.ogg"), ("全部", "*.*")])
sys.stdout.buffer.write("\n".join(ps or ()).encode("utf-8"))
"""
_PICK_PS_FILES = (r"[Console]::OutputEncoding=[Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
                  r"$f=New-Object System.Windows.Forms.OpenFileDialog; $f.Title='选择要加入的音频文件'; $f.Multiselect=$true; "
                  r"$f.Filter='音频|*.wav;*.flac;*.mp3;*.ogg|全部|*.*'; if($env:WP_PICK_START){$f.InitialDirectory=$env:WP_PICK_START}; "
                  r"$t=New-Object System.Windows.Forms.Form -Property @{TopMost=$true}; if($f.ShowDialog($t) -eq 'OK'){ $f.FileNames -join [char]10 }")
PICKED_FILES: dict = {}   # 令牌 → 你在系统窗口里亲手选的文件


def pick_files(start: str = "") -> dict:
    """「加入… → 音频文件…」：弹出系统的选文件窗口（可以多选），拿到本机路径，按设置原地使用或拷进项目。
    返回 {token, n, names}；取消 {cancel: true}；弹不出窗口时 {error}（网页就改用浏览器的选文件，只能拷贝）。
    测试时可用环境变量 WP_PICK_FILES（多个路径用换行分开）代替弹窗。"""
    if not _PICK_LOCK.acquire(blocking=False):
        return {"error": "选文件的窗口已经开着（可能在别的窗口后面）"}
    try:
        st = start if start and Path(start).is_dir() else str(ROOT)
        fake = os.environ.get("WP_PICK_FILES")
        if fake is not None:
            got = fake
        else:
            got = None
            try:
                r = subprocess.run([sys.executable, "-c", _PICK_TK_FILES, st], capture_output=True, timeout=1800)
                if r.returncode == 0:
                    got = r.stdout.decode("utf-8", "replace").strip()
            except Exception:   # noqa: BLE001
                pass
            if got is None and os.name == "nt":
                try:
                    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", _PICK_PS_FILES], capture_output=True, timeout=1800,
                                       env={**os.environ, "WP_PICK_START": st})   # 起始路径走环境变量，不拼进命令
                    got = r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else None
                except Exception:   # noqa: BLE001
                    pass
            if got is None:
                return {"error": "这台电脑上弹不出选文件的窗口"}
        ps = [Path(x.strip()).expanduser().resolve() for x in got.splitlines() if x.strip()]
        ps = [p for p in ps if p.is_file()]
        if not ps:
            return {"cancel": True}
        tok = hashlib.sha1(f"{ps[0]}|{len(ps)}|{time.time()}".encode("utf-8")).hexdigest()[:16]
        _pick_put(PICKED_FILES, tok, [str(p) for p in ps])
        return {"token": tok, "n": len(ps), "names": [p.name for p in ps[:20]]}
    finally:
        _PICK_LOCK.release()


def mem_release() -> dict:
    """只丢后台内存里的缓存（下次用到时重新读入），不删任何文件。"""
    import gc
    before = proc_rss()
    with _lock:
        for c in (_field_cache, _cache, _ref_cache, _spec_cache, _lufs_cache, _env_cache, _match_cache, ss._BED):
            c.clear()
    gc.collect()
    try:
        if sys.platform == "win32":   # 把释放的页还给系统，任务管理器里马上看得到
            import ctypes
            ctypes.windll.kernel32.SetProcessWorkingSetSize(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
    except Exception:
        pass
    return {**mem_status(), "before": before}

def audio_seconds(path: Path) -> float | None:
    """只读文件头取时长（不解码整个文件）；读不了的格式返回 None。"""
    if path.suffix.lower() == ".wav":   # 直接读 RIFF 头：fmt 的每秒字节数 + data 的长度（32 位浮点 WAV 也行）
        try:
            with open(path, "rb") as fh:
                h = fh.read(12)
                if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
                    rate = None
                    while True:
                        ch = fh.read(8)
                        if len(ch) < 8:
                            break
                        cid, n = ch[:4], int.from_bytes(ch[4:], "little")
                        if cid == b"fmt ":
                            rate = int.from_bytes(fh.read(n)[8:12], "little")
                            if n & 1:
                                fh.seek(1, 1)
                        elif cid == b"data":
                            return n / rate if rate else None
                        else:
                            fh.seek(n + (n & 1), 1)
        except Exception:
            pass
    try:
        import soundfile as sf

        i = sf.info(str(path))
        return float(i.frames) / float(i.samplerate) if i.samplerate else None
    except Exception:
        return None


def mem_check(paths: list[str]) -> dict:
    """处理前的内存估算：每个文件的时长和估计需要的内存，以及本机可用内存。只用来提示。"""
    avail, total = mem_available()
    files = []
    for f in paths:
        try:
            p = safe(f)
        except Exception:
            continue
        d = audio_seconds(p) if p.is_file() else None
        files.append({"path": f, "dur": d, "est": None if d is None else int((MEM_BASE_MB + MEM_PER_SEC_MB * d) * 2**20)})
    ests = [x["est"] for x in files if x["est"]]
    return {"avail": avail, "total": total, "files": files, "max_est": max(ests) if ests else None}


def envelope_of(path: Path, n: int = 900) -> dict:
    """时间轴用的包络：n 个点的 RMS（dB，相对峰值，夹到 -60）。"""
    if not path.is_file():
        raise FileNotFoundError(ref_str(path))
    key = (str(path), path.stat().st_mtime_ns, n)
    if key not in _env_cache:
        x, sr = sc.read(decodable(path))
        m = x.mean(axis=1)
        h = max(1, len(m) // n)
        k = len(m) // h
        e = np.sqrt(np.mean(m[: k * h].reshape(k, h) ** 2, axis=1) + 1e-20)
        db = 20 * np.log10(e / (e.max() + 1e-20))
        if len(_env_cache) > 64:
            _env_cache.clear()
        _env_cache[key] = {"dur": round(len(m) / sr, 4), "env": [round(float(max(v, -60.0)), 1) for v in db]}
    r = _env_cache.get(key) or {}
    return {"path": ref_str(path), **r}


OPEN_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".json", ".jsonl", ".txt", ".md", ".csv", ".list", ".lrc"}   # 可以用关联程序直接打开的


def open_in_os(path: str, reveal: bool = False) -> str:
    """用系统程序打开项目内的文件或文件夹（Windows：资源管理器 / 默认播放器）。reveal = 在文件夹中显示并选中文件。
    只接受项目目录内的路径；服务只监听 127.0.0.1。"""
    import os
    import subprocess

    q = Path(str(path or "."))
    if q.is_absolute():   # 项目外的只接受导出文件夹（设置里改过导出位置时）
        p, er = q.resolve(), export_root().resolve()
        if p != er and er not in p.parents:
            raise PermissionError("项目外只能打开导出文件夹")
    else:
        p = safe(path or ".")
    if not p.exists() and p.resolve() == export_root().resolve():   # 导出文件夹还没导出过东西时不存在：建好再打开
        p.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        raise FileNotFoundError(f"不存在：{path}")
    if p.is_file() and p.suffix.lower() not in OPEN_EXTS:   # 不认识的文件类型（.bat、.exe……）不直接运行，只在文件夹里显示（核查 #14）
        reveal = True
    if sys.platform == "win32":
        if reveal and p.is_file():
            subprocess.Popen(f'explorer /select,"{p}"')
        else:
            os.startfile(str(p))  # noqa: S606（文件夹 → 资源管理器，文件 → 关联程序）
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if reveal else ["open", str(p)])
    else:
        import shutil

        if not shutil.which("xdg-open"):
            raise RuntimeError("这个系统上没有 xdg-open，无法调用系统程序打开")
        subprocess.Popen(["xdg-open", str(p.parent if reveal and p.is_file() else p)])
    return ref_str(p) if p != ROOT else "."


def motion_info(rel_path: str) -> dict:
    p = decodable(safe(rel_path))
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _info_cache:
        if len(_info_cache) > 256:
            _info_cache.clear()
        _info_cache[key] = mo.audio_info(p)
    return {**_info_cache[key], "file": Path(rel_path).name, "stem": Path(rel_path).stem, "rel": rel_path}


def motion_field(bank_id: str) -> dict | None:
    st = ir_status()
    f = next((x for x in st["fields"] if x["id"] == bank_id), None)
    if f:
        return f
    b = next((x for x in st["banks"] if x["id"] == bank_id), None)
    return {"label": b["label"], "dists": [], "dist_adjustable": False, "has_el": False, "el_range": [0, 0]} if b else None


def motion_compile(req: dict) -> dict:
    doc = req.get("doc")
    notes = []
    if doc is None:
        try:
            doc, notes = mo.extract_doc(str(req.get("text") or ""))
        except mo.MotionError as e:
            return {"ok": False, "parse_error": str(e), "errors": [], "warnings": [], "ignored": [],
                    "feedback": "你上一次给的写作格式 JSON 不是合法的 JSON，导入失败：\n\n" + str(e) +
                    "\n\n请修正后输出完整的 JSON（标准 JSON：英文双引号、不要注释、不要末尾逗号），放在一个 ```json 代码块里。"}
    files = [f for f in (req.get("files") or []) if f]
    infos = [motion_info(f) for f in files]
    field = motion_field(str(req.get("bank") or ""))
    if isinstance(doc, dict) and not mo.is_native(doc):   # 原生路径不走写作格式校验
        def info_for(i, c):
            if len(infos) == 1 and len(mo._clips_or_single(doc)) == 1:
                return infos[0]
            return next((x for x in infos if mo._match(str(c.get("match") or "*"), x["stem"])), None)
        chk = mo.validate_doc(doc, info_for, field)
        if chk["errors"]:
            return {"ok": False, **chk, "feedback": mo.feedback_for_ai(chk)}
    r = mo.compile_doc(doc, infos, motion_field(str(req.get("bank") or "")), float(req.get("duration") or 10.0))
    rel_of = {i["file"]: i["rel"] for i in infos}
    for x in r["results"]:
        x["rel"] = rel_of.get(x["file"], "")
    r["unmatched"] = [rel_of.get(f, f) for f in r["unmatched"]]
    r["infos"] = [{"rel": i["rel"], "duration": i["duration"], "phrases": i["phrases"]} for i in infos]
    if not r["results"] and not r.get("native"):
        r.update(motion_candidates(doc))
    r["ok"] = True
    r["notes"] = notes
    return r


def motion_candidates(doc: dict) -> dict:
    """写作格式按文件分配、但所选文件一个都没对上时：列出各片段，并在项目里找名字能对上的原始音频（按文件夹分组）。"""
    clips = [c for c in (doc.get("clips") or []) if isinstance(c, dict)]
    pats = [str(c.get("match") or "").strip() for c in clips]
    pats = [p for p in pats if p not in ("", "*")]
    skip = {rel(SPACE_OUT), rel(SEQ_OUT), "out/scripts", "out/preview"}  # 已经空间化过的输出不再套路径
    groups: dict[str, list[str]] = {}
    if pats:
        for f in tree():
            if f["dir"] in skip or any(f["dir"].startswith(d + "/") for d in skip):
                continue
            stem = Path(f["name"]).stem
            if any(mo._match(p, stem) for p in pats):
                groups.setdefault(f["dir"], []).append(f["path"])
    cand = sorted(({"dir": d, "files": v, "clips": sorted({p for p in pats if any(mo._match(p, Path(x).stem) for x in v)})}
                   for d, v in groups.items()), key=lambda g: (-len(g["clips"]), -len(g["files"]), g["dir"]))
    return {"clips": [{"match": c.get("match"), "label": c.get("label") or ""} for c in clips], "candidates": cand[:6]}


def list_motion_docs() -> list[dict]:
    out = []
    if MOTION_DIR.is_dir():
        for f in sorted(MOTION_DIR.glob("*.json")):
            try:
                out.append({"name": f.stem, "doc": json.loads(f.read_text(encoding="utf-8"))})
            except Exception:
                pass
    return out


def list_paths() -> list[dict]:
    out = []
    if PATHS_DIR.is_dir():
        for f in sorted(PATHS_DIR.glob("*.json")):
            try:
                out.append({"name": f.stem, "path": json.loads(f.read_text(encoding="utf-8"))})
            except Exception:
                pass
    return out


def preset_of(name: str) -> dict | None:
    """「我的预设」（data/paths/名字.json）：只存动作（关键帧 + 时间基准）。"""
    f = PATHS_DIR / f"{_safe_name(str(name))[:60]}.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def delete_path(name: str) -> bool:
    f = PATHS_DIR / f"{_safe_name(str(name))[:60]}.json"
    if f.is_file():
        f.unlink()
        return True
    return False


def vocab_keys(req: dict) -> dict:
    """词表动作 → 关键帧（单文件模式的「套用」用；剧本里直接走 script 的 vocab）。"""
    from engine import vocab as V
    from engine import motion as mo
    spec = V.normalize(req.get("spec") or {}, req.get("base") or None)
    dur = float(req.get("duration") or 4.0)
    b = V.build(spec, dur)
    if "static" in b:
        st = b["static"]
        return {"spec": spec, "label": V.describe(spec), "keys": [{"t": 0.0, "az": st["az"], "el": st["el"], "dist": st["dist"], "ease": "ease"}]}
    info = {"duration": dur, "file": "preset", "segments": [[0.0, dur]]}
    field = motion_field(str(req.get("bank") or ""))
    path, warns = mo.compile_clip(b["clip"].get("keys"), info, "upright", "head", field, b["clip"].get("sway"), b["label"])
    return {"spec": spec, "label": V.describe(spec), "keys": path.get("keys"), "sway": path.get("sway"), "warnings": warns}


def save_path(name: str, obj: dict) -> str:
    sp.Path3(obj)  # 校验
    nm = _safe_name(name)[:60]
    PATHS_DIR.mkdir(parents=True, exist_ok=True)
    (PATHS_DIR / f"{nm}.json").write_text(json.dumps({**obj, "label": obj.get("label") or nm}, ensure_ascii=False, indent=2), encoding="utf-8")
    return nm


CLEAR_TARGETS = {  # 设置页可以清空的文件夹（只动这些文件夹里的内容）。media/（用户素材）不在这里，工具不自动删
    "space": (SPACE_OUT, "空间化结果"),
    "preview": (PREVIEW_OUT, "试听版本"),
}


def outputs_info(target: str = "space") -> dict:
    if target not in CLEAR_TARGETS:
        raise ValueError(f"不认识的目录：{target}")
    d, label = CLEAR_TARGETS[target]
    n = b = 0
    if d.is_dir():
        for f in d.rglob("*"):
            if f.is_file():
                n += 1
                b += f.stat().st_size
    return {"target": target, "label": label, "dir": str(d.relative_to(ROOT)).replace("\\", "/"), "count": n, "bytes": b}


def _exists_rel(f: str) -> bool:
    try:
        return safe(f).is_file()
    except Exception:
        return False


def outputs_all() -> dict:
    return {"dirs": [outputs_info(k) for k in CLEAR_TARGETS], **outputs_info("space")}


def _used_paths() -> set[Path]:
    """所有剧本正在用的文件（句子的音频和备选、底噪）的真实路径。"""
    return {p.resolve() for p in (media_path(f) for f in ss.used_files()) if p is not None}


def _guard_paths(items: list[Path], roots: list[Path], used: set[Path] | None = None) -> tuple[list[Path], list[Path]]:
    """删除 / 移到回收站 / 改名之前的统一检查（核查 #03 #04 #15）：
    - 每一项的真实路径都在 roots 之一里面，路径上（roots 以下）没有链接 / 联接点；有一项不合格就整批不动、报错；
    - used（剧本正在用的文件）里的跳过不动。返回 (可以动的, 跳过的)。"""
    rr = [(Path(os.path.abspath(r)), r.resolve()) for r in roots]
    for ra, rv in rr:   # 允许的文件夹本身也不能是链接 / 联接点（核查 B03）：项目根目录以下的部分按写法和按真实路径要一样
        try:
            same = os.path.normcase(str(ra.relative_to(Path(os.path.abspath(ROOT))))) == os.path.normcase(str(rv.relative_to(ROOT.resolve())))
        except ValueError:
            same = False
        if not same:
            raise ValueError(f"{ra.name} 不在项目里或经过链接，这一批文件都没有动")
    ok, skipped = [], []
    for p in items:
        a = Path(os.path.abspath(p))
        r = p.resolve()
        base = next(((ra, rv) for ra, rv in rr if rv == r or rv in r.parents), None)
        if base is None:
            raise ValueError(f"{p.name} 不在允许的文件夹里，这一批文件都没有动")
        try:   # 路径在 roots 以下的部分不能经过链接：按写法算的相对路径要和按真实路径算的一样
            same = os.path.normcase(str(a.relative_to(base[0]))) == os.path.normcase(str(r.relative_to(base[1])))
        except ValueError:
            same = False
        if not same or p.is_symlink():
            raise ValueError(f"{p.name} 是链接或经过链接，这一批文件都没有动")
        if used and (r in used or (p.is_dir() and any(r in u.parents for u in used))):
            skipped.append(p)
        else:
            ok.append(p)
    return ok, skipped


def _recycle_windows(paths: list[Path]) -> None:
    """Windows：用 SHFileOperationW 移到回收站（可从回收站恢复）。失败就报错，不做永久删除。"""
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
    src = "\0".join(os.path.abspath(p) for p in paths) + "\0\0"   # 不 resolve：是链接时只动链接本身，绝不动它指向的东西
    op = SHFILEOPSTRUCTW(None, FO_DELETE, src, None, FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI, False, None, None)
    r = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if r != 0 or op.fAnyOperationsAborted:
        raise RuntimeError(f"移到回收站失败（代码 {r}），文件没有动")


_UPLOAD_LOCK = threading.Lock()


def _media_sub(sub: str) -> str:
    """media/ 下的子文件夹名（剧本名）：去掉 Windows 不允许的字符、保留名后面加 _。"""
    sub = re.sub(r'[\\/:*?"<>|]+', "_", sub).strip(" .") or "剧本"
    if sub.split(".")[0].upper() in S._WIN_RESERVED:
        sub += "_"
    return sub


def comp_write(sub: str, base: str, y: np.ndarray, sr: int) -> str:
    """拼接的结果：media/<剧本名>/<base>_wpseq1.wav、_wpseq2…，先占名（只新建）再写，绝不覆盖已有文件。返回项目里的相对路径。"""
    d = UPLOAD_DIR / _media_sub(sub)
    with _UPLOAD_LOCK:
        d.mkdir(parents=True, exist_ok=True)
        for n in range(1, 10000):
            dst = d / f"{base}_wpseq{n}.wav"
            try:
                open(dst, "xb").close()
                break
            except FileExistsError:
                continue
        else:
            raise ValueError(f"拼接结果的编号用完了：{base}")
    try:
        sc.write(dst, y, sr)
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    return rel(dst)


def comp_info(path: Path) -> dict:
    """拼接模式的一遍：包络（画波形）+ 按停顿切出的短句块（只作参考底纹）。"""
    x, sr = sc.read(decodable(path))
    return {**envelope_of(path, 1200), "sr": sr, "ch": int(x.shape[1]), "phrases": mo.phrases(x, sr)}


def _clean_fname(name: str) -> str:
    """上传的文件名：Windows 不允许的字符（含冒号）换成 _、去掉控制字符和首尾的空格和点；空格等其他字符保留。"""
    n = re.sub(r'[\\/:*?"<>|]', "_", re.sub(r"[\x00-\x1f\x7f]", "", str(name))).rstrip(" .").lstrip(" ")
    return n or "upload.wav"


def upload_to(sub: str, name: str, body: bytes) -> dict:
    """拷进项目的音频（拖入的、或设置成「拷进项目」时加入的）：存到 media/<剧本名>/；内容和 media/ 里已有的文件相同就
    直接用那个（不再拷），同名但内容不同时加 _2、_3。"""
    import hashlib

    sub = _media_sub(sub)
    name = _clean_fname(name)   # 核查 N7：a.wav:b.wav 在 NTFS 上是 a.wav 的备用数据流；* ? 会直接报错
    stem, suf = Path(name).stem, Path(name).suffix
    if stem.split(".")[0].upper() in S._WIN_RESERVED:   # CON.wav 之类在 Windows 上建不出来
        stem += "_"
    d = UPLOAD_DIR / sub
    sha = hashlib.sha256(body).hexdigest()
    with _UPLOAD_LOCK:   # 查重、选名字、写入一起做：两个标签页同时传同名文件时不会互相覆盖（核查 #09）
        if UPLOAD_DIR.is_dir():
            for f in sorted(UPLOAD_DIR.rglob("*")):
                if f.is_file() and "_decoded" not in f.parts and f.stat().st_size == len(body) and S.fingerprint(f)["sha"] == sha:
                    return {"path": rel(f), "reused": True}
        d.mkdir(parents=True, exist_ok=True)
        for n in range(1, 10000):
            dst = d / (f"{stem}{suf}" if n == 1 else f"{stem}_{n}{suf}")
            try:
                with open(dst, "xb") as fh:   # 只新建，已有同名文件时换下一个名字，绝不覆盖
                    fh.write(body)
                break
            except FileExistsError:
                continue
        else:
            raise ValueError(f"同名文件太多：{name}")
    return {"path": rel(dst), "reused": False}


def _sha(p: Path) -> str:
    return S.fingerprint(p)["sha"]


def _copy_verified(src_root: Path, dst_root: Path, skip=lambda p: False) -> tuple[list[tuple[Path, Path]], list[str]]:
    """把 src_root 下的文件完整拷到 dst_root（保持子文件夹），逐个比对内容哈希。目标已有同内容文件时不再拷；
    目标有同名但内容不同的文件时不覆盖、记为问题。返回 ([(源, 目标)], [问题])。"""
    import shutil

    pairs, bad = [], []
    for f in sorted(src_root.rglob("*")):
        if not f.is_file() or skip(f):
            continue
        dst = dst_root / f.relative_to(src_root)
        if dst.is_file():
            if dst.stat().st_size != f.stat().st_size or _sha(dst) != _sha(f):
                bad.append(f"{rel(f)}：目标 {ref_str(dst)} 已有内容不同的文件")
                continue
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            if dst.stat().st_size != f.stat().st_size or _sha(dst) != _sha(f):
                bad.append(f"{rel(f)}：拷过去核对不一致")
                continue
        pairs.append((f, dst))
    return pairs, bad


def _remove_old(pairs: list[tuple[Path, Path]], root: Path) -> str:
    """核对通过后删旧文件（Windows 移到回收站），再删空文件夹。"""
    if not pairs:
        return "none"
    if sys.platform == "win32":
        mode = "recycle"
        for i in range(0, len(pairs), 200):   # 分批，命令行别太长
            _recycle_windows([a for a, _ in pairs[i:i + 200]])
    else:
        mode = "deleted"
        for a, _ in pairs:
            try:
                a.unlink()
            except OSError:
                pass
    for d in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
        try:
            d.rmdir()   # 只删空的
        except OSError:
            pass
    return mode


def migrate() -> dict:
    """启动时执行（可以重复执行）：
    1. out/ui_uploads/ → media/uploads/（_decoded 不迁移）：先完整拷贝、逐个核对内容，把剧本里的引用改成新位置（每个剧本一条
       「迁移：上传的音频移到 media/」），确认后旧文件移到回收站。改之前把 script.json / log.jsonl 备份到 archive/pre-media-<日期>/。
    2. out/scripts/ → exports/：同样先拷贝核对，再删旧的。
    旧配方（冻结快照）里的路径不改：media_path() 会把 out/ui_uploads/… 换到 media/uploads/…，再不行按 sha 找。"""
    report = {"uploads": 0, "exports": 0, "scripts": [], "problems": []}
    if OLD_UPLOAD_DIR.is_dir():
        dec = OLD_UPLOAD_DIR / "_decoded"
        pairs, bad = _copy_verified(OLD_UPLOAD_DIR, MEDIA_DIR / "uploads", skip=lambda f: dec in f.parents)
        report["problems"] += bad
        mp = {rel(a): rel(b) for a, b in pairs}
        if mp and not bad:
            stamp = time.strftime("%Y-%m-%d_%H%M%S")
            unopened = False
            for dd in sorted({p.parent for p in [*S.SCRIPTS_DIR.glob("*/script.json"), *S.SCRIPTS_DIR.glob("*/log.jsonl")]}):   # 只剩日志的剧本也算（核查 B03）
                try:
                    scr = S.open_script(dd.name)
                except Exception as e:   # noqa: BLE001
                    report["problems"].append(f"{dd.name}：打不开（{e}），旧的上传文件先留着，下次启动再试")
                    unopened = True
                    continue
                ch = []
                for sid, x in scr.sentences.items():
                    if x.get("file") in mp:
                        ch.append((["sentences", sid, "file"], mp[x["file"]]))
                    al = list(x.get("alts") or [])
                    na = [mp.get(a, a) for a in al]
                    if na != al:
                        ch.append((["sentences", sid, "alts"], na))
                bed = scr.state.get("bed") or {}
                if bed.get("tone") in mp:
                    ch.append((["bed", "tone"], mp[bed["tone"]]))
                if ch:
                    bk = ARCHIVE_DIR / f"pre-media-{stamp}" / dd.name
                    bk.mkdir(parents=True, exist_ok=True)
                    import shutil

                    for nm in ("script.json", "log.jsonl"):
                        if (dd / nm).is_file():
                            shutil.copy2(dd / nm, bk / nm)
                    with S.acting("system"):
                        scr.commit("迁移：上传的音频移到 media/", ch)
                    S.touch(scr)
                    report["scripts"].append(dd.name)
            for o, n in mp.items():   # 不在剧本里的试听版本按源文件路径分文件夹：跟着改名（版本里记的旧路径照旧能用）
                try:
                    od, nd = _ver_dir(o), _ver_dir(n)
                    if od.is_dir() and not nd.exists():
                        od.rename(nd)
                except Exception:   # noqa: BLE001
                    pass
            report["uploads"] = len(pairs)
            used = _used_paths()   # 剧本里还指着旧路径的（没改成功的）不删；有剧本打不开时整批都先留着
            rm = [] if unopened else [(a, b) for a, b in pairs if a.resolve() not in used]
            report["uploads_mode"] = _remove_old(rm, OLD_UPLOAD_DIR) if len(rm) == len(pairs) else "kept"
    if OLD_EXPORTS_DIR.is_dir() and any(OLD_EXPORTS_DIR.iterdir()):
        pairs, bad = _copy_verified(OLD_EXPORTS_DIR, EXPORTS_DIR)
        report["problems"] += bad
        if pairs and not bad:
            report["exports"] = len(pairs)
            used = _used_paths()   # 导出的文件被当成某句的音频加进剧本时不删
            report["exports_mode"] = "kept" if any(a.resolve() in used for a, _ in pairs) else _remove_old(pairs, OLD_EXPORTS_DIR)
    if report["uploads"] or report["exports"] or report["problems"]:
        log(f"迁移：上传的音频 {report['uploads']} 个 → media/uploads，导出 {report['exports']} 个文件 → exports/；"
            f"改了 {len(report['scripts'])} 个剧本" + (f"；有问题没动：{'；'.join(report['problems'][:5])}" if report["problems"] else ""))
    return report


def clear_outputs(target: str = "space") -> dict:
    """清空 out/space_ui 或 out/preview（只动那个文件夹里的内容；任何剧本正在用的文件都留下）。Windows 上移到回收站。"""
    import shutil

    info = outputs_info(target)
    base = CLEAR_TARGETS[target][0]
    if not base.is_dir():
        return {**info, "removed": 0, "mode": "none"}
    _guard_paths([], [base])   # 这个文件夹本身不能在项目外或经过链接（核查 20261202e）：枚举之前先查
    keep = _used_paths()   # 任何剧本正在用的文件都留下；有剧本读不了时整批不动（核查 B03）
    kept: list[str] = []

    def pick(d: Path) -> list[Path]:   # 剧本还在用的文件不动；整个文件夹都没被用到时整个移走
        out = []
        for q in d.iterdir():
            r = q.resolve()
            if q.is_dir() and any(k == r or r in k.parents for k in keep):
                out += pick(q)
            elif r in keep:
                kept.append(rel(q))
            else:
                out.append(q)
        return out
    items, _ = _guard_paths(pick(base), [base])   # 删之前再按统一的规则查一遍：都在这个文件夹里、不经过链接
    if not items:
        return {**info, "removed": 0, "mode": "none", "kept": kept}
    if sys.platform == "win32":
        _recycle_windows(items)
        mode = "recycle"
    else:
        for p in items:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        mode = "deleted"
    _lufs_cache.clear()
    _spec_cache.clear()
    return {**info, "removed": info["count"] - len(kept), "mode": mode, "kept": kept}


def _ver_dir(src_rel: str) -> Path:
    import hashlib

    src = safe(src_rel)
    h = hashlib.md5(rel(src).encode("utf-8")).hexdigest()[:8]
    return PREVIEW_OUT / f"{_safe_name(src.stem)[:40]}_{h}"


def _ver_upgrade(d: Path, vs: list[dict]) -> bool:
    """旧的试听版本（只存了界面设置和一个 WAV）→ 补上配方和缓存 key。原来的 WAV 还在就照旧播放它，不在了按配方重渲。"""
    changed = False
    for v in vs:
        if v.get("recipe") or not v.get("src"):
            continue
        side = {}
        if v.get("file"):
            try:
                side = json.loads((d / v["file"]).with_suffix(".json").read_text(encoding="utf-8"))
            except Exception:
                side = {}
        try:
            rec = loose_recipe(v["src"], dict(v.get("options") or {}), renderer=side.get("renderer") or 1,
                               input_sha=side.get("input_sha"), seeds=side.get("seeds"))
        except Exception:
            continue
        v["recipe"], v["key"] = rec, S.cache_key(rec)
        changed = True
    return changed


def _ver_index(d: Path) -> list[dict]:
    f = d / "versions.json"
    try:
        vs = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []
    except Exception:
        return []
    if _ver_upgrade(d, vs):
        _ver_save(d, vs)
    return vs


def _ver_meta(d: Path, meta: dict | None = None) -> dict:
    f = d / "meta.json"
    if meta is not None:
        d.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(meta), encoding="utf-8")
        return meta
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    except Exception:
        return {}


def _ver_save(d: Path, vs: list[dict]) -> None:
    S._write_atomic(d / "versions.json", json.dumps(vs, ensure_ascii=False, indent=1))


def _ver_out(d: Path, v: dict) -> Path:
    """这个版本现在播放哪个文件：旧版本原来的 WAV（还在的话），否则缓存里按配方算出的那个。"""
    if v.get("file") and (d / v["file"]).is_file():
        return d / v["file"]
    return ss._cache_dir(None) / f"{v.get('key')}.wav"


def _ver_public(d: Path, v: dict) -> dict:
    f = _ver_out(d, v)
    return {k: v[k] for k in ("n", "key", "src", "time", "summary", "star", "options", "path", "seconds") if k in v} | {
        "output": rel(f), "wav": f.is_file()}


def _ver_files(d: Path, drop: list[dict], keep_dirs: dict[Path, list[dict]] | None = None) -> list[Path]:
    """删掉这些版本时可以一起删的文件：旧版本的 WAV 和 .json；缓存里只有它们用到的 WAV / A 级。别的试听版本还在用的不删。"""
    used: set[str] = set()
    dropped = {id(v) for v in drop}
    dirs = keep_dirs or {}
    for dd in ([x for x in PREVIEW_OUT.iterdir() if x.is_dir()] if PREVIEW_OUT.is_dir() else []):
        for v in dirs.get(dd) if dd in dirs else _ver_index(dd):
            if id(v) in dropped or not v.get("recipe"):
                continue
            used |= {v["key"], S.cache_key(v["recipe"], "a")}
    cd = ss._cache_dir(None)
    out = []
    for v in drop:
        if v.get("file"):
            out += [d / v["file"], (d / v["file"]).with_suffix(".json")]
        if v.get("recipe"):
            k, ka = v["key"], S.cache_key(v["recipe"], "a")
            if k not in used:
                out += [cd / f"{k}.wav", cd / f"{k}.json"]
            if ka not in used:
                out += [cd / f"{ka}.a.npy", cd / f"{ka}.json"]
    return [f for f in dict.fromkeys(out) if f.is_file()]


def _remove_files(items: list[Path], recycle: bool) -> str:
    """删试听版本的文件：只能在试听文件夹和缓存里（路径来自 versions.json，被改坏时也不会删到别处）；剧本正在用的跳过。"""
    items, _ = _guard_paths(items, [PREVIEW_OUT, ss._cache_dir(None)], _used_paths())
    if not items:
        return "none"
    if recycle and sys.platform == "win32":
        _recycle_windows(items)
        return "recycle"
    for f in items:
        try:
            f.unlink()
        except OSError:
            pass
    return "deleted"


def preview_render(req: dict) -> dict:
    """自动试听：按配方渲染一个文件（和剧本、处理所选同一套），存成一个版本（带设置快照和改动说明）。"""
    src_rel = str(req["path"])
    src = safe(src_rel)
    if not src.is_file():
        raise ValueError("找不到这个文件")
    d = _ver_dir(src_rel)
    d.mkdir(parents=True, exist_ok=True)
    vs = _ver_index(d)
    o = dict(req.get("options") or {})
    o.pop("note", None)
    rec = loose_recipe(rel(src), o)
    key = S.cache_key(rec)
    t0 = time.time()
    same = next((v for v in vs if v.get("key") == key), None)
    if same:   # 同一套设置只留一份：直接用那个版本（WAV 被清理过就补渲）
        if not _ver_out(d, same).is_file():
            ss.ensure_render(rec, None)
        return {"version": _ver_public(d, same), "versions": versions_of(src_rel)}
    r = ss.ensure_render(rec, None)
    meta = _ver_meta(d)
    n = max([v["n"] for v in vs] + [int(meta.get("next_n") or 1) - 1, 0]) + 1   # 版本号只增不减：删掉最新版也不会重用
    meta["next_n"] = n + 1
    _ver_meta(d, meta)
    v = {"n": n, "key": key, "recipe": rec, "src": rel(src), "time": time.strftime("%H:%M:%S"),
         "summary": str(req.get("summary") or "")[:200], "star": False, "options": req.get("options") or {},
         "path": (r["meta"] or {}).get("path"), "seconds": round(time.time() - t0, 2)}
    vs.append(v)
    drop = sorted([x for x in vs if not x.get("star")], key=lambda x: x["n"])[:-PREVIEW_KEEP]
    if drop:
        rest = [x for x in vs if x not in drop]
        _remove_files(_ver_files(d, drop, {d: rest}), recycle=False)
        vs = rest
    _ver_save(d, vs)
    threading.Thread(target=ss.enforce_cap, daemon=True).start()   # WAV 是缓存：超过上限时删最久没用的
    return {"version": _ver_public(d, v), "versions": versions_of(src_rel)}


def versions_of(src_rel: str) -> list[dict]:
    """配方必留：WAV 被缓存清理删掉的版本也列出来（wav=False），播放时按配方重渲。"""
    d = _ver_dir(src_rel)
    return sorted([_ver_public(d, v) for v in _ver_index(d)], key=lambda x: -x["n"])


def version_action(req: dict) -> dict:
    d = _ver_dir(str(req["path"]))
    vs = _ver_index(d)
    if req.get("action") == "clear":  # 先清未加星的；只剩加星的时才清加星的（Windows 上移到回收站）
        if not d.is_dir():
            return {"versions": [], "removed": 0, "mode": "none"}
        if PREVIEW_OUT.resolve() not in d.resolve().parents:
            raise ValueError("路径不在试听目录内")
        plain = [v for v in vs if not v.get("star")]
        if plain:
            rest = [v for v in vs if v.get("star")]
            mode = _remove_files(_ver_files(d, plain, {d: rest}), recycle=True)
            _ver_save(d, rest)
            _lufs_cache.clear()
            _spec_cache.clear()
            return {"versions": versions_of(str(req["path"])), "removed": len(plain), "mode": mode, "starred_left": len(rest)}
        n = len(vs)   # 只剩加星的：清掉它们；meta.json（版本号计数）留下，之后的版本号不会重用
        items = _ver_files(d, vs, {d: []}) + [f for f in d.iterdir() if f.is_file() and f.name not in ("meta.json", "versions.json")]
        mode = _remove_files(list(dict.fromkeys(items)), recycle=True)
        _ver_save(d, [])
        _lufs_cache.clear()
        _spec_cache.clear()
        return {"versions": [], "removed": n, "mode": mode, "starred_left": 0}
    v = next((x for x in vs if x["n"] == int(req["n"])), None)
    if v is None:
        raise ValueError("这个版本已经不在了")
    act = req.get("action")
    out = {}
    if act in ("star", "unstar"):
        v["star"] = act == "star"
    elif act == "delete":
        rest = [x for x in vs if x is not v]
        _remove_files(_ver_files(d, [v], {d: rest}), recycle=False)
        vs = rest
    elif act in ("rerender", "save"):
        if not _ver_out(d, v).is_file():   # WAV 已被清理：按这个版本的配方重渲
            if not v.get("recipe"):
                raise ValueError("这个版本没有配方，无法重渲")
            ss.ensure_render(v["recipe"], None)
            v.pop("file", None)
        f = _ver_out(d, v)
        out = {"output": rel(f)}
        if act == "save":  # 复制到处理结果（成品，旁边写配方）
            stem = Path(v["src"]).stem
            dst = SPACE_OUT / f"{stem}__v{v['n']:03d}_{time.strftime('%H%M%S')}.wav"
            mj = f.with_suffix(".json")
            try:
                meta = json.loads(mj.read_text(encoding="utf-8")) if mj.is_file() else {}
            except Exception:
                meta = {}
            _copy_result(f, dst, v["recipe"], v["key"], meta)
            out = {"saved": rel(dst), "path": v.get("path")}
    else:
        raise ValueError("不认识的操作")
    _ver_save(d, vs)
    return {**out, "versions": versions_of(str(req["path"]))}


def delete_file(path: str) -> dict:
    """右键「删除」：只允许 out/ 下的文件（处理结果、上传、拼接、试听）；Windows 上移到回收站，连同同名 .json。"""
    src = safe(path)
    if (ROOT / "out") not in src.parents:
        raise ValueError("只能删除 out/ 下的文件；原始音频和参考录音请在资源管理器里处理")
    if not src.is_file():
        raise ValueError("文件不存在")
    items = [src] + ([src.with_suffix(".json")] if src.with_suffix(".json").is_file() else [])
    items, skipped = _guard_paths(items, [ROOT / "out"], _used_paths())
    if src in skipped:
        raise ValueError("这个文件正被剧本用着（某一句的音频、备选或底噪），先在剧本里换掉再删")
    if sys.platform == "win32":
        _recycle_windows(items)
        mode = "recycle"
    else:
        for p in items:
            p.unlink()
        mode = "deleted"
    _lufs_cache.clear()
    _spec_cache.clear()
    return {"deleted": rel(src), "mode": mode}


def rename_output(path: str, name: str) -> str:
    src = safe(path)
    if (ROOT / "out") not in src.parents:
        raise ValueError("只能重命名 out/ 下的结果文件")
    if not src.is_file():
        raise ValueError("文件不存在")
    _, skipped = _guard_paths([src], [ROOT / "out"], _used_paths())
    if skipped:
        raise ValueError("这个文件正被剧本用着（某一句的音频、备选或底噪），改名会让剧本找不到它")
    new = src.with_name(_safe_name(Path(name).stem) + src.suffix)
    if new.exists():
        raise ValueError(f"已有同名文件：{new.name}")
    src.rename(new)
    js = src.with_suffix(".json")
    if js.is_file():
        js.rename(new.with_suffix(".json"))
    return rel(new)


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def tree() -> list[dict]:
    items = []
    for d in scan_dirs():
        base = ROOT / d
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            if (f.suffix.lower() in AUDIO_EXTS and f.is_file() and ".venv" not in f.parts and "_decoded" not in f.parts and "preview" not in f.relative_to(ROOT).parts[:2]
                    and f.relative_to(ROOT).parts[:2] != ("data", "scripts")
                    and "hrir" not in f.relative_to(ROOT).parts and f.relative_to(ROOT).parts[:2] != ("data", "room_ir")
                    and not f.name.startswith("_preview")):  # HRIR 滤波器、探针和房间尾声（空间量用）不是待听的音频（核查 A2）
                st = f.stat()
                items.append({"path": rel(f), "dir": rel(f.parent), "name": f.name, "size": st.st_size, "mtime": st.st_mtime})
    items.sort(key=lambda r: (r["dir"], r["name"]))
    return items


def ref_dirs() -> list[str]:
    """data/ref 下含音频的文件夹（对比与拼接的参考下拉框）。"""
    if not REF_DIR.is_dir():
        return []
    return sorted(rel(p) for p in REF_DIR.iterdir() if p.is_dir() and any(f.suffix.lower() in AUDIO_EXTS for f in p.iterdir()))


def upload_ref(group: str, name: str, body: bytes) -> dict:
    """「放入参考录音」：存到 data/ref/<名字>/（对比与拼接和 EQ 的参考共用）。不覆盖已有文件，同名加 _2、_3。"""
    group = S.safe_name(group, 60, "我的参考")
    name = _clean_fname(name)   # 核查 N7：a.wav:b.wav 在 NTFS 上是 a.wav 的备用数据流；* ? 会直接报错
    stem, suf = Path(name).stem, Path(name).suffix
    if stem.split(".")[0].upper() in S._WIN_RESERVED:
        stem += "_"
    d = REF_DIR / group
    with _UPLOAD_LOCK:
        d.mkdir(parents=True, exist_ok=True)
        for n in range(1, 10000):
            dst = d / (f"{stem}{suf}" if n == 1 else f"{stem}_{n}{suf}")
            try:
                with open(dst, "xb") as fh:
                    fh.write(body)
                break
            except FileExistsError:
                continue
        else:
            raise ValueError(f"同名文件太多：{name}")
    return {"path": rel(dst), "dir": rel(d)}


def _clean(o):
    """JSON 不允许 NaN/Inf：转成 null；numpy 标量转 Python。"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


READONLY_ACTIONS = {"list", "view", "claim", "release", "versions", "history", "formats", "listen", "progress", "rerender",
                    "brief", "describe", "order", "export_writing", "log", "exports", "import_plan", "goto_plan"}


def _changed_sids(name: str, g0: int) -> tuple[int | None, list, str]:
    scr = S.open_script(name)
    gs = [g for g in scr.groups if g["g"] > g0]
    sids = []
    for g in gs:
        for o in g.get("ops") or []:
            p = o.get("p") or []
            if len(p) >= 2 and p[0] == "sentences":
                sids.append(p[1])
    last = gs[-1] if gs else None
    return (last["g"] if last else None), list(dict.fromkeys(sids)), (last["label"] if last else "")


_SCR_LOCKS: dict = {}
_SCR_LOCKS_L = threading.Lock()


def _script_lock(name: str) -> threading.RLock:
    with _SCR_LOCKS_L:
        return _SCR_LOCKS.setdefault(name or "", threading.RLock())


def script_call(req: dict) -> dict:
    """同一个剧本的修改一个一个来（网页、几个 Agent 同时调用时不交错写入）。
    只读的（列表、心跳、试听渲染、进度……）不排队：试听渲染几秒钟时不挡住网页的心跳和别的读取。"""
    with S.acting(str(req.get("client") or "") or None):   # 每一步记下是谁改的（网页 / 哪个 Agent）
        if str(req.get("action") or "") in READONLY_ACTIONS:
            return _script_call(req)
        with _script_lock(str(req.get("name") or "")):
            return _script_call(req)


def _script_call(req: dict) -> dict:
    """剧本操作：Agent 的修改先抢编辑锁；改了东西就推送给网页（网页刷新、跟随）。"""
    action = str(req.get("action") or "")
    client = str(req.get("client") or "")
    name = str(req.get("name") or "")
    agent = ah.is_agent(client)
    mutating = (action not in READONLY_ACTIONS and not (action in ("vocab", "timing") and req.get("preview"))
                and action not in ("create", "delete"))
    g0 = None
    if agent and action == "goto":
        raise S.ScriptError("整个剧本回到某一步只能在网页上做（顶栏「历史」）；你可以用 undo 撤回自己这一轮")
    if name and mutating:
        scr = S.open_script(name)
        g0 = scr.groups[-1]["g"] if scr.groups else 0
        if agent:
            ah.before_edit(name, scr.state.get("name") or name, client)
            if action == "undo":   # Agent 只撤销自己这一轮的修改：最近一步是用户或别的 Agent 改的就不动
                done, _ = scr.stacks()
                r = ah.ST["round"]
                top = scr._group(done[-1]) if done else None
                mine = top is not None and (top.get("by") == client or (r and r.get("script") == name and r.get("who") == client and done[-1] in r["gs"]))
                if not mine:
                    raise S.ScriptError("最近一步不是你改的（可能是用户在网页上、或另一个 Agent 改的），没有撤销。"
                                        "要撤回你自己更早的某一步，用 undo 的 revert（history 里的 #号）；别人的修改请用户在网页上处理。")
    elif agent and name:
        ah.touch(name, client)
    if agent and action == "create":   # 新建 = 马上要改：别的 Agent 在编辑时先拒绝
        with ah._L:
            ah._tick()
            ah._check_turn(client)
    out = ss.handle(action, req)   # 新建时没给库的，由 ss.handle 补默认库（网页、Agent、引导模板都一样）
    if agent and action == "create":
        ah.before_edit(out["name"], out.get("title") or out["name"], client)
        ah.focus_script(out["name"], out.get("title") or "")
    if name and mutating and g0 is not None:
        g, sids, label = _changed_sids(name, g0)
        if g is not None:
            if agent:
                ah.after_edit(name, g, sids, label)
            else:
                ah.publish("script", {"script": name, "by": client, "sids": sids, "label": label})
    if agent and action != "order":   # order 是 MCP 每次调用前后顺手查的句序，不把留言取走（留给真正的工具返回）
        out = dict(out) if isinstance(out, dict) else {"result": out}
        notes = ah.take_notes(client)
        if notes:
            out["user_notes"] = notes
    return out


def undo_round(name: str, gs: list, client: str) -> tuple[int, str]:
    with _script_lock(name), S.acting(client or None):
        return _undo_round(name, gs, client)


def _yes(ans: str | None, opts: list) -> int:
    """确认问题的回答 → 选了第几个选项（打字回答或没选 = -1）。"""
    a = str(ans or "").strip()
    return opts.index(a) if a in opts else -1


def _confirm(key: dict, who: str, text: str, opts: list, req: dict) -> tuple[str | None, dict | None]:
    """要用户在网页上确认：先看这次调用带的 confirm（之前问过、用户已回答），没有就问。
    返回 (回答, None) 或 (None, 给 Agent 的说明)。不拿着剧本锁等回答。"""
    ans = ah.take_confirm(req.get("confirm"), key, who) if req.get("confirm") else None
    if ans is not None:
        return ans, None
    r = ah.ask(text, opts, float(req.get("wait") or 50), None, who, confirm=key)
    if r.get("answered"):
        ah.take_confirm(r.get("id"), key, who)
        return r["answer"], None
    why = r.get("reason")
    if why == "page_closed":
        return None, {"error": "这一步要用户在网页上确认，但网页没开着：请在对话里请用户打开网页（或让用户自己在网页上操作），然后再调用一次。"}
    if why == "timeout":
        return None, {"pending": True, "id": r.get("id"), "pages": r.get("pages"), "waited": r.get("waited")}
    return None, {"error": r.get("note") or "没能在网页上问用户"}


def agent_revert(req: dict, who: str) -> dict:
    """Agent 撤回自己更早的某几步（反向再提交一步，夹在中间的别人的修改不动）。
    之后别人改过同一项、或其中有之前的连接（另一个对话）做的步骤 → 先在网页上问用户。"""
    name = str(req.get("name") or "")
    gs = sorted({int(x) for x in (req.get("gs") or [])})
    if not name or not gs:
        return {"error": "要给剧本和步骤号（history 里的 #号）"}
    with _script_lock(name):
        scr = S.open_script(name)
        try:
            pl = scr.revert_plan(gs, who)
        except S.ScriptError as e:
            return {"error": str(e)}
        title = scr.state.get("name") or name
    force = False
    if pl["conflicts"] or pl["others"]:
        me = ah.name_of(who)
        steps = "、".join(f"#{g}「{l[:18]}」" for g, l in zip(pl["gs"], pl["labels"]))
        parts = [f"{me} 想撤回 {steps}。"]
        if pl["others"]:
            parts.append(f"其中 {'、'.join('#' + str(g) for g in pl['others'])} 是 {me} 之前的连接（另一个对话）改的。")
        if pl["conflicts"]:
            seen = []
            for c in pl["conflicts"]:
                who_s = "、".join(f"#{x['g']}「{x['label'][:14]}」（{ah.name_of(x['by']) or '你'}）" for x in c["by"]) or "之后的修改"
                seen.append(f"{c['desc']} 后来被 {who_s} 改过")
            parts.append("；".join(dict.fromkeys(seen))[:300] + "。")
            opts = ["撤回，覆盖后来的修改", "只撤回没冲突的", "不撤回"]
        else:
            opts = ["撤回", "不撤回"]
        key = {"kind": "revert", "script": name, "gs": gs}
        ans, stop = _confirm(key, who, "".join(parts), opts, req)
        if stop:
            return stop
        k = _yes(ans, opts)
        if k < 0 or k == len(opts) - 1:
            return {"cancelled": True, "answer": ans}
        force = bool(pl["conflicts"]) and k == 0
    with _script_lock(name), S.acting(who):
        scr = S.open_script(name)
        g0 = scr.groups[-1]["g"] if scr.groups else 0
        ah.before_edit(name, title, who)
        try:
            out = scr.revert(gs, who, force=force)
        except S.ScriptError as e:
            return {"error": str(e)}
        S.touch(scr)
        g, sids, label = _changed_sids(name, g0)
        if g is not None:
            ah.after_edit(name, g, sids, label)
    return {"new_g": out.get("new_g"), "applied": out.get("applied"), "gs": out["gs"], "labels": out["labels"],
            "skipped": [{"g": c["g"], "desc": c["desc"]} for c in out.get("skipped") or []], "forced": force}


def agent_delete_script(req: dict, who: str) -> dict:
    """Agent 删除它自己新建的剧本：一律先在网页上问用户（列出有几步不是它改的），删掉的移到回收站。"""
    name = str(req.get("name") or "")
    with _script_lock(name):
        try:
            scr = S.open_script(name)
        except Exception:
            return {"error": "没有这个剧本"}
        if not scr.groups:
            return {"error": "没有这个剧本"}
        creator = scr.groups[0].get("by")
        if creator != who and not S.same_app(creator, who):
            return {"error": "这个剧本不是你新建的（是用户或别的 Agent 建的），不能删；要删请用户在网页上操作（剧本菜单 → 删除剧本）"}
        title = scr.state.get("name") or name
        done, _ = scr.stacks()
        edits = [g for g in scr.groups[1:] if g["kind"] == "edit" and g["g"] in done]
        others = [g for g in edits if g.get("by") != who]
        n_sent = len(scr.sentences)
    if ah.ST["active"] and ah.ST["who"] != who:
        return {"error": ah._busy_msg(who)}
    me = ah.name_of(who)
    win = sys.platform == "win32"
    text = (f"{me} 想删除剧本「{title}」（{n_sent} 句，{len(edits)} 步修改"
            + (f"，其中 {len(others)} 步是你或别的连接改的" if others else "") + "）。剧本文件夹会"
            + ("移到回收站" if win else "被删除") + "；音频文件和导出的文件不动。")
    opts = ["删除（移到回收站）" if win else "删除", "不删"]
    ans, stop = _confirm({"kind": "delete", "script": name}, who, text, opts, req)
    if stop:
        return stop
    if _yes(ans, opts) != 0:
        return {"cancelled": True, "answer": ans}
    with _script_lock(name):
        out = ss.handle("delete", {"name": name, "client": who})
    S._OPEN.pop(str(S.script_dir(name).resolve()), None)
    with ah._L:
        r = ah.ST["round"]
        if r and r.get("script") == name:
            r["gs"] = []
    ah.publish("scriptdeleted", {"script": name, "title": title, "by": who})
    return {"removed": name, "title": title, "mode": out.get("mode"), "others": len(others)}


def _undo_round(name: str, gs: list, client: str) -> tuple[int, str]:
    scr = S.open_script(name)
    n = 0
    while True:
        done, _ = scr.stacks()
        if not done or done[-1] not in gs:
            break
        scr.undo()
        n += 1
    S.touch(scr)
    done, _ = scr.stacks()
    left = [g for g in gs if g in done]
    return n, (f"之后剧本又被改过，只撤回了最近的 {n} 步；还有 {len(left)} 步在更早的修改下面，可以在历史里单独撤回" if left else "")


def agent_call(req: dict) -> dict:
    op = str(req.get("op") or "")
    who = str(req.get("client") or "")
    if ah.is_agent(who):   # MCP 服务（每个连接一个客户端名）
        if op == "status":
            st = ah.public()
            mine = st["active"] and st.get("who") == who
            return {**st, "api": API_VERSION, "root": str(ROOT), "you": who, "you_name": ah.name_of(who), "editing": mine,
                    "other_editing": bool(st["active"] and not mine)}
        if op == "end":
            return ah.end(str(req.get("summary") or ""), who)
        if op == "ask":
            return ah.ask(str(req.get("text") or ""), list(req.get("options") or []), float(req.get("wait") or 50), req.get("ab"), who)
        if op == "wait":
            return ah.wait_answer(req.get("id"), float(req.get("wait") or 50), who)
        if op == "notes":
            return {"notes": ah.take_notes(who)}
        if op == "compare":   # 两个音频放进网页的 A/B 播放条，并在网页上问
            ab = {"a_out": req.get("a_out"), "b_out": req.get("b_out"), "a_text": req.get("a_text") or "A", "b_text": req.get("b_text") or "B"}
            for k in ("a_out", "b_out"):
                try:
                    safe(str(ab[k] or ""))
                except Exception:
                    return {"error": f"不能播放这个文件：{ab[k]}"}
            return ah.ask(str(req.get("text") or "哪个更好？"), list(req.get("options") or ["A", "B", "差不多"]), float(req.get("wait") or 50), ab, who)
        if op == "undo_round":   # Agent 撤回自己这一轮（或上一轮）的全部修改
            try:
                return ah.agent_undo_round(who)
            except ah.Revoked as e:
                return {"error": str(e), "busy": isinstance(e, ah.Busy)}
        if op in ("revert", "delete_script"):
            try:
                return (agent_revert if op == "revert" else agent_delete_script)(req, who)
            except ah.Revoked as e:
                return {"error": str(e), "busy": isinstance(e, ah.Busy)}
        if op == "open":
            st = ah.public()
            if st["active"] and st.get("who") != who:   # 别的 Agent 在编辑：不把网页拉走
                return {"ok": True, "note": f"{st.get('agent') or '另一个 Agent'} 正在编辑「{st.get('title') or st.get('script')}」，网页没有跟过来；你可以读这个剧本，修改要等它结束"}
            ah.focus_script(str(req.get("name") or ""), str(req.get("title") or ""))
            return {"ok": True}
        if op == "upload":   # 本机任意位置的音频 → 剧本里的引用：项目里的直接用；项目外的按设置（原地使用 / 拷进 media/）
            src = Path(str(req.get("path") or "")).expanduser()
            if not src.is_file() or src.suffix.lower() not in AUDIO_EXTS:
                return {"error": f"找不到音频文件，或不是 wav / flac / mp3 / ogg：{src}"}
            try:
                return {"path": rel(src.resolve())}
            except Exception:
                pass
            if SETTINGS.get("audio_mode") != "copy" and not req.get("copy"):   # copy：对比要在网页上播，网页只播项目里的路径
                return {"path": str(src.resolve()), "inplace": True}
            return upload_to(str(req.get("dir") or "agent"), src.name, src.read_bytes())
        return {"error": f"未知操作 {op}"}
    return ah.page_op(op, req)


class H(BaseHTTPRequestHandler):
    # HTTP/1.1：同一个网页的请求复用一条连接。原来每个请求新开、回完就关（HTTP/1.0），在 Windows 上连续发
    # 超过 64 KB 的请求体（拖进一个文件夹 = 连续上传几十个 WAV）时，每二三十个就有一个连不上（实测 2 / 300；
    # 复用连接 0 / 600）。复用连接要求每个回应都写明长度、请求体都读完；做不到的地方（推送、拒掉的请求、
    # 音频中途断开、分块上传）都把这条连接关掉。
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 安静
        pass

    def _json(self, obj, code=200):
        b = json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, msg, code=400):
        self._json({"error": msg}, code)

    def _origin_ok(self) -> bool:
        """只接受本机这个端口来的请求：Host 必须是 127.0.0.1:<端口> / localhost:<端口>；带 Origin 时也一样。
        本机任何网页都能访问 127.0.0.1，这一步挡住别的网站（含 DNS 重绑定）借浏览器读文件、改剧本。"""
        port = self.server.server_address[1]
        ok = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if (self.headers.get("Host") or "").strip().lower() not in ok:
            return False
        # 核查 N2：<img>、<audio> 这类跨站 GET 不带 Origin，但现代浏览器会带 Sec-Fetch-Site。
        # 本页面自己发的是 same-origin，地址栏直接打开 / 书签是 none；MCP 和脚本不带这个头。
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            return False
        o = (self.headers.get("Origin") or "").strip().lower()
        return not o or o in {f"http://{h}" for h in ok}

    def do_GET(self):
        if not self._origin_ok():
            self.close_connection = True
            return self._err("只接受本机这个页面的请求", 403)
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._file(UI_DIR / "index.html", "text/html; charset=utf-8")
            if u.path == "/api/settings":
                return self._json(public_settings())
            if u.path == "/api/hello":   # 端口上是不是这个工具、是哪一份项目（第二次启动、MCP 连接时核对）
                return self._json({"app": APP_ID, "api": API_VERSION, "root": str(ROOT)})
            if u.path == "/api/mcp_config":   # 「接入 AI（MCP）…」：填好本机真实路径的三段配置
                return self._json(mcp_config())
            if u.path == "/api/tree":
                ver = (ROOT / "VERSION.txt").read_text(encoding="utf-8").strip() if (ROOT / "VERSION.txt").is_file() else ""
                return self._json({"files": tree(), "refs": ref_dirs(), "default_refs": DEFAULT_REFS, "root": str(ROOT), "version": ver, "api": API_VERSION})
            if u.path == "/api/ir":
                return self._json(ir_status())
            if u.path == "/api/hrir_resp":
                g = lambda k, d=None: q.get(k, [d])[0]
                dist = g("dist")
                return self._json(hrir_resp(g("bank"), float(g("az", 90)), float(g("el", 0) or 0), float(dist) if dist not in (None, "", "null") else None))
            if u.path == "/api/versions":
                return self._json({"versions": versions_of(q["p"][0])})
            if u.path == "/api/scripts":
                return self._json({"scripts": S.list_scripts(), "cache": ss.cache_usage()})
            if u.path == "/api/script/progress":
                return self._json({"progress": ss.PROG, "export": ss.EXPORT})
            if u.path == "/api/eqrefs":
                return self._json({"refs": eq_refs()})
            if u.path == "/api/outputs":
                return self._json(outputs_all())
            if u.path == "/api/spectrum":
                return self._json(spectrum_of(safe_media(q)))
            if u.path == "/api/lufs":
                return self._json(lufs_of(safe_media(q)))
            if u.path == "/api/meta":  # 处理结果旁边的 .json：运动路径与时长（播放时让光标跟着走）
                js = safe(q["p"][0]).with_suffix(".json")
                j = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {}
                return self._json({"path": j.get("path"), "duration": j.get("duration"), "vol": (j.get("settings") or {}).get("vol")})
            if u.path == "/api/mem":
                return self._json(mem_status())
            if u.path == "/api/memcheck":
                return self._json(mem_check(q.get("p", [])))
            if u.path == "/api/envelope":
                return self._json(envelope_of(safe_media(q)))
            if u.path == "/api/comp_info":   # 拼接：一遍的波形和短句块
                return self._json(comp_info(safe_media(q)))
            if u.path == "/api/paths":
                return self._json({"paths": list_paths(), "motion": list_motion_docs()})
            if u.path == "/api/motion/schema":
                return self._json(mo.schema())
            if u.path == "/api/events":   # 推送（Server-Sent Events）：剧本变化、Agent 状态、问题
                self.close_connection = True   # 没有长度、一直写到网页关掉：这条连接不复用
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                qq = ah.subscribe()
                ah.publish("agent", ah.public())
                try:
                    ah.sse_loop(self.wfile, qq, lambda: True)
                finally:
                    ah.unsubscribe(qq)
                    ah.publish("agent", ah.public())
                return None
            if u.path == "/audio":
                return self._audio(safe_media(q))
            self._err("未知地址", 404)
        except PermissionError as e:
            self._err(str(e), 403)
        except (Exception, SystemExit) as e:   # 和命令行共用的模块出错时抛 SystemExit，不接住线程就直接断开（核查 N4）
            self.close_connection = True   # 可能已经写出一半回应
            self._err(str(e) or type(e).__name__, 500)

    def do_POST(self):
        if not self._origin_ok() or self.headers.get("Transfer-Encoding"):   # 没读请求体 / 分块上传：这条连接不再复用
            self.close_connection = True
            return self._err("只接受本机这个页面的请求" if not self._origin_ok() else "不支持分块上传", 403 if not self._origin_ok() else 400)
        u = urllib.parse.urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        cap = MAX_UPLOAD if u.path == "/api/upload" else MAX_BODY
        if n < 0 or n > cap:   # 请求体太大或长度不对：不读，回错误并关掉这条连接（核查 #13）
            self.close_connection = True
            return self._err("请求的长度不对" if n < 0 else
                             f"请求太大（{n / 1024**2:.0f} MB，上限 {cap / 1024**2:.0f} MB）", 400 if n < 0 else 413)
        body = self.rfile.read(n)
        try:
            if u.path == "/api/mem/release":
                return self._json(mem_release())
            if u.path == "/api/pick_folder":   # 「加入… → 整个文件夹…」：在本机弹出系统的选文件夹窗口
                req = json.loads(body or b"{}")
                return self._json(pick_folder(str(req.get("start") or "")))
            if u.path == "/api/pick_files":   # 「加入… → 音频文件…」：系统的选文件窗口（拿得到本机路径，能原地使用）
                req = json.loads(body or b"{}")
                return self._json(pick_files(str(req.get("start") or "")))
            if u.path == "/api/upload":
                name = Path(urllib.parse.unquote(self.headers.get("X-Filename", "upload.wav"))).name
                if Path(name).suffix.lower() not in AUDIO_EXTS:
                    return self._err("只接受 wav / flac / mp3 / ogg")
                grp = urllib.parse.unquote(self.headers.get("X-Ref", "")).strip()
                if grp:   # 对比与拼接「放入参考录音」
                    return self._json(upload_ref(grp, name, body))
                sub = urllib.parse.unquote(self.headers.get("X-Dir", "")).strip()
                return self._json(upload_to(sub or "uploads", name, body))   # 浏览器拖入拿不到本机路径：一律拷进 media/
            req = json.loads(body or b"{}")
            if u.path == "/api/comp_file":   # 拼接（轨道不是从某一句进来的）：只生成文件
                try:
                    return self._json(ss.comp_file(req.get("segs"), req.get("gaps")))
                except S.ScriptError as e:
                    return self._err(str(e), 400)
            if u.path == "/api/analyze":
                refs = {**DEFAULT_REFS, **(req.get("refs") or {})}
                out = []
                for p in req.get("paths", []):
                    try:
                        with _lock:
                            out.append(analyze_one(safe(p), refs))
                    except Exception as e:
                        out.append({"path": p, "name": Path(p).name, "error": f"无法分析：{e}"})
                return self._json({"results": out})
            if u.path == "/api/clear_outputs":
                if req.get("confirm") is not True:
                    return self._err("需要确认")
                with _lock:
                    return self._json(clear_outputs(str(req.get("target") or "space")))
            if u.path == "/api/motion/compile":
                try:
                    return self._json(motion_compile(req))
                except mo.MotionError as e:
                    return self._err(str(e))
            if u.path == "/api/motion/brief":
                infos = [motion_info(f) for f in (req.get("files") or []) if f]
                return self._json({"text": mo.brief(infos, motion_field(str(req.get("bank") or "")))})
            if u.path == "/api/open":
                try:
                    return self._json({"opened": open_in_os(str(req.get("path") or ""), bool(req.get("reveal")))})
                except (FileNotFoundError, PermissionError) as e:   # 报给网页，不在终端里打一大段错误
                    return self._err(str(e))
            if u.path == "/api/paths":
                if req.get("delete"):
                    return self._json({"deleted": delete_path(str(req["delete"])), "paths": list_paths()})
                return self._json({"name": save_path(str(req.get("name") or "路径"), req.get("path") or {}), "paths": list_paths()})
            if u.path == "/api/vocab/keys":
                return self._json(vocab_keys(req))
            if u.path == "/api/rename":
                return self._json({"path": rename_output(req["path"], req["name"])})
            if u.path == "/api/preview":
                with _lock:
                    return self._json(preview_render(req))
            if u.path == "/api/version":
                with _lock:
                    return self._json(version_action(req))
            if u.path == "/api/delete":
                return self._json(delete_file(str(req.get("path") or "")))
            if u.path == "/api/settings":   # 加入音频时（原地使用 / 拷进项目）、导出位置、素材搜索文件夹
                try:
                    if req.get("pick_export_token"):   # 在系统窗口里选的导出文件夹
                        d = picked_dir(req["pick_export_token"])
                        if not d:
                            return self._err("选的文件夹已失效；请重新选一次")
                        req = {"export_root": d}
                    if req.get("add_search_token"):
                        d = picked_dir(req["add_search_token"])
                        if not d:
                            return self._err("选的文件夹已失效；请重新选一次")
                        req = {"search_dirs": list(SETTINGS.get("search_dirs") or []) + [d]}
                    return self._json(save_settings({k: req[k] for k in ("audio_mode", "export_root", "search_dirs") if k in req}))
                except ValueError as e:
                    return self._err(str(e))
            if u.path == "/api/script":
                try:
                    return self._json(script_call(req))
                except ah.Busy as e:
                    return self._json({"error": str(e), "busy": True}, 409)
                except ah.Revoked as e:
                    return self._json({"error": str(e), "revoked": True}, 409)
                except (S.ScriptError, mo.MotionError, KeyError) as e:
                    if getattr(e, "sid", None):   # 某一句的音频读不了：网页上点一下跳过去
                        return self._json({"error": str(e), "sid": e.sid}, 400)
                    return self._err(str(e).strip("'"))
            if u.path == "/api/agent":
                return self._json(agent_call(req))
            if u.path == "/api/cache":
                if req.get("clear") is not None:   # 「清空缓存」：clear = "plan" 先看会删什么，true 真的删
                    return self._json(ss.clear_cache(dry=req.get("clear") != True))   # noqa: E712
                if req.get("cap") is not None:
                    S.CACHE_CAP = max(256 * 1024**2, int(float(req["cap"]) * 1024**3))
                    _save_cache_cap()
                    threading.Thread(target=ss.enforce_cap, daemon=True).start()
                return self._json(ss.cache_usage())
            if u.path == "/api/eqmatch":
                with _lock:
                    return self._json(eq_match_req(req))
            if u.path == "/api/space":
                st = ir_status()
                if not st["ir"] and not st["banks"] and not st["fields"]:
                    return self._err("没有可用的 HRIR：data/hrir 下既没有 hrir_sim_ir.wav，也没有方位库")
                with _lock:
                    return self._json({"results": run_space(req.get("paths", []), req.get("options", {}))})
            self._err("未知地址", 404)
        except (Exception, SystemExit) as e:   # 核查 N4，同上
            traceback.print_exc()
            self.close_connection = True   # 可能已经写出一半回应
            self._err(str(e) or type(e).__name__, 500)

    def _file(self, p: Path, ctype: str):
        b = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _audio(self, p: Path):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            return self._err("没有这个音频文件", 404)
        size = p.stat().st_size
        ctype = mimetypes.guess_type(p.name)[0] or "audio/wav"
        rng = _parse_range(self.headers.get("Range"), size)
        start, end = 0, size - 1
        if rng == "bad":   # 范围超出文件：416，按标准写明文件大小（核查 #13）
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if rng:
            start, end = rng
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(p, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(65536, left))
                if not chunk:   # 文件在发送中途变短了：写出的长度对不上，这条连接不能再复用
                    self.close_connection = True
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True
                    return
                left -= len(chunk)


def _remove_dir(d: Path) -> str:
    import shutil

    if sys.platform == "win32":
        _recycle_windows([d])
        return "recycle"
    shutil.rmtree(d)
    return "deleted"


def _save_cache_cap() -> None:   # 缓存上限存进 data/settings.json（以前的 data/scripts/_cache.json 只读、作兼容）
    save_settings({"cache_cap": int(S.CACHE_CAP)})


def _apply_settings() -> None:
    global SETTINGS
    SETTINGS = load_settings()
    if SETTINGS.get("cache_cap"):
        S.CACHE_CAP = int(SETTINGS["cache_cap"])


_apply_settings()
ss.init(options_ns=_options_ns, default_bank=default_bank, safe=safe, rel=rel, decodable=decodable, outputs_dir=lambda: ROOT / "out",
        remove_dir=_remove_dir, render_lock=_lock, motion_field=motion_field, motion_candidates=motion_candidates,
        preset_of=preset_of, preset_names=lambda: [p["name"] for p in list_paths()],
        copy_in=lambda src, sub: upload_to(sub, src.name, src.read_bytes()), comp_write=comp_write,
        picked=picked_dir, picked_files=picked_files,
        media_path=media_path, ref_str=ref_str, settings=lambda: SETTINGS, exports_dir=export_root,
        old_exports_dir=lambda: OLD_EXPORTS_DIR, default_exports_dir=lambda: EXPORTS_DIR)
ah.init(claims=ss.CLAIMS, undo_to=undo_round)


class Server(ThreadingHTTPServer):
    """Windows 上不允许别的程序再绑同一个端口：Python 默认开着 SO_REUSEADDR，在 Windows 上它的意思是「可以和正在
    监听的程序共用端口」，两个后台会同时收请求、各管各的数据。关掉它，第二个启动的就会直接报端口被占用。
    （Linux / macOS 上 SO_REUSEADDR 只是允许刚关掉的端口马上重用，保留。）"""
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def _retire_sequence() -> None:
    """网页的拼接导出已去掉：out/sequence 里以前留下的文件在 Windows 上移到回收站（别的系统只提示，不删）。"""
    if not SEQ_OUT.is_dir():
        return
    items = list(SEQ_OUT.iterdir())
    if not items:
        try:
            SEQ_OUT.rmdir()
        except OSError:
            pass
        return
    # 只提示、不自动移走（12-02 核查 B03 / #04：启动时不做没问过的删除；各平台一致）
    log(f"{rel(SEQ_OUT)} 里还有 {len(items)} 个以前拼接导出的文件；网页已不再用这个文件夹，需要的话请自己移走")


APP_ID = "whisper-pipeline"
MAX_UPLOAD = 2 * 1024**3   # 拖进来的音频：最长约 1 小时 48 kHz / 24 bit 立体声
MAX_BODY = 64 * 1024**2    # 其余请求（写作格式、台本、设置……）


def _parse_range(h: str | None, size: int):
    """HTTP Range（只处理单个范围）：返回 (start, end)；None = 当作没有 Range、回整个文件（写法不对或多个范围时，标准允许这样）；
    "bad" = 范围在文件之外，应回 416。支持 bytes=a-b、bytes=a-、bytes=-n（最后 n 个字节）。"""
    if not h or not h.startswith("bytes=") or "," in h:
        return None
    a, sep, b = h[6:].strip().partition("-")
    if not sep or not (a.isdigit() or a == "") or not (b.isdigit() or b == "") or (a == "" and b == ""):
        return None
    if a == "":   # 后缀：最后 n 个字节
        n = int(b)
        if n == 0 or size == 0:
            return "bad"
        return max(0, size - n), size - 1
    start = int(a)
    end = min(int(b), size - 1) if b else size - 1
    if start >= size or (b and int(b) < start):
        return "bad"
    return start, end


def _same_dir(a: str, b: Path) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(b.resolve()))
    except Exception:   # noqa: BLE001
        return False


_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 问本机端口不走系统代理（核查 #12）


def _who_is_on(port: int) -> tuple[str, str]:
    """端口上在运行的是什么：("ours", "") 这一份项目的后台 / ("other_copy", 那份的路径) 另一份项目的后台 /
    ("other", "") 别的程序或没有回应（核查 #12）。旧版后台没有 /api/hello：按以前的办法认（/api/settings 回 JSON）。"""
    try:
        with _NOPROXY.open(f"http://127.0.0.1:{port}/api/hello", timeout=3) as r:
            j = json.loads(r.read().decode("utf-8"))
        if not isinstance(j, dict) or j.get("app") != APP_ID:
            return "other", ""
        return ("ours", "") if _same_dir(str(j.get("root") or ""), ROOT) else ("other_copy", str(j.get("root") or ""))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            return "other", ""
    except Exception:   # noqa: BLE001
        return "other", ""
    try:
        with _NOPROXY.open(f"http://127.0.0.1:{port}/api/settings", timeout=3) as r:
            return ("ours", "") if isinstance(json.loads(r.read().decode("utf-8")), dict) else ("other", "")
    except Exception:   # noqa: BLE001
        return "other", ""


def _is_ours(port: int) -> bool:
    """端口上已经在运行的是不是这一份项目的后台。"""
    return _who_is_on(port)[0] == "ours"


def main(argv=None) -> int:
    # 输出一律用 UTF-8：Windows 上输出被重定向时（Agent 自动启动写进 out/ui_server_mcp.log、测试读管道）
    # Python 默认按系统区域编码（中文系统 GBK、英文系统 cp1252），中文会变成乱码或 \uXXXX
    for _st in (sys.stdout, sys.stderr):
        try:
            _st.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:   # noqa: BLE001  （没有 reconfigure 的替身流）
            pass
    global UPLOAD_DIR, SETTINGS_FILE, EXPORTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--scripts-dir", help="剧本文件夹（测试用；默认 data/scripts）")
    ap.add_argument("--upload-dir", help="拷进项目的音频放哪（测试用；须在项目里；默认 media）")
    ap.add_argument("--exports-dir", help="导出的默认根目录（测试用；默认 exports）")
    a = ap.parse_args(argv)
    test = bool(a.scripts_dir or a.upload_dir)
    if a.scripts_dir:
        S.SCRIPTS_DIR = Path(a.scripts_dir).resolve()
        SETTINGS_FILE = S.SCRIPTS_DIR.parent / "settings.json"   # 测试用自己的设置，不碰 data/settings.json
    if a.upload_dir:
        UPLOAD_DIR = Path(a.upload_dir).resolve()
    if a.exports_dir:
        EXPORTS_DIR = Path(a.exports_dir).resolve()
    _apply_settings()
    url = f"http://127.0.0.1:{a.port}/"
    try:   # 先占住端口再迁移：同一个项目同时启动两次（双击 ui.cmd + Agent 自动启动）时，第二个在这里就停下，不会两边一起搬文件
        srv = Server(("127.0.0.1", a.port), H)
    except OSError as e:
        who, other_root = _who_is_on(a.port)
        if who == "ours":
            log(f"后台已经在运行：{url}")
            if not a.no_browser and sys.stdin and sys.stdin.isatty():   # 双击 ui.cmd：打开已经在运行的那个；Agent 自动启动的不开
                webbrowser.open(url)
            return 0
        if who == "other_copy":
            log(f"端口 {a.port} 上运行的是另一份 Whisper Pipeline（{other_root}），不是这一份（{ROOT}）。"
                f"先关掉那一份，或用 --port 换一个端口（Agent 那边把 WP_PORT 设成同一个端口）。")
            return 1
        log(f"端口 {a.port} 被占用了（{e}）。如果刚启动过这个工具，它可能还在整理文件，稍等一下直接打开 {url}；"
            f"否则是别的程序占着：关掉它，或用 --port 换一个端口（Agent 那边把 WP_PORT 设成同一个端口）。")
        return 1
    if not test:   # 只迁移真实的数据；测试用临时文件夹时不碰
        try:
            migrate()
        except Exception as e:   # noqa: BLE001
            log(f"迁移没完成（下次启动再试）：{e}")
        _retire_sequence()
    log(f"Whisper Pipeline（Demo）：{url}（项目 {ROOT}；Ctrl+C 退出）")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
