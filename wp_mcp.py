#!/usr/bin/env python3
r"""
wp_mcp.py — Whisper Pipeline 的本地 MCP 服务（标准输入输出，JSON-RPC 2.0，只用 Python 标准库）。

AI 应用（Claude 桌面版、Claude Code、Codex 等）启动这个程序，读到工具清单；调用时转给本机的 ui_server
（http://127.0.0.1:8765，没在运行就自动在后台启动并打开网页一次）。每一步修改都记进剧本历史、可以撤销，
网页实时显示（Agent 工作时网页只读，可「收回控制」）。工具本身不需要 API key。

接入（把路径换成你的项目目录；也可以用 uv：command = "uv"，args = ["run", "--directory", "<项目>", "python", "wp_mcp.py"]）：
  Claude 桌面版  claude_desktop_config.json → "mcpServers": {"whisper-pipeline": {"command": "<项目>\\.venv\\Scripts\\python.exe",
                 "args": ["<项目>\\wp_mcp.py"]}}
  Claude Code    claude mcp add whisper-pipeline -- "<项目>\.venv\Scripts\python.exe" "<项目>\wp_mcp.py"
  Codex          ~/.codex/config.toml → [mcp_servers.whisper-pipeline]  command = "<项目>\\.venv\\Scripts\\python.exe"
                 args = ["<项目>\\wp_mcp.py"]
自测：python wp_mcp.py --selftest
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("WP_PORT", "8765"))
BASE = f"http://127.0.0.1:{PORT}"
API = 29
AGENT = "agent:mcp:" + os.urandom(2).hex()   # 每个连接一个名字；initialize 时换成 agent:<应用名>:<编号>，多个 Agent 可以同时连着


def _set_agent(client_name: str) -> None:
    """按 AI 应用报的名字（clientInfo.name，或环境变量 WP_AGENT_NAME）起这个连接的客户端名。"""
    global AGENT
    n = (os.environ.get("WP_AGENT_NAME") or client_name or "mcp").strip().lower()
    n = "".join(c if c.isalnum() or c in "-_." else "-" for c in n)[:32].strip("-") or "mcp"
    AGENT = f"agent:{n}:{AGENT.rsplit(':', 1)[-1]}"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 本机地址不走代理
_OUT = threading.Lock()
STATE = {"script": None, "started": False}
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """Whisper Pipeline：把耳语音频放到听者头部周围的空间里（HRTF），排成一段剧本（时间线，一条轨）。
你可以读剧本、加音频、用词表设置每句的「在哪 + 怎么动 + 快慢」、改参数、写精细路径、试听、导出。
- 用户在网页上实时看你改（你改哪句网页就跟到哪句）；你工作时网页只读，用户可以「收回控制」——收到这个说明就停下，在对话里告诉用户。
- 没有音频也可以先排台本：add_lines（只有台词）或 import_writing audio="none"（台本 + 走位）；音频生成后用 set_audio / add_audio 放进去。
- 先 read_script 看现状（每句的描述、时长、检查结果）。日常用 set_motion（词表）；需要精细时用 write_motion（写作格式）或 set_params。
- 用词表达意图，用数字核对结果：set_motion / write_motion / read_script 都附编译后的数字（方位：度，正 = 右，0 = 正前，方位累计为正 = 俯视顺时针；
  仰角：度；距离：米）。逐帧表里带 * ^ e ! + 的是工具替你补上或改过的值，和你的本意不符就把那一项写明再改一次。
- 删句子用 remove_lines（一步，可撤销）；不要去网页上点。改多句时一次传多个句子（一次调用 = 历史里一步）。不确定时先 preview=true 看会怎么改。
- 句子的称呼：用户说的「第 N 句」是网页上按开始时间数的序号；s17 这样的是内部编号（建句时定下，插入、删除、挪动后不变，所以两者会错开）。
  工具输出一律写成「第 16 句（s17）」；参数里写 s17 或「第 16 句」都可以。用户说第几句时按网页序号找，以最新一次输出为准。
- 调句间停顿用 set_params 的 timing：一次传入要改的几处（{sentence, gap 秒}），后面的句子自动跟着移、各自的停顿不变；
  不要逐句改 start、也不要从后往前一句一句挪。先 preview=true 看每句前的停顿，再写入。
- 你听不见声音，也不要用代码分析音频来替用户判断「哪个更好听 / 更像在耳边」。凡是要比较听感（改前改后、两个版本、两次导出、两种做法），
  都用 compare 或 offer_ab 把两段放进网页的 A/B 播放条，让用户听了再选；客观数字（响度、削波）只用来发现硬问题。
- 只通过这些工具操作：不要直接读写 data/scripts 里的剧本文件、不要自己写脚本渲染或改音频。需要的功能这里没有，就告诉用户。
  历史和导出过的文件用 history 查；撤回自己的修改用 undo（steps / round / revert）。自己新建、不要了的剧本用 delete_script（用户在网页上确认）。
- 问用户用 ask_user：问题显示在网页上；网页没开时会立刻返回，那就直接在对话里问。
- 做完一轮后调用 done（写一句改了什么），把控制交还给网页。
- 可能有别的 Agent（另一个 AI 应用或另一个对话）也连着这个工具：修改轮流来。返回说另一个 Agent 正在编辑时，不要反复重试，
  先用只读工具看情况、在对话里告诉用户，等对方 done 或约 20 秒没操作后再改。"""


# --------------------------------------------------------------------------- #
# 和 ui_server 通信
# --------------------------------------------------------------------------- #
class ToolError(Exception):
    pass


def _post(path: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            j = json.loads(e.read().decode("utf-8"))
        except Exception:
            raise ToolError(f"工具返回错误 {e.code}") from None
        raise ToolError(j.get("error") or f"工具返回错误 {e.code}") from None


def _alive() -> dict | None:
    try:
        return _post("/api/agent", {"client": AGENT, "op": "status"}, timeout=3)
    except Exception:
        return None


def _check_same_project() -> None:
    """端口上的后台必须是这一份项目的（核查 #12）：另一份项目占着这个端口时，不能把修改发到那边去。
    旧版后台没有 /api/hello：不核对，照旧。"""
    if STATE.get("same_project"):
        return
    try:
        with _OPENER.open(f"{BASE}/api/hello", timeout=3) as r:
            j = json.loads(r.read().decode("utf-8"))
    except Exception:   # noqa: BLE001  （404 = 旧版后台；别的错误留给后面的调用去报）
        return
    root = str(j.get("root") or "") if isinstance(j, dict) else ""
    try:
        same = os.path.normcase(str(Path(root).resolve())) == os.path.normcase(str(ROOT))
    except Exception:   # noqa: BLE001
        same = False
    if isinstance(j, dict) and j.get("app") == "whisper-pipeline" and not same:
        raise ToolError(f"端口 {PORT} 上运行的是另一份 Whisper Pipeline（{root}），不是这个 MCP 服务所在的项目（{ROOT}）。"
                        "请先关掉那一份，或把这个 MCP 服务的 WP_PORT 和那一份的端口分开。")
    STATE["same_project"] = True


def ensure_server() -> dict:
    """ui_server 没在运行：后台启动（它会打开网页一次），最多等 40 秒。"""
    st = _alive()
    if st:
        _check_same_project()
        return st
    log = ROOT / "out" / "ui_server_mcp.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    kw: dict = {"cwd": str(ROOT), "stdin": subprocess.DEVNULL}
    f = open(log, "ab")
    kw["stdout"] = kw["stderr"] = f
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    subprocess.Popen([sys.executable, str(ROOT / "ui" / "ui_server.py"), "--port", str(PORT)], **kw)
    STATE["started"] = True
    for _ in range(80):
        time.sleep(0.5)
        st = _alive()
        if st:
            _check_same_project()   # 端口被另一份项目占着时，刚启动的这个会退出，回应的是那一份
            return st
    raise ToolError(f"工具没能启动（日志：{log}）。可以手动运行 ui.cmd 后再试。")


def script_api(action: str, **kw) -> dict:
    return _post("/api/script", {"action": action, "client": AGENT, **kw})


def agent_api(op: str, **kw) -> dict:
    return _post("/api/agent", {"op": op, "client": AGENT, **kw}, timeout=float(kw.get("wait") or 0) + 30)


def current(name: str | None = None) -> str:
    if name:
        lst = script_api("list")["scripts"]
        hit = [s for s in lst if s["name"] == name] or [s for s in lst if s.get("title") == name]
        if not hit:
            raise ToolError(f"没有剧本「{name}」；现有：{'、'.join(s.get('title') or s['name'] for s in lst[:20])}")
        STATE["script"] = hit[0]["name"]
        return STATE["script"]
    if STATE["script"]:
        return STATE["script"]
    st = agent_api("status")
    for n in (st.get("script") if st.get("active") else None, st.get("page_script")):
        if n:
            STATE["script"] = n
            return n
    lst = script_api("list")["scripts"]
    if not lst:
        raise ToolError("还没有剧本：用 new_script 新建一个")
    STATE["script"] = lst[0]["name"]
    return STATE["script"]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
SENT = {"description": "句子列表：内部编号（如 [\"s1\",\"s3\"]）或网页上的序号（如 [\"第 2 句\"]），或 \"all\" = 全部", "anyOf": [
    {"type": "array", "items": {"type": "string"}}, {"type": "string"}]}
PLACE = {
    "where": {"description": "方向（只管方向，高度和距离不变）：正前 右前 右 右后 身后 左后 左 左前，或度数（正 = 右，0 = 正前）。"
                      "例外：右耳边 / 左耳边（right-ear、右耳 同义）是快捷位置，见 place", "type": ["string", "number"]},
    "place": {"description": "快捷位置：右耳边 / 左耳边（right-ear / left-ear 同义）= 右或左 · 平视 · 贴耳 0.25 m，会同时设高度和距离；"
                      "同时写了 height / dist 时以写的为准。只想要方向请用 where = 右 / 左 / 90", "type": "string"},
    "height": {"description": "高度：下方 平视 上方 头顶；或度数", "type": ["string", "number"]},
    "dist": {"description": "距离：贴耳(0.25 m) 很近(0.4) 近(0.6) 一臂(0.9) 远(1.5)；或米数", "type": ["string", "number"]},
}
MOVE = {
    "action": {"description": "怎么动：不动 轻轻晃 靠近再离开 绕圈 走到 越过头顶 螺旋远去；另有 耳间来回 贴耳换边（Studio 的预设）（动作以「在哪」为起点）", "type": "string"},
    "speed": {"description": "快慢：慢 正常 快（单程：铺满整段 / 约 60% / 约 1 秒；绕圈、螺旋 = 1 / 2 / 3 圈；轻轻晃 = 周期 3.5 / 2.5 / 2 秒），"
                       "或 0–1 之间的数在三档之间连续（0 = 慢，0.5 = 正常，1 = 快；如 0.75 = 绕 2.5 圈）", "type": ["string", "number"]},
    "to": {"description": "目标位置（走到 必填；越过头顶 可省 = 对侧）：{where, height, dist}，或 {place: 右耳边 / 左耳边}", "type": "object"},
    "times": {"description": "次数（绕圈、螺旋远去 = 圈数；耳间来回、贴耳换边 = 次数）：1–3 换算成快慢；超过 3（最多 16）按这个次数生成，存成自定义路径", "type": "number"},
    "dir": {"description": "绕圈、螺旋远去的方向：顺时针（默认）/ 逆时针", "type": "string"},
    "via": {"description": "耳间来回经过哪边：前方（默认）/ 后方", "type": "string"},
    "preset": {"description": "套用用户保存的「我的预设」（名字见 read_script 的词表 presets）；写了它就忽略其他动作字段", "type": "string"},
}
TOOLS = [
    {"name": "status", "description": "工具状态：是否在运行、网页是否开着、当前剧本、剧本列表、网址。第一次用先调这个（会自动启动工具）。",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "read_script", "description": "读剧本：每句的 id、音频、时长、开始时间、台词、音量、位置与动作的描述和编译后的数字（起点 → 终点）；"
                                          "客观检查（缺音频、停顿太赶、重叠）；剧本设置；词表。给 sentence 时另外列出那一句的逐帧数字。",
     "inputSchema": {"type": "object", "properties": {"script": {"type": "string", "description": "剧本名，省略 = 当前剧本"},
                                                     "sentence": {"type": "string", "description": "句子（s17 或「第 16 句」，或 all）：另外列出逐帧的 方位 / 仰角 / 距离"}}}},
    {"name": "open_script", "description": "切换到另一个剧本（网页跟随）。", "inputSchema": {"type": "object", "properties": {
        "script": {"type": "string"}}, "required": ["script"]}},
    {"name": "new_script", "description": "新建一个空剧本并切换过去。", "inputSchema": {"type": "object", "properties": {
        "title": {"type": "string"}}, "required": ["title"]}},
    {"name": "add_audio", "description": "把一批音频加入剧本（和网页的「加入…」同一套规则）：files = 文件（本机任意路径或项目内相对路径），或 dir = 整个文件夹"
                                         "（recursive = 含子文件夹）。按文件名对上句子：句子的名字（match）在文件名里按 _ 分隔出现（P001 对 P001_n2）；"
                                         "空位：第一个（按文件名自然顺序）当主音频、其余备选；已有音频的句子只加备选；这一句已有同名但内容不同的文件 → 替换那一条；"
                                         "剧本里已有的（同路径或同内容）跳过。对不上的：剧本里还有空位时跳过（in_order = true 时按顺序填进空位，per = 每几个算一句），"
                                         "没有空位时按名字（文件名去掉最后一个 _…）新建句子，同名的归成一句。主音频旁同名的 .txt / .lab 当台词（只填空台词）。"
                                         "项目外的文件按网页设置：默认原地使用（记下本机路径，不拷贝），设置成「拷进项目」时只拷用得上的到 media/<剧本>/。preview = true 只返回计划不写入；rescan = true 再扫一次上次导入的文件夹。at = 从这个秒数开始放（每个文件一句，不匹配）。",
     "inputSchema": {"type": "object", "properties": {"files": {"type": "array", "items": {"type": "string"}}, "dir": {"type": "string"},
                                                     "recursive": {"type": "boolean"}, "in_order": {"type": "boolean"}, "per": {"type": "integer"},
                                                     "rule": {"type": "string", "enum": ["strip_last", "whole"]}, "preview": {"type": "boolean"},
                                                     "rescan": {"type": "boolean"}, "at": {"type": "number"}, "script": {"type": "string"}}}},
    {"name": "remove_lines", "description": "删掉一句或多句（句子本身连同它的位置、动作、参数；音频文件不动）。sentences 写 s17 或「第 16 句」。"
                                            "一次调用 = 历史里一步，用户能在网页上撤销，你也能用 undo 撤回。preview=true 只列出会删哪几句。"
                                            "只想清掉音频、留着空位，用不着删句子。删整个剧本用 delete_script。",
     "inputSchema": {"type": "object", "properties": {"script": {"type": "string"}, "sentences": {"type": "array", "items": {"type": "string"}, "description": "要删的句子：s17 或「第 16 句」"},
                                                      "preview": {"type": "boolean"}}, "required": ["sentences"]}},
    {"name": "add_lines", "description": "先放台本（还没有音频）：每行建一个空位（台词 text，可选 match = 以后对上音频文件名用的名字，如 P001、label、gap 停顿秒）。"
                                         "按字数估长度排在末尾；之后用 set_audio 或 add_audio（文件名含 match）放进音频。空位也可以先 set_motion（放进音频后按实际长度生成）。",
     "inputSchema": {"type": "object", "properties": {"lines": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object"}]}},
                                                     "script": {"type": "string"}}, "required": ["lines"]}},
    {"name": "import_writing", "description": "导入写作格式（整份，多段 = 一段一句）：doc 直接给 JSON 对象，或 file = 项目里 / 本机的 .json 路径。"
                                              "audio：\"none\" = 不带音频，先建空位（台本 + 走位，放进音频后再编译）；\"auto\"（默认）= 在项目里找文件名对得上的音频；"
                                              "或给文件路径列表。对上已有句子时按默认勾选更新（开始时间和导入后手动改过的项不动），并列出变化。有错整份不导入并返回说明。",
     "inputSchema": {"type": "object", "properties": {"doc": {"type": "object"}, "file": {"type": "string"},
                                                     "audio": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                                                     "script": {"type": "string"}}}},
    {"name": "set_audio", "description": "给某一句放进（或换成）指定音频：空位就是填入，有音频时原来的变成备选。路径来自词表或写作格式且没手动改过时，按新音频重新生成。"
                                         "alternates = 另外加为备选的文件。本机项目外的文件按网页设置原地使用（默认，记下本机路径）或拷进 media/<剧本>/。",
     "inputSchema": {"type": "object", "properties": {"sentence": {"type": "string"}, "file": {"type": "string"},
                                                     "alternates": {"type": "array", "items": {"type": "string"}}, "script": {"type": "string"}},
                     "required": ["sentence", "file"]}},
    {"name": "set_motion", "description": "词表层：设置一句或多句的「在哪 + 怎么动 + 快慢」。没写的项沿用这句当前的设置（只改动作时位置不变）。一次调用 = 历史里一步；有错整次不写入。preview=true 只返回前后对照。",
     "inputSchema": {"type": "object", "properties": {"sentences": SENT, **PLACE, **MOVE, "preview": {"type": "boolean"},
                                                     "script": {"type": "string"}}, "required": ["sentences"]}},
    {"name": "set_params", "description": "参数层：改句子的参数（values）或剧本设置（script_settings），或批量调句间停顿（timing）。"
                                          "timing = [{sentence, gap} 或 {sentence, start}, …]，一次调用改多处、整批是历史里的一步："
                                          "gap = 上一句说完到这一句开口的空闲秒数（去掉首尾静音、按裁剪算；第一句 = 剧本开头到它开口），start = 开始时间（秒）；"
                                          "ripple（默认 true）= 后面的句子跟着移同样的量、各自的停顿不变（false = 只移这一句）；按时间先后依次算；"
                                          "preview = true 只算不写；timing 为空列表 + preview 只列出现在每句前的停顿。返回每句的开始时间和它前面的停顿。"
                                          "调停顿用 timing，不要逐句改 start。timing 要单独调用（不和 values、script_settings 一起）。"
                                          "values 可含 gain_db（-18…18 或 小一点/正常/大一点）、text、label、start（只能一句；多句用 timing）、"
                                          "room 0…1（空间量；声源越近房间声越少，贴耳约少 12 dB）、room_ir（房间：air_office 实测办公室，默认 / synth 合成；和 room 一组）、"
                                          "dist_atten 0…1、vol [{t,db,c?}]、eq {bands:[{type,f,g,q}], on}、pos（原始位置值）；null = 用剧本默认。"
                                          "script_settings 可含 bank、df_eq 0…1、attack_ms、release_ms、level_db（−40…−6 或 off）、inherit（once/follow/start）、room、room_ir。",
     "inputSchema": {"type": "object", "properties": {"sentences": SENT, "values": {"type": "object"}, "script_settings": {"type": "object"},
                                                     "timing": {"type": "array", "items": {"type": "object", "properties": {
                                                         "sentence": {"type": "string"}, "gap": {"type": "number"}, "start": {"type": "number"}}}},
                                                     "ripple": {"type": "boolean"}, "preview": {"type": "boolean"},
                                                     "script": {"type": "string"}}}},
    {"name": "write_motion", "description": "写作格式层（精细控制）：给一句或多句写关键帧路径。每项 {sentence, keys, sway?, label?}；keys 同写作格式："
                                            "at（秒 | 40% | start | end | onset:2 | offset:2，可加 ±秒）、where/height/dist（词或数字 az/el/dist；没写的项沿用上一帧，第一帧没写的按 右 · 平视 · 0.6 m；"
                                            "where = right-ear / left-ear 是耳边：这一帧没写的高度、距离按平视、贴耳）、ease、via（front/behind/left/right/overhead）。"
                                            "按各句音频编译和校验；有错整次不写入并返回错误说明。pose：upright（默认）或 face_down（趴在桌上，按现实方向写）。",
     "inputSchema": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object"}}, "pose": {"type": "string"},
                                                     "script": {"type": "string"}}, "required": ["items"]}},
    {"name": "undo", "description": "撤回你自己的修改（别人的修改不动）。三种用法：\n"
                                    "- 默认 / steps = n：按撤销栈从最近一步往回撤，只在最近一步是你改的时候可以。\n"
                                    "- round = true：撤回你最近「一轮」的全部修改。一轮 = 你开始修改到调用 done 为止，或约 20 秒没有调用自动结束；"
                                    "只能撤最近的一轮，而且只撤其中还在撤销栈顶的那些步。\n"
                                    "- revert = [#号, …]（history 里的步骤号）：撤回你更早的某几步，做法是反向再提交一步，夹在中间的用户修改不受影响。"
                                    "之后有人又改过同一项、或那一步是你之前的连接（另一个对话）做的，会先在网页上问用户；没等到回答时返回 confirm id，"
                                    "用户回答后带上 confirm 再调用一次。\n撤销和撤回都算一步，用户能在网页上再撤销 / 重做。",
     "inputSchema": {"type": "object", "properties": {"steps": {"type": "integer"}, "round": {"type": "boolean"},
                                                     "revert": {"type": "array", "items": {"type": "integer"}}, "confirm": {"type": "string"},
                                                     "wait": {"type": "number"}, "script": {"type": "string"}}}},
    {"name": "delete_script", "description": "删除你自己新建的剧本（别人建的不能删）。一律先在网页上问用户（会写明有几步不是你改的）；"
                                             "用户同意后剧本文件夹移到回收站，音频和导出的文件不动。没等到回答时返回 confirm id，用户回答后带上 confirm 再调用一次。",
     "inputSchema": {"type": "object", "properties": {"script": {"type": "string"}, "confirm": {"type": "string"}, "wait": {"type": "number"}},
                     "required": ["script"]}},
    {"name": "history", "description": "查历史：剧本最近的修改（谁改了什么、哪些已撤销）、导出过的文件（新的在前）；给 sentence 时再列出这一句的版本。不要直接读剧本文件。",
     "inputSchema": {"type": "object", "properties": {"sentence": {"type": "string"}, "script": {"type": "string"}}}},
    {"name": "compare", "description": "让用户听着比较：把两段音频放进网页的 A/B 播放条，并在网页上问 question（默认选项 A / B / 差不多）。凡是比较听感都用这个，不要自己分析音频下结论。"
                                       "a、b 各是其一：{\"sentence\": \"s2\", \"version\": 3}（某句的某个版本；version: \"current\" = 按当前设置生成）、"
                                       "{\"export\": \"latest\" 或导出时间（见 history）, \"match\": 文件名里的字（省略 = 整段）}、{\"file\": 项目里的路径}。"
                                       "网页没开时只返回两段的位置，请在对话里请用户自己听。",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "object"}, "b": {"type": "object"}, "question": {"type": "string"},
                                                     "options": {"type": "array", "items": {"type": "string"}}, "wait": {"type": "number"},
                                                     "script": {"type": "string"}}, "required": ["a", "b"]}},
    {"name": "render", "description": "按当前设置生成这一句（作为一个新版本，用户可在网页上试听）。返回版本号和用时。",
     "inputSchema": {"type": "object", "properties": {"sentence": {"type": "string"}, "script": {"type": "string"}}, "required": ["sentence"]}},
    {"name": "offer_ab", "description": "拿不准时：按两组词表设置（a、b，写法同 set_motion 的位置和动作字段）各生成一个版本，放进网页的 A/B 播放条，并在网页上问 question。"
                                        "用户选了哪个就按那一组写入；网页没开时只生成版本并返回，请在对话里问。",
     "inputSchema": {"type": "object", "properties": {"sentence": {"type": "string"}, "a": {"type": "object"}, "b": {"type": "object"},
                                                     "question": {"type": "string"}, "wait": {"type": "number"}, "script": {"type": "string"}},
                     "required": ["sentence", "a", "b"]}},
    {"name": "ask_user", "description": "在网页上问用户（可点选项、快捷反馈 更近/更远/更快/更慢/可以了，或打字）。最多等 wait 秒（默认 50）；没回答时问题留在网页上，可再用 wait_answer 等。网页没开时立刻返回，请直接在对话里问。",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}},
                                                     "wait": {"type": "number"}}, "required": ["question"]}},
    {"name": "wait_answer", "description": "继续等网页上那个问题的回答。", "inputSchema": {"type": "object", "properties": {"wait": {"type": "number"}}}},
    {"name": "export", "description": "导出剧本：whole = 整段一个 WAV（默认 true），each = 每句各一个。等导出完成（最多约 100 秒）并返回文件位置。",
     "inputSchema": {"type": "object", "properties": {"whole": {"type": "boolean"}, "each": {"type": "boolean"}, "script": {"type": "string"}}}},
    {"name": "done", "description": "这一轮改完了：写一句改了什么（显示在网页上），交还控制。", "inputSchema": {"type": "object", "properties": {
        "summary": {"type": "string"}}, "required": ["summary"]}},
]


MARK = {"inh": "*", "def": "^", "ear": "e"}
MARK_TXT = {"*": "没写，沿用上一帧", "^": "没写，按起始默认（右 · 平视 · 0.6 m）", "e": "没写，耳边补的（平视 / 贴耳）",
            "!": "超出这个库的范围，已限制", "+": "工具插入的帧"}


def _f(v, unit: str, nd: int = 0) -> str:
    return "—" if v is None else f"{float(v):.{nd}f}{unit}"


def _numtxt(n: dict | None) -> str:
    """编译后的数字，一行（方位：度，正 = 右，0 = 正前；方位累计为正 = 俯视顺时针）。"""
    if not n:
        return ""
    if n.get("mode") == "static":
        return f"数字：{_f(n.get('az'), '°')} / {_f(n.get('el'), '°')} / {_f(n.get('dist'), ' m', 2)}（固定）"
    s, e = n["start"], n["end"]
    t = (f"数字：{n['t0']:.2f}–{n['t1']:.2f} s，{n['frames']} 帧；起点 {_f(s['az'], '°')} / {_f(s['el'], '°')} / {_f(s['dist'], ' m', 2)}"
         f" → 终点 {_f(e['az'], '°')} / {_f(e['el'], '°')} / {_f(e['dist'], ' m', 2)}")
    er0 = n.get("el_range") or [0, 0]
    if n.get("az_net") and max(abs(er0[0]), abs(er0[1])) <= 85:   # 经过正上 / 正下时方位在那里换，累计没有意义
        t += f"，方位累计 {n['az_net']:+.0f}°"
    er, dr = n.get("el_range"), n.get("dist_range")
    if er and (er[0] < min(s["el"], e["el"]) - 0.5 or er[1] > max(s["el"], e["el"]) + 0.5):
        t += f"，仰角 {er[0]:.0f}…{er[1]:.0f}°"
    if dr and s["dist"] is not None and e["dist"] is not None and (dr[0] < min(s["dist"], e["dist"]) - 0.005 or dr[1] > max(s["dist"], e["dist"]) + 0.005):
        t += f"，距离 {dr[0]:.2f}–{dr[1]:.2f} m"
    return t


def _keytable(n: dict | None, limit: int = 16) -> str:
    """逐帧表。标记：* 沿用上一帧　^ 起始默认　e 耳边补的　! 超范围已限制　+ 工具插入的帧。"""
    ks = (n or {}).get("keys") or []
    if not ks:
        return ""
    used: set = set()

    def cell(k: dict, f: str, unit: str, nd: int) -> str:
        m = k.get("m") or {}
        s = _f(k.get(f), unit, nd)
        tags = [MARK[m["imp"][f]]] if (m.get("imp") or {}).get(f) in MARK else []
        if f in (m.get("clamp") or {}):
            tags.append(f"! 原 {float(m['clamp'][f]):g}{unit.strip()}")
        used.update(t[0] for t in tags)
        return s + (f" ({'，'.join(tags)})" if tags else "")

    rows = []
    for k in ks:
        m = k.get("m") or {}
        note = []
        if m.get("ins"):
            used.add("+")
            note.append("越过头顶插入" if m["ins"] == "overhead" else "轻轻晃叠加")
        if m.get("at"):
            note.append(str(m["at"]))
        if "tclamp" in m:
            note.append(f"原 {float(m['tclamp']):g} s，超出音频长度")
        rows.append(f"  {'+' if m.get('ins') else ' '}{float(k['t']):6.2f} s  方位 {cell(k, 'az', '°', 0)}  仰角 {cell(k, 'el', '°', 0)}"
                    f"  距离 {cell(k, 'dist', ' m', 2)}" + (f"  ← {'，'.join(note)}" if note else ""))
    if len(rows) > limit:
        rows = rows[: limit - 3] + [f"   …（共 {len(rows)} 帧，中间省略）"] + rows[-2:]
    legend = "　".join(f"{c} = {MARK_TXT[c]}" for c in "*^e!+" if c in used)
    return "\n".join(rows) + (f"\n  {legend}" if legend else "")


def _fmt_sent(x: dict) -> str:
    f = _raw(Path(x["file"]).name) if x.get("file") else "（空位，还没有音频）"
    line = (f"{x['sid']} [{f}" + (f"，{x['dur']:.1f} s" if x.get("dur") else "") + f"，开始 {float(x.get('start') or 0):.2f} s]"
            f"  位置/动作：{x.get('text_desc') or ''}")
    if x.get("line"):
        line += f"  台词：{_raw(x['line'])}"
    if x.get("gain_db"):
        line += f"  音量 {float(x['gain_db']):+.0f} dB"
    if x.get("num"):
        line += f"\n    {_numtxt(x['num'])}"
        if x["num"].get("keys"):
            line += "\n" + _keytable(x["num"], limit=60)
    return line


def _notes(r: dict) -> str:
    n = r.get("user_notes") if isinstance(r, dict) else None
    return ("\n\n用户在网页上给你的留言（照做或回应）：\n" + "\n".join(f"- {_raw(t)}" for t in n)) if n else ""


def _rows(rows: list) -> str:
    out = []
    for r in rows or []:
        s = f"- {r['sid']}：{r.get('before', '')} → {r.get('after', '')}" if "after" in r else f"- {r['sid']}：{r.get('keys', '')} 帧"
        if r.get("pending"):
            s += "（还没有音频，放进音频后生成路径）"
        if r.get("warnings"):
            s += "；提示：" + "；".join(str(w) for w in r["warnings"][:4])
        if r.get("num"):
            s += "\n  " + _numtxt(r["num"])
            if r["num"].get("keys"):
                s += "\n" + _keytable(r["num"])
        out.append(s)
    return "\n".join(out)


def _timing_text(r: dict) -> str:
    """timing 的结果：每句的开始时间和它前面的停顿，一行一句（移动过的标 *）。"""
    head = ("预览（没有写入）" if r.get("preview") else (f"已写入：{r['label']}" if r.get("label") else "没有要移动的句子（停顿已经是这样）"))
    if r.get("moved") and r.get("preview"):
        head += f"：会移动 {r['moved']} 句"
    lines = [f"{'*' if x.get('moved') else ' '} {x['sid']}{'（' + x['match'] + '）' if x.get('match') else ''}  开始 {x['start']:.2f} s  前面停顿 {x['gap']:+.2f} s"
             for x in r.get("rows") or []]
    out = head + "\n" + "\n".join(lines)
    if r.get("warnings"):
        out += "\n注意：" + "；".join(r["warnings"])
    return out


def call(name: str, a: dict) -> str:
    if name == "status":
        st = ensure_server()
        lst = script_api("list")["scripts"]
        cur = None
        try:
            cur = current()
        except ToolError:
            pass
        warn = "" if st.get("api") == API else f"\n注意：工具版本（{st.get('api')}）和这个 MCP 服务（{API}）不一致，请关闭工具（ui.cmd 的窗口）后再试。"
        names = "、".join(f"{x.get('title') or x['name']}（{x['name']}，{x.get('n', 0)} 句）" for x in lst[:8]) or "（无）"
        if len(lst) > 8:
            names += f" 等共 {len(lst)} 个（最近改过的在前）"
        return (f"工具在运行：{BASE}/（{'刚刚自动启动并打开了网页' if STATE['started'] else '已在运行'}）\n"
                f"网页：{'开着' if st.get('pages') else '没开（需要时请用户打开上面的网址）'}\n"
                f"当前剧本：{cur or '（无）'}；"
                + ("你正在编辑" if st.get("editing") else f"另一个 Agent（{st.get('agent')}）正在编辑「{st.get('title') or st.get('script')}」，你现在只能读" if st.get("other_editing") else "没有 Agent 在编辑")
                + f"（你在这里叫 {st.get('you_name') or 'Agent'}）\n"
                f"剧本：{names}{warn}")
    ensure_server()
    if name == "read_script":
        n = current(a.get("script"))
        d = script_api("describe", name=n, sid=a.get("sentence"))
        lines = [f"剧本「{d['title']}」（{d['name']}），{len(d['sentences'])} 句："]
        for x in d["sentences"]:
            lines.append(_fmt_sent({**x, "text_desc": x["desc"]}))
        lines.append("检查：" + ("；".join(d["checks"]) if d["checks"] else "没有发现问题"))
        lines.append("剧本设置：" + json.dumps(d["defaults"], ensure_ascii=False))
        lines.append("词表：" + json.dumps(d["menu"], ensure_ascii=False))
        lines.append("set_params 可改：" + json.dumps(d["params"], ensure_ascii=False))
        lines.append("提醒：比较听感（改前改后、两个版本、两次导出）都用 compare / offer_ab 放进 A/B 让用户听，不要自己分析音频下结论；只用这些工具操作，不直接改剧本文件。")
        return "\n".join(lines)
    if name == "open_script":
        n = current(a["script"])
        v = script_api("view", name=n)
        o = agent_api("open", name=n, title=v.get("title") or n)
        return f"已切换到剧本「{v.get('title')}」（{n}），{len(v['sentences'])} 句。" + (f"\n注意：{o['note']}" if o.get("note") else "")
    if name == "new_script":
        v = script_api("create", title=str(a["title"]))
        STATE["script"] = v["name"]
        return f"已新建剧本「{v.get('title')}」（{v['name']}），网页已跟过去。接下来可以 add_audio。"
    if name == "add_audio":
        n = current(a.get("script"))
        if a.get("at") is not None:   # 放在某个时刻：每个文件一句（旧的做法）
            files = [_proj_path(n, f) for f in a.get("files") or []]
            r = script_api("add", name=n, files=files, at=a["at"])
            return f"新加 {len(r.get('made') or [])} 句：{'、'.join(r.get('made') or []) or '无'}" + _notes(r)
        if not (a.get("files") or a.get("dir") or a.get("rescan")):
            raise ToolError("给 files、dir 或 rescan = true")
        files = [str(Path(str(f)).expanduser()) if Path(str(f)).expanduser().is_absolute() else str(f).replace("\\", "/")
                 for f in a.get("files") or []]
        kw = {k: a[k] for k in ("dir", "recursive", "in_order", "per", "rule", "rescan") if a.get(k) is not None}
        if a.get("preview"):
            r = script_api("import_plan", name=n, files=files, **kw)
            if r.get("error"):
                raise ToolError(r["error"])
            return "计划（没有写入）：" + r["summary"] + "\n" + _plan_rows(r["plan"])
        r = script_api("import", name=n, files=files, **kw)
        msg = ["已加入：" + r["summary"]]
        if r.get("made"):
            msg.append(f"新建：{'、'.join(r['made'][:30])}{' …' if len(r['made']) > 30 else ''}")
        if r.get("filled"):
            msg.append(f"填入空位：{'、'.join(r['filled'][:30])}{' …' if len(r['filled']) > 30 else ''}")
        if r.get("alts"):
            msg.append(f"加为备选：{sum(len(x['files']) for x in r['alts'])} 个（{len(r['alts'])} 句）")
        if r.get("replaced"):
            msg.append("替换：" + "；".join(f"{x['sid']} {Path(x['old']).name} → {Path(x['new']).name}" for x in r["replaced"][:10]))
        if r.get("skipped"):
            msg.append("没放进去：" + "；".join(f"{Path(x['file']).name}：{x['why']}" for x in r["skipped"][:10]))
        pl = r.get("plan") or {}
        if pl.get("notes"):
            msg.append("提示：" + "；".join(pl["notes"][:6]))
        if r.get("warnings"):
            msg.append("提示：" + "；".join(r["warnings"][:4]))
        if pl.get("slots_left"):
            msg.append(f"还有 {pl['slots_left']} 个空位没有音频")
        return "\n".join(msg) + _notes(r)
    if name == "remove_lines":
        n = current(a.get("script"))
        want = a.get("sentences")
        want = [want] if isinstance(want, str) else list(want or [])
        if not want or "all" in want:
            raise ToolError("sentences 要列出具体的句子（删整个剧本用 delete_script）")
        have = {x["sid"]: x for x in script_api("order", name=n).get("order") or []}
        miss = [str(x) for x in want if x not in have]
        if miss:
            raise ToolError("没有这些句子：" + "、".join(miss) + "（一句也没删）")
        sids = list(dict.fromkeys(want))
        rows = "\n".join(f"- {sid}" + (f"（{have[sid]['match']}）" if have[sid].get("match") else "") for sid in sids)
        if a.get("preview"):
            return f"预览（没有删除）：会删掉 {len(sids)} 句\n{rows}"
        r = script_api("remove", name=n, sids=sids)
        return f"已删掉 {len(sids)} 句（历史里一步，用户可在网页上撤销；音频文件没动）：\n{rows}" + _notes(r)
    if name == "add_lines":
        n = current(a.get("script"))
        r = script_api("add_slots", name=n, lines=a.get("lines") or [])
        return f"已放入台本：{len(r['made'])} 句空位（{r['made'][0]}…{r['made'][-1]}），还没有音频。" + _notes(r)
    if name == "import_writing":
        n = current(a.get("script"))
        doc = a.get("doc")
        if doc is None and a.get("file"):
            fp = Path(str(a["file"])).expanduser()
            fp = fp if fp.is_absolute() else ROOT / fp
            if not fp.is_file():
                raise ToolError(f"找不到文件：{fp}")
            text = fp.read_text(encoding="utf-8-sig")
        elif doc is not None:
            text = None
        else:
            raise ToolError("要给 doc（JSON 对象）或 file（.json 路径）")
        aud = a.get("audio", "auto")
        kw = {"no_audio": True, "files": []} if aud in ("none", "无", []) else ({"files": [_proj_path(n, f) for f in aud]} if isinstance(aud, list) else {})
        body = {"doc": doc} if doc is not None else {"text": text}
        r = script_api("import_writing", name=n, **body, **kw)
        if r.get("need_confirm"):
            picks = {str(row["i"]): [f["k"] for f in row.get("fields") or [] if f.get("on")] for row in r.get("rows") or [] if row.get("sid")}
            changed = [f"- {row['sid']}：" + "、".join(f"{f['name']} {f['old']} → {f['new']}" for f in row["fields"] if f.get("on"))
                       for row in r.get("rows") or [] if row.get("sid") and any(f.get("on") for f in row.get("fields") or [])]
            r = script_api("import_writing", name=n, **body, **kw, picks=picks)
            r["_changed"] = changed
        if not r.get("ok", True) or r.get("errors"):
            raise ToolError(r.get("feedback") or "写作格式有问题，没有导入：\n" + "\n".join(f"- {e.get('path') or ''} {e['msg']}" for e in r.get("errors") or []))
        msg = [f"已导入：新建 {len(r.get('made') or [])} 句，更新 {len(r.get('updated') or [])} 句"]
        if r.get("missing"):
            msg.append(f"还没有音频（空位，走位已记下，放进音频后编译）：{len(r['missing'])} 句")
        if r.get("_changed"):
            msg.append("更新的项：\n" + "\n".join(r["_changed"][:30]))
        ws = [str(w.get("msg") if isinstance(w, dict) else w) for w in r.get("warnings") or []]
        ws = [w for w in ws if "没有对上音频" not in w]   # 空位的提示上面已经汇总
        if ws:
            msg.append("提示：" + "；".join(ws[:6]) + (f"；…另有 {len(ws) - 6} 条" if len(ws) > 6 else ""))
        return "\n".join(msg) + _notes(r)
    if name == "set_audio":
        n = current(a.get("script"))
        f = _proj_path(n, a["file"])
        alts = [_proj_path(n, x) for x in a.get("alternates") or []]
        r = script_api("set_audio", name=n, sid=a["sentence"], file=f, alts=alts)
        tc = r.get("trim_cleared")
        return (f"已放进 {a['sentence']}：{Path(f).name}" + (f"（另加 {len(alts)} 个备选）" if alts else "")
                + (f"；原来的裁剪（{tc.get('in') or 0}–{tc.get('out')} s）是按旧音频定的，已去掉" if tc else "") + _notes(r))
    if name == "set_motion":
        n = current(a.get("script"))
        spec = {k: a[k] for k in ("where", "place", "height", "dist", "action", "speed", "to", "times", "dir", "via", "preset") if a.get(k) is not None}
        if spec.get("preset"):
            spec = {"preset": spec["preset"]}
        r = script_api("vocab", name=n, sids=a.get("sentences"), spec=spec, preview=bool(a.get("preview")))
        if not r.get("ok"):
            raise ToolError("没有写入，有错：\n" + "\n".join(f"- {e.get('sid')}：{e['msg']}" for e in r.get("errors") or []))
        head = "预览（没有写入）：" if r.get("preview") else f"已写入（历史里一步：{r.get('label')}）："
        return head + "\n" + _rows(r["rows"]) + _notes(r)
    if name == "set_params" and a.get("timing") is not None:
        if a.get("values") or a.get("script_settings"):
            raise ToolError("timing 要单独调用：先调停顿，再另外调用 set_params 改 values / script_settings")
        n = current(a.get("script"))
        items = [{"sid": it.get("sentence") or it.get("sid"), **{k: it[k] for k in ("gap", "start") if k in it}}
                 for it in a.get("timing") or [] if isinstance(it, dict)]
        r = script_api("timing", name=n, items=items, ripple=a.get("ripple", True) is not False, preview=bool(a.get("preview")))
        return _timing_text(r)
    if name == "set_params":
        n = current(a.get("script"))
        r = script_api("params", name=n, sids=a.get("sentences") or "all", values=a.get("values") or {}, script=a.get("script_settings") or {})
        return f"已写入：{r.get('label')}" + _notes(r)
    if name == "write_motion":
        n = current(a.get("script"))
        items = [{"sid": it.get("sentence") or it.get("sid"), "clip": {k: it[k] for k in ("keys", "sway", "label") if k in it}}
                 for it in a.get("items") or []]
        r = script_api("write_clips", name=n, items=items, pose=a.get("pose") or "upright")
        if not r.get("ok"):
            raise ToolError(r.get("feedback") or "写作格式有问题，没有写入")
        return "已写入：\n" + _rows(r["rows"]) + _notes(r)
    if name == "undo":
        n = current(a.get("script"))
        if a.get("revert"):
            r = agent_api("revert", name=n, gs=[int(x) for x in a["revert"]], confirm=a.get("confirm"), wait=float(a.get("wait") or 50))
            if r.get("error"):
                raise ToolError(r["error"])
            if r.get("pending"):
                return _still_open(r, "确认问题") + f" 用户回答后，用 undo(revert={a['revert']}, confirm=\"{r.get('id')}\") 再调用一次。"
            if r.get("cancelled"):
                return f"用户没有同意撤回（回答：{r.get('answer')}），什么都没改。"
            sk = r.get("skipped") or []
            head = (f"已撤回 " + "、".join(f"#{g}" for g in r["gs"]) + f"，作为新的一步 #{r['new_g']}" if r.get("new_g")
                    else "没有可改的（全部是冲突项，按用户的选择跳过了）")
            return head + ("（覆盖了后来别人的修改）" if r.get("forced") else "") + (
                "\n跳过的项（之后别人改过）：" + "、".join(f"#{x['g']} {x['desc']}" for x in sk) if sk else "") + "；用户可以在网页上撤销这一步。"
        if a.get("round"):
            r = agent_api("undo_round")
            if r.get("error"):
                raise ToolError(r["error"])
            return f"已撤回这一轮的 {r.get('undone')} 步" + (f"（{r['note']}）" if r.get("note") else "") + "；用户可以在网页上重做。"
        k = max(1, min(int(a.get("steps") or 1), 50))
        labs, stop = [], ""
        for _ in range(k):
            try:
                r = script_api("undo", name=n)
            except ToolError as e:
                if not labs:
                    raise
                stop = f"\n停在这里：{e}"
                break
            if not r.get("label"):
                break
            labs.append(r["label"])
        return ((f"已撤销 {len(labs)} 步：\n" + "\n".join(f"- {x}" for x in labs)) if labs else "没有可撤销的") + stop
    if name == "history":
        n = current(a.get("script"))
        lg = script_api("log", name=n)["log"]
        ex = script_api("exports", name=n)["exports"]
        def by(x):
            b = str(x.get("by") or "")
            if not b:
                return "旧记录，不知道是谁"
            if b == AGENT:
                return "你"
            if not b.startswith("agent"):
                return "用户在网页上"
            app = b.split(":")[1] if b.count(":") >= 1 else "Agent"
            return f"{app} 之前的连接" if b.split(":")[:2] == AGENT.split(":")[:2] else app
        out = ["最近的修改（新的在前；× = 已撤销；#号给 undo revert 用）："] + [
            f"- #{x['g']} {'  ' if x['active'] or x['kind'] != 'edit' else '× '}{x.get('time') or ''} {x['label']}（{by(x)}）" for x in lg[:30]]
        out.append("导出过的文件（新的在前）：" if ex else "还没有导出过。")
        for e in ex[:5]:
            out.append(f"- {e['stamp']}（{e.get('abs') or e.get('dir') or ''}{'，旧位置' if e.get('old') else ''}）：" + "、".join(Path(f).name for f in e["files"][:8]) + (" …" if len(e["files"]) > 8 else ""))
        if a.get("sentence"):
            vs = script_api("versions", name=n, sid=a["sentence"])["versions"]
            out.append(f"{a['sentence']} 的版本（新的在前）：")
            out += [f"- v{v['n']} {v.get('date') or ''} {v.get('summary') or ''}{'（加星）' if v.get('selected') else ''}" for v in vs[:15]]
        return "\n".join(out)
    if name == "compare":
        n = current(a.get("script"))
        srcs = [_source(n, a["a"]), _source(n, a["b"])]
        q = str(a.get("question") or "哪个更好？")
        r = agent_api("compare", text=q, options=list(a.get("options") or ["A", "B", "差不多"]), wait=float(a.get("wait") or 50),
                      a_out=srcs[0][0], b_out=srcs[1][0], a_text=srcs[0][1], b_text=srcs[1][1])
        if r.get("error"):
            raise ToolError(r["error"])
        info = f"A：{srcs[0][1]}（{srcs[0][0]}）\nB：{srcs[1][1]}（{srcs[1][0]}）"
        if r.get("answered"):
            return f"{info}\n用户回答：{r['answer']}"
        return info + "\n" + {"page_closed": "网页没开着：请在对话里请用户打开网页或直接播放这两个文件来比较。",
                               "timeout": _still_open(r, "A/B 和问题")}.get(r.get("reason"), r.get("note") or "没有得到回答")
    if name == "render":
        n = current(a.get("script"))
        r = script_api("render", name=n, sid=a["sentence"], summary="Agent 生成")
        v = r.get("version") or {}
        return f"已生成 {a['sentence']} 的 v{v.get('n')}（{'新渲染' if r.get('rendered') else '用了缓存'}，{v.get('seconds')} s），用户可在网页上试听。" + _notes(r)
    if name == "offer_ab":
        n = current(a.get("script"))
        sid = a["sentence"]
        r = script_api("ab", name=n, sid=sid, specs=[a["a"], a["b"]])
        c = r["candidates"]
        q = str(a.get("question") or "哪个更好？")
        info = "\n".join(f"- {x['label']}（v{x['n']}）：{x['text']}" for x in c)
        ans = agent_api("ask", text=q, options=["A", "B"], wait=float(a.get("wait") or 50),
                        ab={"script": n, "sid": sid, "a": c[0]["n"], "b": c[1]["n"], "a_out": c[0]["output"], "b_out": c[1]["output"],
                            "a_text": c[0]["text"], "b_text": c[1]["text"]})
        if not ans.get("answered"):
            why = {"page_closed": "网页没开着：两个版本已生成，请在对话里问用户选 A 还是 B，再用 set_motion 写入选中的那一组。",
                   "timeout": _still_open(ans, "问题和 A/B")}.get(ans.get("reason"), ans.get("note") or "没有得到回答")
            return f"候选：\n{info}\n{why}"
        pick = str(ans["answer"]).strip().upper()[:1]
        if pick in ("A", "B"):
            spec = c[0 if pick == "A" else 1]["spec"]
            w = script_api("vocab", name=n, sids=[sid], spec=spec)
            return f"候选：\n{info}\n用户选了 {pick}，已写入：{w.get('label')}" + _notes(w)
        return f"候选：\n{info}\n用户的回答：{ans['answer']}（不是 A/B，按这句话决定下一步）"
    if name == "ask_user":
        r = agent_api("ask", text=str(a["question"]), options=list(a.get("options") or []), wait=float(a.get("wait") or 50))
        return _answer(r)
    if name == "wait_answer":
        return _answer(agent_api("wait", wait=float(a.get("wait") or 50)))
    if name == "export":
        n = current(a.get("script"))
        script_api("export", name=n, options={"whole": a.get("whole", True), "each": bool(a.get("each"))})
        t0 = time.time()
        while time.time() - t0 < 100:
            time.sleep(1.0)
            ex = script_api("progress", name=n)["export"]
            if not ex.get("busy"):
                if ex.get("error"):
                    raise ToolError(f"导出失败：{ex['error']}")
                res = ex.get("result") or {}
                return f"已导出 {len(res.get('files') or [])} 个文件到 {res.get('abs') or res.get('dir')}：\n" + "\n".join(f"- {f}" for f in (res.get("files") or [])[:20])
        return "导出还在进行（超过 100 秒），用户可在网页上看进度。"
    if name == "delete_script":
        n = current(str(a["script"]))
        r = agent_api("delete_script", name=n, confirm=a.get("confirm"), wait=float(a.get("wait") or 50))
        if r.get("error"):
            raise ToolError(r["error"])
        if r.get("pending"):
            return _still_open(r, "确认问题") + f" 用户回答后，用 delete_script(script=\"{n}\", confirm=\"{r.get('id')}\") 再调用一次。"
        if r.get("cancelled"):
            return f"用户没有同意删除（回答：{r.get('answer')}），剧本还在。"
        if STATE.get("script") == n:
            STATE["script"] = None
        return f"已删除剧本「{r.get('title')}」（{'移到了回收站' if r.get('mode') == 'recycle' else '已删除'}）。"
    if name == "done":
        r = agent_api("end", summary=str(a.get("summary") or ""))
        return r["note"] if r.get("note") else "已交还控制。网页上显示了你的总结。"
    raise ToolError(f"没有这个工具：{name}")


def _source(n: str, s: dict) -> tuple[str, str]:
    """compare 的一边 → (项目里的相对路径, 说明)。"""
    if not isinstance(s, dict):
        raise ToolError("a、b 应是对象，如 {\"sentence\": \"s2\", \"version\": 3}")
    if s.get("file"):
        p = Path(str(s["file"]))
        if p.is_absolute():
            u = agent_api("upload", path=str(p), dir=n, copy=True)   # 对比在网页上播：项目外的拷进 media/
            if u.get("error"):
                raise ToolError(u["error"])
            return u["path"], p.name
        return str(s["file"]).replace("\\", "/"), Path(str(s["file"])).name
    if s.get("export") is not None:
        ex = script_api("exports", name=n)["exports"]
        if not ex:
            raise ToolError("这个剧本还没有导出过")
        e = ex[0] if str(s["export"]) in ("latest", "最新", "0") else next((x for x in ex if x["stamp"] == str(s["export"])), None)
        if e is None:
            raise ToolError(f"没有这次导出：{s['export']}（有：{'、'.join(x['stamp'] for x in ex)}）")
        m = str(s.get("match") or "")
        fs = [f for f in e["files"] if m in Path(f).name] if m else [f for f in e["files"] if "/" not in f.split(e["stamp"] + "/", 1)[-1]] or e["files"]
        if not fs:
            raise ToolError(f"这次导出里没有文件名含「{m}」的文件")
        f0 = fs[0]
        if Path(f0).is_absolute():   # 导出位置在项目外：拷一份进 media/ 给网页播
            u = agent_api("upload", path=f0, dir=n, copy=True)
            if u.get("error"):
                raise ToolError(u["error"])
            f0 = u["path"]
        return f0, f"导出 {e['stamp']} · {Path(fs[0]).name}"
    if s.get("sentence"):
        sid = str(s["sentence"])
        v = s.get("version", "current")
        if v in ("current", "当前", None):
            r = script_api("render", name=n, sid=sid, summary="Agent 对比用")
            vv = r.get("version") or {}
            return vv.get("output"), f"{sid} 当前设置（v{vv.get('n')}）"
        vs = script_api("versions", name=n, sid=sid)["versions"]
        vv = next((x for x in vs if x["n"] == int(v)), None)
        if vv is None:
            raise ToolError(f"{sid} 没有 v{v}（有：{'、'.join('v' + str(x['n']) for x in vs[:15])}）")
        if not vv.get("output"):
            r = script_api("rerender", name=n, sid=sid, n=int(v))
            return r["output"], f"{sid} v{v}"
        return vv["output"], f"{sid} v{v} {vv.get('summary') or ''}".strip()
    raise ToolError("a、b 要写 sentence + version、export 或 file 之一")


def _plan_rows(pl: dict, limit: int = 40) -> str:
    """计划逐行（文件 → 句子：做什么）；没变的、重复的只计数。"""
    role = {"main": "主音频", "alt": "备选", "replace": "替换", "new": "新建一句", "new_alt": "新建句的备选", "skip": "跳过", "dup": "已在剧本里"}
    rows = [r for r in pl.get("rows") or [] if r["role"] != "dup"]
    out = [f"- {Path(r['file']).name} → {r.get('sid') or r.get('group') or '—'}：{role.get(r['role'], r['role'])}"
           + (f"（{r['why']}）" if r.get("why") and r["role"] in ("skip", "replace") else "") + (f"；台词：{r['text'][:30]}" if r.get("text") else "")
           for r in rows[:limit]]
    if len(rows) > limit:
        out.append(f"… 还有 {len(rows) - limit} 行")
    if pl.get("notes"):
        out.append("提示：" + "；".join(pl["notes"][:6]))
    return "\n".join(out)


def _proj_path(n: str, f: str) -> str:
    """文件路径 → 剧本里的引用：项目里的相对路径；项目外的按设置（默认原地使用 = 绝对路径，「拷进项目」= 拷进 media/<剧本>/）。"""
    p = Path(str(f)).expanduser()
    if not p.is_absolute() and (ROOT / str(f)).is_file():
        return str(f).replace("\\", "/")
    u = agent_api("upload", path=str(p if p.is_absolute() else (Path.cwd() / p)), dir=n)
    if u.get("error"):
        raise ToolError(u["error"])
    return u["path"]


def _still_open(r: dict, what: str) -> str:
    """没人回答（timeout）时的说明：写出当时连着几个网页，方便分清「真有人在听」和「有个看不见的网页连着」。"""
    n = r.get("pages")
    pages = f"网页开着（{n} 个）" if n else "网页开着"
    return (f"{pages}，但 {r.get('waited') or 50} 秒内没人回答（{what}仍在网页上）：可以 wait_answer 继续等。"
            "用户说网页没开的话，可能是别处（内置浏览器面板、后台标签页）还开着一个，请在对话里问。")


def _answer(r: dict) -> str:
    if r.get("answered"):
        return f"用户回答：{r['answer']}"
    return {"page_closed": "网页没开着：请直接在对话里问用户。",
            "timeout": _still_open(r, "问题") + "也可以先做别的 / 结束。",
            "no_question": "网页上没有待回答的问题。"}.get(r.get("reason"), r.get("note") or "没有得到回答")


# --------------------------------------------------------------------------- #
# JSON-RPC over stdio
# --------------------------------------------------------------------------- #
def send(msg: dict) -> None:
    b = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
    with _OUT:
        sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()


# --------------------------------------------------------------------------- #
# 句子的称呼：网页上的「第 N 句」（按开始时间数）↔ 内部编号 sNN
# --------------------------------------------------------------------------- #
NO_SCRIPT_TOOLS = {"status", "new_script", "delete_script", "ask_user", "wait_answer", "done"}
_SID_RE = re.compile(r"(?<![\w./\\-])(s\d+)(?![\w/\\-]|\.\w)(（([^（）\n]{1,40})）)?")   # 不碰路径、文件名里的 s1
_NO_RE = re.compile(r"^\s*第?\s*(\d+)\s*句?\s*$")


def _order(n: str) -> list[str]:
    return [x["sid"] for x in script_api("order", name=n).get("order") or []]


def _to_sid(v, order: list[str]):
    """「第 16 句」/「16」/ 16 → 网页上第 16 句的内部编号；s17、all 等原样返回。"""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)) and float(v).is_integer():
        v = str(int(v))
    if not isinstance(v, str) or v in order:
        return v
    m = _NO_RE.match(v)
    if not m:
        return v
    i = int(m.group(1))
    if not 1 <= i <= len(order):
        raise ToolError(f"没有第 {i} 句（网页上共 {len(order)} 句）")
    return order[i - 1]


def _norm_args(name: str, a: dict, order: list[str]) -> dict:
    a = dict(a)
    if "sentence" in a:
        a["sentence"] = _to_sid(a["sentence"], order)
    if isinstance(a.get("sentences"), list):
        a["sentences"] = [_to_sid(x, order) for x in a["sentences"]]
    elif "sentences" in a:
        a["sentences"] = _to_sid(a["sentences"], order)
    for key in ("timing", "items"):   # set_params 的 timing、write_motion 的 items
        if isinstance(a.get(key), list):
            a[key] = [({**it, **({"sentence": _to_sid(it["sentence"], order)} if "sentence" in it else {}),
                        **({"sid": _to_sid(it["sid"], order)} if "sid" in it else {})} if isinstance(it, dict) else it)
                      for it in a[key]]
    for k in ("a", "b"):
        if name == "compare" and isinstance(a.get(k), dict) and "sentence" in a[k]:
            a[k] = {**a[k], "sentence": _to_sid(a[k]["sentence"], order)}
    return a


_RAW_A, _RAW_B = "\ue000", "\ue001"
# 不加序号的片段（核查 N6）：_raw() 包起来的原文（台词、文件名、留言）、双引号里的（JSON 的值和键：设置、词表、预设名）、「」里的
_KEEP_RE = re.compile(_RAW_A + r"[^" + _RAW_B + r"]*" + _RAW_B + r'|"(?:[^"\\\n]|\\.)*"|「[^「」\n]*」')


def _raw(t) -> str:
    """用户写的原文（台词、文件名、留言）：_label 不在里面加「第 N 句」，免得 AI 照着写回去时改坏。"""
    return _RAW_A + str(t).replace(_RAW_A, "").replace(_RAW_B, "") + _RAW_B


def _label(text: str, order: list[str]) -> str:
    """输出里的 s17 → 「第 16 句（s17）」；后面已有括号（如匹配名）时并进去：第 16 句（s17，A1_015）。
    原文、JSON、「」里的不动（见 _KEEP_RE）。"""
    no = {sid: i + 1 for i, sid in enumerate(order)}

    def rep(m):
        sid = m.group(1)
        if sid not in no:
            return m.group(0)
        return f"第 {no[sid]} 句（{sid}，{m.group(3)}）" if m.group(2) else f"第 {no[sid]} 句（{sid}）"
    out, pos = [], 0
    for k in _KEEP_RE.finditer(text):
        out.append(_SID_RE.sub(rep, text[pos:k.start()]))
        out.append(k.group(0))
        pos = k.end()
    out.append(_SID_RE.sub(rep, text[pos:]))
    return _unraw("".join(out))


def _unraw(t: str) -> str:
    return t.replace(_RAW_A, "").replace(_RAW_B, "")


def call_numbered(name: str, a: dict) -> str:
    """call() 外面一层：参数里的「第 N 句」换成内部编号；输出里的内部编号加上网页序号（按调用之后的句序）。"""
    if name in NO_SCRIPT_TOOLS:
        return _unraw(call(name, a))
    try:
        ensure_server()
        n = current(a.get("script"))
        order = _order(n)
    except ToolError:
        return _unraw(call(name, a))   # 还没有剧本等：照常调用，让它自己报错
    except Exception:
        order = []
    text = call(name, _norm_args(name, a, order) if order else a)
    try:
        after = _order(current(a.get("script")))
    except Exception:
        after = order
    lab = order if name == "remove_lines" else after   # 删掉的句子按删之前的序号写
    return _label(text, lab) if lab else _unraw(text)


def handle(msg: dict) -> None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:
        return   # 通知（initialized、cancelled 等）
    try:
        if method == "initialize":
            _set_agent(str((params.get("clientInfo") or {}).get("name") or ""))
            v = params.get("protocolVersion")
            res = {"protocolVersion": v if v in PROTOCOLS else PROTOCOLS[0], "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "whisper-pipeline", "version": "0.1.0"}, "instructions": INSTRUCTIONS}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                text = call_numbered(str(params.get("name")), params.get("arguments") or {})
                res = {"content": [{"type": "text", "text": text}], "isError": False}
            except ToolError as e:
                res = {"content": [{"type": "text", "text": str(e)}], "isError": True}
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                res = {"content": [{"type": "text", "text": f"连不上工具（{e}）。可以手动运行 ui.cmd 后再试。"}], "isError": True}
            except Exception as e:   # 不让一个工具的错误中断整个服务
                res = {"content": [{"type": "text", "text": f"出错：{type(e).__name__}: {e}"}], "isError": True}
        elif method in ("resources/list", "prompts/list"):
            res = {method.split("/")[0]: []}
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
            return
        send({"jsonrpc": "2.0", "id": mid, "result": res})
    except Exception as e:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}})


def main() -> int:
    if "--selftest" in sys.argv:
        print(_unraw(call("status", {})))
        print(_unraw(call("read_script", {})))
        return 0
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            if m.get("method") == "tools/call":
                threading.Thread(target=handle, args=(m,), daemon=True).start()   # 「问用户」会等，别挡住其他消息
            else:
                handle(m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
