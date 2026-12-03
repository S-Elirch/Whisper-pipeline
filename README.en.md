# Whisper Pipeline

[中文](README.md) · [日本語](README.ja.md)

Windows 10 / 11 · Runs locally · AGPL-3.0

> **Interface language.** The interface is currently in Chinese only: the English and Japanese language packs have not been extracted yet. We plan to add them once the features settle, before a stable release. In the meantime, you can already work in English through an AI app connected over MCP (Claude, Codex, …): the AI reads the tool's Chinese descriptions and talks to you in your language.
>
> **Internal identifiers.** Whisper Pipeline was developed in Chinese. Some values saved in script files — motion words such as `不动`, `平视` or `近`, and automatically generated path descriptions — are stored in Chinese and serve as fixed internal IDs. When the English interface is added they will be translated for display, so this does not affect normal use; AI apps connected over MCP also accept the English equivalents (`still`, `level`, `near`, `right-ear` …). Switching the stored values to English keys is not a current priority. If you need it (for example, for a tool that reads script files directly), please open an Issue.

**A local web tool for binaural spatialization (ASMR) arrangement.** Place TTS-generated whisper or soft-spoken clips around the listener's head one line at a time using HRTF binaural rendering—moving voices closer, right next to the ear, behind the head, or from one side to the other—to arrange a complete script and export WAV files.

> [!IMPORTANT]
> Please use headphones, and turn off any "Spatial Audio" or head tracking on your headphones or OS (see the beginning of the [User Guide](docs/使用说明.md)). Lines placed right at the ear can be loud, so start with the volume turned down.

<!-- Demo video: edit this file on GitHub and drag readme_demo_audio_card.mp4 onto this line to replace this comment -->

The demo has two lines: the first moves from the right, behind the head, to the left; the second moves from the left, behind the head, to the right ear. The voice is synthesized with Irodori-TTS and is not a real person's voice.

## Where it fits

This tool does not generate speech. You bring the voice clips from your own TTS (or recordings); the tool handles where each line sits, how it moves, how loud it is, and how lines follow each other. What you export is placed audio; mixing and effects are left to a DAW or other downstream tools.

```mermaid
flowchart LR
  A["TTS / recordings<br/>one clip per line"] --> B["Whisper Pipeline<br/>position · motion · loudness"]
  B --> C["WAV<br/>full mix / per line"]
  C --> D["DAW mixing<br/>(optional)"]
```

## Features

*(Note: the linked documentation is currently written in Chinese.)*

* **Script arrangement:** Lay out every line according to your script. You can import the text first as empty slots and fill them by filename once the audio is generated; adjust timing, trims and volume on the timeline. See [Adding lines and audio](docs/使用说明.md#4-放进台词和音频).
* **Lite and Studio:** In Lite, click a direction and distance on a top-down head map and pick a preset motion (approach and leave, orbit, pass overhead, …). In Studio, fine-tune azimuth, distance and elevation with keyframes, plus gain lanes, Tone EQ, room amount and room tone. Both views edit the same script. See [Lite and Studio](docs/使用说明.md#3-lite-和-studio).
* **Near-field binaural rendering:** Built on public near-field HRTF data (Neumann KU100, 0.25–1.5 m, including elevation), so near-field cues hold even right at the ear, with optional measured room tails. Sources in [HRTF Data Notes](data/hrir/HRTF数据说明.md).
* **Versions and undo:** Everything can be undone, and the script history can be rolled back. Every version stores its full settings; on the same machine, with the same program version, dependencies, audio and HRTF / noise files, identical settings yield bit-exact renders. See [Undo](docs/使用说明.md#8-修改和撤销).
* **Export:** The full mix, each line on its own, or each line aligned to the full mix (drop them onto DAW tracks and they line up); 48 kHz WAV in 16-bit, 24-bit or 32-bit float. See [Export](docs/使用说明.md#10-导出).
* **Compare & Comp:** Line up several clips as DAW-style tracks and inspect spectra, voicing characteristics and timbral distance (timbral distance needs your own reference recordings); you can also take the best part of each take of a line and comp them into a new alternate. See [Compare & Comp](docs/使用说明.md#11-对比与拼接).

## Working with an AI

Once an AI app such as Claude or Codex is connected over MCP (see [Connecting an AI](docs/接入AI.md)), it edits the same script you see: the page header shows that it is editing, changes appear on the page immediately, and every step can be undone. The three examples below use the built-in guide script, so you can try them yourself.

### 1. One line

"Change line 12 so it circles from back-left to the right ear, slowly."

<p align="center">
  <img src="docs/images/agent-one-line.webp" width="600" alt="The agent changes line 12 to circle from back-left to the right ear">
</p>

Just say "line 12": the numbers it sees match the page.

### 2. The whole script

"Stage the whole script with the mood of 'late at night in a library, she leans in and whispers'." (sped up)

<p align="center">
  <img src="docs/images/agent-whole-script.webp" width="600" alt="The agent stages the whole script line by line, adjusting room amount and EQ">
</p>

You can also start from the text alone: before the audio exists, have it lay out empty slots and design the movement; once the audio is generated, have it put the audio in and adjust the movement to the real phrasing.

### 3. When it isn't sure

"I can't decide how fast line 17 should circle—make two versions for me to hear."

<p align="center">
  <img src="docs/images/agent-ab.webp" width="600" alt="The agent renders versions A and B and a person picks one on the page">
</p>

It can't hear. Where it isn't sure, it renders one version of each option, puts them on the A / B player and asks you to choose on the page. Starring versions, comping on the Compare & Comp page, and renaming or deleting files are yours to do on the page. The full list of what it can and can't do, with the tools, is in [Connecting an AI · What the AI can and can't do](docs/接入AI.md#7-能做什么不能做什么).

Without MCP, you can also [copy a prompt sheet for any AI](docs/使用说明.md#9-让-ai-写走位), let it draft the motion, and paste the answer back in.

## Quick Start

Primarily developed and tested on **Windows 10 / 11**.

**Prebuilt package (recommended, no dev setup)**
Download the release archive from [Releases](../../releases), unzip it, and double-click `start.cmd` (see [User Guide · Launch](docs/使用说明.md#1-启动)).

**Run from source**
Requires [uv](https://docs.astral.sh/uv/). Python and all dependencies are installed inside the project's `.venv` without touching your system environment:

```powershell
git clone https://github.com/S-Elirch/Whisper-pipeline.git whisper-pipeline
cd whisper-pipeline
uv sync
uv run python ui\ui_server.py
```

Your browser will open `http://127.0.0.1:8765` automatically. Afterwards, you can launch directly via `ui.cmd` and close the terminal window to exit. For startup issues, see the [FAQ](docs/使用说明.md#14-常见问题).

The first time you open it, a guided tour walks you through placement, motion, loudness checks and export with a ~2-minute Japanese whisper demo script (*a library after closing*). See [Lite and Studio](docs/使用说明.md#3-lite-和-studio).

## Documentation

*(Note: the linked documentation files are currently written in Chinese.)*

| Document | Contents |
| :--- | :--- |
| [docs/使用说明.md](docs/使用说明.md) | Lite / Studio views, script management, importing audio & text, playback, export, and settings |
| [docs/接入AI.md](docs/接入AI.md) | Controlling scripts directly via MCP from Claude, Codex, DSH, etc. |
| [docs/开发说明.md](docs/开发说明.md) | Code structure, data formats, APIs, and testing |
| [docs/术语表.md](docs/术语表.md) | UI terminology and English / Japanese equivalents |
| [data/hrir/HRTF数据说明.md](data/hrir/HRTF数据说明.md) | Sources, citations, and modifications for HRTF and room IR data |
| [NOTICE.md](NOTICE.md) | Licenses and attributions for third-party data, demo audio, and dependencies |

## About This Project

* **Written with AI:** This is a vibe-coding project—the code is largely written by Claude and Codex. The codebase has not undergone professional code review.
* **Not an acoustics specialist:** My understanding of HRTF, binaural rendering and audio DSP is limited. The implementation draws on public papers and datasets (see [HRTF Data Notes](data/hrir/HRTF数据说明.md) and [Dev Notes · Rendering](docs/开发说明.md#6-渲染)), so the approach and parameters may not be optimal and could contain misunderstandings.
* **Tuned by ear:** Perceptual choices are based mainly on my own headphone listening rather than formal listening tests. Perceived localization can vary considerably across listeners and headphones.

## Feedback

This repository accepts Issues only; Pull Requests are turned off. The code is largely written by AI, and I am not able to review code written by others, so I could not maintain it over time.

* If something breaks, sounds different from what you set, looks wrong in method or acoustics, or you need a particular use case, please open an Issue and fill in the template. Describing what happens and what you have in mind is enough; no code needed.
* The code is released under AGPL-3.0, so you are free to fork and modify it; forks are not listed here and not supported.
* Issues are welcome in Chinese, English or Japanese. This is a personal project, so there is no fixed schedule for replies or fixes.

## Privacy

Runs strictly locally. The backend binds only to `127.0.0.1`, uploads no audio, and requires no account or API key. Your original audio files are never deleted, moved, or overwritten (see [Where Audio Files Live](docs/使用说明.md#45-音频放在哪)). Internet access is only needed during the initial installation (downloading uv, Python, and dependencies).

## The audio you process

This tool does not generate speech; it only spatializes audio you provide. Generate it with a TTS of your choice, record it yourself, or obtain it from a source you have the right to use. You are responsible for the rights, licenses and legality of the audio you process and publish with this tool; this project has nothing to do with it. If the audio comes from a TTS model, follow that model's license and usage restrictions. Do not imitate a real person's voice without their consent, and label synthetic speech as such when you publish it. See [NOTICE](NOTICE.md#你处理的音频) (Chinese).

## License

The source code is released under [AGPL-3.0](LICENSE). Bundled data assets carry their own licenses (see [NOTICE.md](NOTICE.md) for details):

* **HRTF data:** TH Köln (CC BY 4.0); see [HRTF Data Notes](data/hrir/HRTF数据说明.md)
* **Room impulse response:** Aachen Impulse Response Database, office measurement (MIT); full text in [data/room_ir/LICENSE_AIR.txt](data/room_ir/LICENSE_AIR.txt)
* **Guide demo audio:** Generated with Irodori-TTS; not the voice of any real person, and carries the model's audio watermark. This project claims no rights in it (CC0 1.0); please follow the model's usage restrictions when you use it (see NOTICE)

The optional **KEMAR HRTF libraries** (CC BY 4.0, ~59 MB) are not bundled in this repository; download them from [Releases](../../releases) and extract them into `data\hrir\` (see [User Guide · HRTF Libraries](docs/使用说明.md#63-hrir-库) for the differences between libraries).

Thanks to TH Köln, Leibniz Universität Hannover and RWTH Aachen for their public HRTF and room measurement data, and to the author of Irodori-TTS.
