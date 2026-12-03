# NOTICE

Whisper Pipeline — Copyright (C) 2026 Morino

**代码**以 [GNU Affero General Public License v3.0](LICENSE)（AGPL-3.0）发布。

仓库里**随附的数据和示例音频不适用 AGPL-3.0**，各自遵循下面写明的许可。再分发时请保留这些署名和改动说明。

本仓库不包含任何由商业插件测得的数据，也不包含任何真人的录音。

相关文档：[README](README.md) · [HRTF数据说明](data/hrir/HRTF数据说明.md)

---

## 数据

来源、引用、使用的文件和本项目做过的改动，见 [HRTF数据说明](data/hrir/HRTF数据说明.md)。

| 数据 | 位置 | 作者 / 出处 | 许可 |
| :--- | :--- | :--- | :--- |
| KU100 近场 HRIR | `data\hrir\field_ku100_nf_3d_ext2\`、`field_ku100_nf_3d\` | Johannes M. Arend, Annika Neidhardt, Christoph Pörschmann（TH Köln），https://zenodo.org/records/4297951 | CC BY 4.0 |
| KEMAR 近场 HRIR | Releases（`hrtf-kemar.zip`） | Yuqing Li, Joao Cardenuto, Fabio Di Giusto, Stephan Preihs, Jürgen Peissig（Leibniz Universität Hannover），https://zenodo.org/records/7626148 | CC BY 4.0 |
| 房间尾声 | `data\room_ir\air_office.*` | Aachen Impulse Response (AIR) Database v1.4，RWTH Aachen University，IKS | MIT，全文见 [LICENSE_AIR.txt](data/room_ir/LICENSE_AIR.txt) |

三份数据都经过本项目改动（坐标换算、电平、截短等）；KU100 的 0.25 m 一层有一部分是本项目**推算**的，不是实测值。详见 HRTF数据说明。CC BY 4.0 全文：https://creativecommons.org/licenses/by/4.0/

---

## 示例音频（`data\guide\heikan57_guide\audio\`，引导剧本用）

- 由 **Irodori-TTS v4 Large** 生成，含 Irodori 的音频水印。声音只用文字描述（caption）设计，参考音频也是模型自己生成的，**不是任何真人的声音**。共 30 条（20 句主音频 + 其中 10 句各 1 个备选）；每条音频旁的 `.txt` 是台词，`.json` 记录了模型、caption、种子和参数（参考音频只写文件名，不随仓库附带）。
- **权利：本项目对这 30 条示例音频（连同旁边的 `.txt`、`.json`）不主张任何权利**，按 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) 提供，任何人可以自由使用，不必署名。
- 生成所用的模型权重适用 Google 的 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)；该条款写明 Google 对生成物不主张权利，生成物及其后续使用由使用者负责。本仓库只含生成的音频，不含模型。
- 下面几点不是 CC0 的附加条件，而是提醒：使用这些音频时，请自行遵守 [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) 和 [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) v4-Large 模型卡上的伦理限制，例如不得用来冒充真实人物、不得用于欺骗或传播错误信息；请保留音频里的水印，公开使用时注明是合成语音。使用这些音频的后果由使用者自己负责。

---

## 你处理的音频

- 本工具**不生成语音**，只对你提供的音频做空间化处理。要处理的音频请你自己用 TTS 生成、自己录制，或从你有权使用的来源取得。
- 你用本工具处理、导出、发布的音频（包括其中的声音、台词和内容），相关的权利、许可和合法性都由你负责，与本项目及其作者无关。用 TTS 生成的音频，请遵守那个 TTS 模型的许可和使用限制。
- 未经本人同意，不要处理或发布模仿真实人物声音的音频；发布合成语音时请注明是合成的。
- 本工具按原样提供，不作任何保证（见 [LICENSE](LICENSE) 第 15、16 条）。

---

## 第三方软件

不随仓库分发，由 uv 按 `pyproject.toml` 安装。

| 软件 | 许可 |
| :--- | :--- |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| python-soundfile | BSD-3-Clause（内含 libsndfile，LGPL-2.1） |
| uv（Astral，安装用） | MIT / Apache-2.0 |
| FFmpeg（可选，读 mp3 / ogg 时用，需自己安装） | LGPL-2.1 / GPL |

---

## 商标

文中出现的产品名称（Neumann KU100、GRAS KEMAR 等）是各自所有者的商标，只用来说明数据是用什么测得的。本项目与这些公司、数据作者没有关联，也没有得到他们的认可。数据按原许可提供，原作者与本项目都不对数据作任何保证。
