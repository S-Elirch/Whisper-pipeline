# HRTF 数据说明

本项目用到的 HRTF（HRIR）数据都来自公开数据集，许可为 **CC BY 4.0**（https://creativecommons.org/licenses/by/4.0/）。
下面写明每个库的来源、引用、使用的文件、覆盖范围，以及本项目做过的改动。再分发这些数据时，请保留这份说明。

数据按原许可提供，原作者与本项目都不对数据作任何保证。文中出现的产品名称（如 Neumann KU100、GRAS KEMAR）
是各自所有者的商标，只用来说明数据是用什么测得的；本项目与这些公司、数据作者没有关联，也没有得到他们的认可。

界面里「库说明与数据范围」只放简短的署名；完整内容以本文件为准。

---

## KU100 近场（两个库）

两个库用的是同一组原始数据：HRIR_CIRC360_NF025（0.25 m 水平面）、HRIR_L2702_NF050 / 075 / 100 / 150（全球面）。
0.5 m 以上两个库相同，区别只在 0.25 m 一层。

| 库（下拉框里的名字 · 文件夹） | 0.25 m 一层 | 在哪 |
| --- | --- | --- |
| KU100 · 0.25 m 水平实测 + 仰角推算（`field_ku100_nf_3d_ext2`） | 水平面实测；离开水平面的方向推算 | 仓库里，**默认** |
| KU100 · 纯实测（0.25 m 只有水平面）（`field_ku100_nf_3d`） | 只有水平面实测 | 仓库里 |

- **来源**：Johannes M. Arend, Annika Neidhardt, Christoph Pörschmann（TH Köln）：
  *Spherical Near-Field (NF) HRIR Compilation of the Neumann KU100*。https://zenodo.org/records/4297951
- **引用**：J. M. Arend, A. Neidhardt, C. Pörschmann, "Measurement and Perceptual Evaluation of a Spherical Near-Field
  HRTF Set", Proc. 29th Tonmeistertagung – VDT International Convention, 2016, pp. 356–363；
  C. Pörschmann, J. M. Arend, A. Neidhardt, "A Spherical Near-Field HRTF Set for Auralization and Psychoacoustic
  Research", Proc. 142nd AES Convention, Berlin, 2017, Engineering Brief 322。
- **测量**：Neumann KU100 人工头，消声室实测。全球面数据为 2702 个方向；水平面数据每 1° 一个方向。
- **覆盖范围**：0.5、0.75、1.0、1.5 m 为全球面；0.25 m 原始数据只有水平面。
- **本项目的改动**
  - 换算成本项目的坐标约定（方位正 = 右）。
  - 按数据发布方的增益表（NF_Datasets_Gains_infos.pdf：0.25 m 0 dB、0.5 m −9.65、0.75 m −12.1、1.0 m −15.7、
    1.5 m −20.4 dB）恢复各距离之间的电平差。
  - 0.25 m 一层的推算（中间结果，不单独发布）：这些是**推算值，不是实测**。取 0.5 m 全球面实测，各耳乘以 0.25 m 与 0.5 m
    水平面实测的幅度之比；抬高的方向按偏侧角（与两耳连线的夹角）借用水平面上对应方向的比值，前后半球按极角加权；
    水平面附近用 1/12 倍频程、离开水平面 20° 以上用 1/3 倍频程平滑后的比值（限幅 ±30 dB），以最小相位滤波器施加，
    时间差沿用 0.5 m。依据：Brungart & Rabinowitz 1999（JASA 106(3)）。本项目在 1.0→0.5 m 上验证过同样的方法：
    同侧耳误差中位数约 0.5–0.7 dB，侧面 500 Hz 耳间电平差误差 0.13 dB。其余距离与原数据相同。
  - `field_ku100_nf_3d_ext2` 的 0.25 m 一层：水平面用 CIRC360 的 360 个实测点（每 1°，原样）；离开水平面的方向
    取上面的推算值。离水平面 20° 以内的推算点逐渐向同方位的实测靠拢：幅度差按
    1/6 倍频程平滑、限幅 ±20 dB，以最小相位滤波器施加，到达时间差以分数延迟施加；权重 ½(1 + cos(π·|仰角| / 20°))，
    水平面上为 1、20° 处为 0。其余距离与 `field_ku100_nf_3d` 相同。
  - `field_ku100_nf_3d` 的 0.25 m 一层只有水平面，抬高的方向会落在数据范围以外（见文末「超出数据范围的位置」）。
    听感上：在 0.25 m 让声音越过头顶（从一侧耳边经头顶到另一侧）时，用这个库会在头顶正中突然换到另一侧，而不是连续移过去。
    要做贴耳的越顶、仰角移动，请用默认库 `field_ku100_nf_3d_ext2`。
- **所有方向平均后的响应**（本项目 `tools\field_df.py` 计算，约 1 m，相对 1 kHz）：200 Hz–12.5 kHz 之间在 −3.7…+0.2 dB。

## KEMAR 近场 · 实测（`field_kemar_nf_3d`）与 KEMAR 近场 · 仿真（`field_kemar_sim_3d`）

两个库都不在仓库里，在 Releases 下载 `hrtf-kemar.zip`，解压到 `data\hrir\`。

- **来源**：Yuqing Li, Joao Cardenuto, Fabio Di Giusto, Stephan Preihs, Jürgen Peissig
  （Institut für Kommunikationstechnik, Leibniz Universität Hannover）：
  *A near-field Head-Related Transfer Function data set of KEMAR with high distance resolution and multiple
  elevations*，AES Convention 154, Paper 72（2023）。数据：https://zenodo.org/records/7626148
- **使用的文件**：KEMAR_NFHRIRmea_1cm.sofa（实测）、KEMAR_NFHRIRsim_1.5cm.sofa（仿真）。
- **测量 / 计算方式**（按数据发布方的说明）：
  - 实测：GRAS KEMAR 45BB 人工头；声源连续移动，NLMS 自适应滤波求出 HRIR。
  - 仿真：KEMAR 45BB 的人体测量耳廓模型，Simcenter 3D 数值计算。
- **覆盖范围**（本项目保留的部分）
  - 实测：0.2–1.1 m 共 18 档，方位每 5°；仰角 −25…35°，最近几档更窄（0.2–0.22 m 为 −5…35°，0.24 m −10…35°，
    0.26 m −15…35°，0.28 m −20…35°）。
  - 仿真：0.3–1.11 m 共 19 档；0.66 m 以上为全球面，更近时下方缺一部分
    （0.3 m 为 −40…90°，0.525–0.615 m 为 −75…90°）。
- **本项目的改动**
  - 换算坐标；IR 截短到 128 抽头（末尾淡出）；按上面的范围抽取距离，中间由软件插值。
  - 各距离之间的电平是本项目按物理模型**估计**的（点声源 1/√(r²+a²)，a = 8.75 cm，用正前 / 正后方 200–800 Hz
    电平校准），不是数据发布方给的值。
- **所有方向平均后的响应**（本项目 `tools\field_df.py` 计算，相对 1 kHz）：
  - 实测（1.0 m）：最高 +12.3 dB（约 3.1 kHz），最低 −4.5 dB（约 11.8 kHz）。只按 −5…35° 的数据加权。
  - 仿真（1.02 m）：最高 +14.6 dB（约 4.2 kHz），最低 −2.1 dB（约 200 Hz）。

---

## 房间尾声（空间量用，`data/room_ir/air_office.*`）

- **来源**：Aachen Impulse Response (AIR) Database v1.4，RWTH Aachen University，Institute of Communication Systems (IKS)。
  https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/
- **引用**：M. Jeub, M. Schäfer, P. Vary, *A Binaural Room Impulse Response Database for the Evaluation of
  Dereverberation Algorithms*，Proc. International Conference on Digital Signal Processing (DSP)，2009。
- **使用的文件**：air_binaural_office_1_1_1.mat、air_binaural_office_0_1_1.mat（办公室，人工头，声源距离 1 m）。
- **许可**：MIT。许可全文在 `data/room_ir/LICENSE_AIR.txt`（原压缩包未附，按 IKS 官网声明补写，文件开头有说明）。
- **本项目的改动**：只取一个头部朝向；直达声起点后 2.5 ms 以内置零（直达声改由 HRTF 库渲染）；按噪声底截断并淡出；
  重采样到 48 kHz；电平按直达声能量归一。混响时间 T30 约 0.53 s。
  渲染时按「空间量」缩放尾声长度（×0.7…×1.3，乘指数包络，不重新合成），声源越近送进房间的信号越小（贴耳约 −12 dB）。
- 数据按原许可提供，原作者与本项目都不对数据作任何保证。

---

## 本项目由数据算出的东西（不是原数据的一部分）

- **库均衡曲线**（`field_info.json` 的 `df_eq`）：所有方向、两耳的能量按面积加权平均，1/3 倍频程平滑，
  1 kHz 为 0 dB。参考：Møller 1992（Applied Acoustics 36:171–218）；Larcher, Jot & Vandernoot 1998（AES 105th Conv., Paper 4858）。
- **超出数据范围的位置**：按该距离的仰角边界计算，不做外推。
