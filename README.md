# PianoMotion-Posture

基于开源项目 **[document97/midi-to-PianoMotion](https://github.com/document97/midi-to-PianoMotion)**（第 2 代 `fp32-numba` 分支）构建的**高维可行管道（High-Dimensional Feasible Corridor）全身钢琴演奏姿态求解框架**，与米哈游无关。

本项目完整保留上游第 2 代算法的**指法规划、双腕轨迹、逐指触键 IK、踏板与头眼动画**能力，并在此基础上彻底重构了**全身演奏姿态（移臀弧线 + 三节腰胸协同 + 左右单肩 + 双臂防穿模 + 踏板联动双腿 FK）**的数学建模与求解方法。只需自备人物与钢琴 Blender 场景，下载本仓库即可直接端到端输入 MIDI、输出带试听音频的完整 Blender 演奏动画。

> **算法思路与完整数学推导**：详见 [docs/ALGORITHM_AND_MATH.md](docs/ALGORITHM_AND_MATH.md)（含 8 维降维、实体三节躯干 SDF、严格内切 Cholesky 椭球、无量纲双向预判 ADMM、生物力学惯量先验与 Bradley-Terry MAP 公式推导）。

> **上游致谢与引用**：本仓库中的 `upstream/pianist/` 模块完整沿用并致敬 **[document97/midi-to-PianoMotion](https://github.com/document97/midi-to-PianoMotion)**（`fp32-numba` 分支，AGPL-3.0），负责 MIDI 解析、两轮指法束搜索、双腕路径生成、逐指 IK、键盘/踏板/眼动与官方 `blend_audit.py` 审计。本项目新增的 `corridor/` 与解耦运行入口 `engines/` 在“双腕轨迹契约”之上实现全新的高维管道全身姿态求解，同时保留一键切换运行原版第 2 代算法（`upstream-v2`）的能力以便同曲对照。

---

## 核心思路与相对原版的主要改进

上游第 2 代算法采用“单臂独立扫肘弧 + 躯干交替让位”的串行回调模式，在大幅跨身、强低音区双臂逼近及多关节自然协同上存在局限。本项目将物理空间的复杂避障与协同问题转化为**高维配置空间中的“可行管道 + 曲线拉直”**问题，核心改进包括：

1. **以“双腕轨迹”彻底解耦指法与全身姿态（8 维紧凑管道状态）**
   - 离线建库阶段完全不涉及指法，仅面向 `(角色, 钢琴, 琴凳)` 资产构建合法动作边界；在线演奏阶段只读取上游生成的双腕轨迹 $(w_L(t), w_R(t))$ 与角色标定，求解 8 维全身紧凑姿态向量：
     $$q(t) = \big(\; s_{\text{hip}},\; \psi_{\text{yaw}},\; \theta_{\text{pitch}},\; \beta_{\text{side}},\; c_L,\; c_R,\; \phi_L,\; \phi_R \;\big)$$
   - 原版手指触键、琴键压深、踏板与头眼动画保持原封不动，保证触键精度不被破坏。
2. **踏板约束的臀部姿态弧线 + 逐帧双腿 FK 锁定（大幅移臀零滑步）**
   - 根据“右脚稳定触达延音踏板 + 左脚自然落位 + 合法大小腿膝角 + 琴凳有效面 + 大腿不顶琴键底板”离线导出 1 维臀部合法弧线 $\mathcal{H}_{\text{leg}}$（`corridor/hip_arc.py`）；
   - 写入 Blender 时同步求解逐帧 2-bone 双腿 FK 曲线（`corridor/blender_writer.py`），使大幅移臀（10–14 cm）过程中双脚脚踝漂移严格控制在 **`0.000 mm`**。
3. **三节腰胸解剖协同矩阵 $B$ + 左右单肩独立转动**
   - 通过可配置的 `rig_synergy.json` 将宏观转体、前倾、侧倾按不同解剖机制映射到三节脊柱与颈部稳态补偿（前倾集中在下腰并保持上背接近挺直、耦合微微耸肩；转体由腰胸合力分摊），叠加左右锁骨独立前送/微抬，显著提升远端与跨身可达性；更换不同脊柱节数的角色仅需调整配置。
4. **实体三节躯干凸包 SDF + GPU 1 cm 严格内切椭球边界库**
   - 在三节腰胸各自刚体局部坐标系下离线预计算 2D 实心凸包半空间方程（`SolidTorsoSDF`），彻底消除表面点云距离导致的“空心胸腔穿模误判”；
   - 利用臀部局部坐标系不变性与左右手单肩可分离性，通过 PyTorch CUDA（支持 CPU 回退）在 ~2 分钟内离线扫描全键盘 1 cm 网格，按众数中心拟合**严格内切 5D 正定椭球** $(c, Q = LL^T)$（排除所有躯干穿模候选点，不在非凸胸腔障碍上跨桥）；在线通过 Cholesky 因子 $L$ 三线性插值，严格保持对称正定性。
5. **无量纲连续时间双向预判 ADMM 平滑 + 生物力学双层限幅 + 保平台削峰与物理惯量负荷均衡**
   - **双向预判**：以各关节物理预判时间常数 $\tau_a, \tau_j$ 构造无量纲全曲对称带状矩阵（`corridor/tube_solver.py`），在到达大跨度或跨身乐句前约 `0.4–0.6 s` 提前顺滑启动；
   - **分关节 1/2/3 阶导双层限幅**：结合人体生物力学文献为速度、加速度、急动度分别设置舒适软上限（二次平滑阻尼）与生理硬上限（ADMM 闭式截断）；
   - **保平台削峰 + 物理惯量负荷均衡**（`corridor/physics_prior.py`）：按体段转动惯量、重力回复力矩与琴凳静摩擦计算客观无量纲偏好尺度 $R_{i,\text{pref}}$，配合单调端点包络削峰器（阶跃保持平台零衰减、仅削多余往返尖峰）与严格凸 $\ell_2+\ell_4$ 负荷均衡，自动把短时过度位移分摊给当下相对空闲的上半身部位；
   - **在线实体管壁投影**：ADMM 迭代中直接叠加 8 维耦合的 `SolidTorsoSDF` 梯度投影与双臂胶囊互避（动态激活分块项 $Q_{LR}$），守住硬零穿模底线。
6. **上游分流提速 + 可选 Blender 原生 3D 偏好校准（Bradley-Terry MAP）**
   - 运行 `corridor-v3` 时自动分流跳过上游冗余的 `elbows`、`reaim`、`attitude` 阶段（零修改 `upstream/`），单曲整体求解提速约 **35%–40%**；
   - 内置轻量 Blender 3D 视口 A/B 评审面板（`corridor/blender_rlhf_panel.py`）与严格凸 Bradley-Terry MAP 估计器，可选通过少量 3D 偏好对比进一步个性化校准各关节自然度权重。

---

## 实测效果与局限

在 D4 键对齐人物中心（`X = 0`）的测试场景上，对完整 5 分钟高密度曲目 *Lightning Moment*（3,095 音 / 18,397 帧）与强低音跨身曲目 *红色高跟鞋*（10,542 帧）的实测表现如下：

| 指标 | *Lightning Moment*（5 分钟完整版） | *红色高跟鞋*（开场极端双低音） |
|---|---:|---:|
| 实体躯干最差间隙（容差 `-8 mm` 轻微袖口擦碰） | `L: -8.32 mm / R: -8.29 mm` | `L: -7.37 mm / R: -8.30 mm` |
| 超容差实体穿模帧 / 严重穿胸帧（>20 mm） | **`0 / 0`** | **`0 / 0`** |
| 双臂超伸帧 `stretch_frames` | **`L: 0 / R: 0`** | **`L: 0 / R: 0`** |
| 双臂最小胶囊间隙 `interarm_min_gap_mm` | `53.0 mm` | `42.7 mm` |
| 移臀弧线实际行程 `hip_slide_mm` | `[-100.6, +28.8] mm` | `[-77.8, +1.3] mm` |
| 脚踝踏板漂移 `ankle_drift_mm` | **`L: 0.000 / R: 0.000 mm`** | **`L: 0.000 / R: 0.000 mm`** |
| Blender 原生蒙皮触键误差 `worst_pad_difference_mm` | **`0.032 mm`**（154 帧抽检） | **`0.004 mm`**（88 帧抽检） |
| 官方 `blend_audit.py` 审计 | **通过** | **通过** |

**当前局限（与上游一致并补充本架构边界）**：
- **V1 掌面解耦假设**：当前版本默认手掌中心轴近似平行 `+Y`（以保持与指法 100% 纯粹解耦），后续计划在 V2 中引入手腕水平偏转角 $\gamma_{\text{palm}}$ 进一步优化极限低音跨身腕姿；
- **漏音与双手交叉**：指法规划与省略规则沿用上游第 2 代，极限超跨度音符会按声部优先级省略；当前仍不支持真正上下交错的双手交叉弹法；
- **只做演奏骨骼动画**：不包含情感面部表情与头发/裙摆布料物理模拟，也不包含渲染出片流程；
- **版权资产不随仓库分发**：开发测试所用角色、钢琴与曲目 MIDI 均不公开，需自行准备并按说明导出标定。

---

## 仓库里有什么

只有纯算法与轻量化工具脚本，不含任何版权模型、音频成品或大容量音源。

| 文件夹 / 文件 | 来源 | 内容 |
|---|---|---|
| `corridor/schema.py` | **本项目新增** | 8 维高维管道数据契约、解剖协同矩阵 $B$、生理硬限与分关节 1/2/3 阶导双层限幅配置 |
| `corridor/asset_export.py` | **本项目新增** | Blender 一次性角色资产提取（三节腰胸形变点云、臂长与袖口半径、腿脚/踏板/琴凳几何、`rig_synergy.json`） |
| `corridor/hip_arc.py` | **本项目新增** | 踏板约束臀部合法姿态弧线离线求解 + 逐帧 2-bone 双腿 FK 锁定求解器 |
| `corridor/kinematics_core.py` | **本项目新增** | 三节腰胸协同正运动学、单肩锁骨运动学、解析肘圆 IK 与 3 节刚体实体凸包 `SolidTorsoSDF` |
| `corridor/atlas_builder.py` | **本项目新增** | PyTorch CUDA（支持 CPU 回退）离线 1 cm 网格 4 级早筛与严格内切 5D Cholesky 椭球边界库构建器 |
| `corridor/physics_prior.py` | **本项目新增** | 零标注生物力学惯量/静摩擦先验、单调包络保平台削峰器、$\ell_2+\ell_4$ 负荷均衡与 Bradley-Terry MAP 估计器 |
| `corridor/tube_solver.py` | **本项目新增** | 在线高维管道拼装、无量纲连续时间双向预判 ADMM 平滑器、双层导数投影与在线实体 SDF 管壁投影 |
| `corridor/blender_writer.py` | **本项目新增** | 全身骨骼与逐帧双腿 FK 写回 Blender、原生蒙皮触键抽检与脚踝漂移审计 |
| `corridor/rlhf_reward.py` & `blender_rlhf_panel.py` | **本项目新增** | 轻量自然度偏好模型 $R_\theta$ 与 Blender 原生 3D 视口 A/B 评审侧边栏 |
| `engines/` | **本项目新增** | 统一解耦 CLI 入口（`run.py`、`protocol.py`、`registry.json`）及 `corridor_v3.py`（分流提速版）/ `upstream_v2.py` 双引擎适配器 |
| `scripts/` | **本项目新增** | Blender 便携启动脚本（`run_blender_v2.py`）与 3D 评审面板启动脚本 |
| `upstream/pianist/` | **引用自上游原作者** | 完整保留 [document97/midi-to-PianoMotion](https://github.com/document97/midi-to-PianoMotion)（`fp32-numba`）指法规划、双腕路径、逐指 IK、键盘/踏板/眼动与 `blend_audit.py` |
| `assets/calibration/` | **本项目新增** | 标准 MMD 骨骼手部标定格式参考模板（`hand_calibration.mmd_template.json`）及键盘/可达半径示例表 |
| `docs/` | **本项目新增** | [ALGORITHM_AND_MATH.md](docs/ALGORITHM_AND_MATH.md)（完整实现思路、算法原理与数学形式）与 [架构拆解与模块划分.md](docs/架构拆解与模块划分.md) |

---

## 依赖

- **Python 3.12+**，安装核心求解依赖：
  ```bash
  pip install -r requirements.txt
  ```
  其中 `numpy`、`scipy`、`mido`、`numba` 为必需依赖（上游指法与双腕内核使用 `numba` JIT 编译）；离线构建 1 cm 边界库（`corridor/atlas_builder.py`）推荐安装带 CUDA 的 **PyTorch**（约 2 分钟完成全库构建，无 GPU 时自动回退 CPU）。
- **Blender 5.2+**（用于导出角色资产、写入最终动画与执行 `blend_audit.py`；无需在 Blender 内置 Python 中安装 `numba` 或 `scipy`）。
- **试听音频引擎**（上游管线生成 `preview.wav` 必需）：
  - [FluidSynth](https://github.com/FluidSynth/fluidsynth/releases)（解压至 `upstream/tools/fluidsynth/` 或用 `PIANOMOTION_FLUIDSYNTH` 指定路径）；
  - 钢琴 SF2 音源（如 [Hugging Face 镜像](https://huggingface.co/datasets/projectlosangeles/soundfonts4u) 中的 `Dore Mark's Fazioli F308-v2.6.sf2`，放至 `upstream/tools/fazioli/` 或用 `PIANOMOTION_SOUNDFONT` 指定路径）。
- **测试环境**：Windows 11、Python 3.12、PyTorch CUDA 12.8（RTX 5060 Laptop）、Blender 5.2.3 LTS。

---

## 适配自己的角色并快速上手

### 1. 准备 Blender 场景与手部标定
与上游 [midi-to-PianoMotion](https://github.com/document97/midi-to-PianoMotion) 场景规范完全兼容：
- **坐标系与对齐**：世界坐标系满足 `+X` 低音→高音、`+Y` 人物→琴键、`+Z` 朝上（1 单位 = 1 米）。**强烈建议将人物骨盆/正中心对齐世界 `X = 0.000 m`，左右平移钢琴使中央 `D4`（`key_62`）落在 `X = 0.000 m`**（避免角色天然偏离键盘对称中心）；
- **骨架与蒙皮**：使用标准 MMD 骨骼名（`腰`/`下半身`/`上半身`/`上半身3`/`上半身2`/`左肩`/`右肩`/`左腕`/`左ひじ`/`左手首`/`左足`/`左ひざ`/`左足首` 等），坐姿烘焙至 FK 腿骨并禁用腿部 IK 与第三方刚体约束；蒙皮修改器关闭双四元数保体积；
- **场景对象**：88 个琴键 `key_21`…`key_108`、琴凳面 `bench_seat`（凳腿 `bench_leg*`）、琴键底板与延音踏板对象（均支持上游环境变量覆盖）；
- **手部标定 JSON**：按自己的模型准备 `assets/calibration/hand_calibration.json`（`schema: all-digit-calibration`，可直接参考本仓库提供的标准 MMD 格式模板 `assets/calibration/hand_calibration.mmd_template.json` 填写，也可用 `PIANOMOTION_HAND_CALIBRATION` 指定自定义路径）。

### 2. 一次性离线导出与构建角色边界库（同一角色只需做一次）
```bash
# 设置角色与工具路径（也可写入 engines/registry.json）
export PIANOMOTION_HAND_CALIBRATION=assets/calibration/hand_calibration.json
export PIANOMOTION_FLUIDSYNTH=/path/to/fluidsynth
export PIANOMOTION_SOUNDFONT=/path/to/Fazioli.sf2

# (1) 导出上游 rig.json、躯干轮廓与手指活动包络表
blender -b assets/scene/your_scene.blend --python-exit-code 1 \
    --python upstream/pianist/performer/rig_export.py -- --output cache/rig_v2.json
PYTHONPATH=upstream/pianist PIANOMOTION_RIG=cache/rig_v2.json PIANOMOTION_ENVELOPES_OUT=cache/pad_rom_envelopes_v2.json \
    python -m performer.hand_ranges

# (2) 导出高维管道资产包（三节腰胸点云、腿脚踏板几何、协同矩阵 rig_synergy.json）
blender -b assets/scene/your_scene.blend --python-exit-code 1 \
    --python corridor/asset_export.py -- --out-dir cache

# (3) 计算踏板约束臀部合法弧线 (cache/hip_arc.npz)
python corridor/hip_arc.py

# (4) GPU 离线构建 1 cm 实体躯干 SDF 内切椭球边界库 (cache/corridor_atlas.npz，约 2 分钟)
python corridor/atlas_builder.py
```

### 3. 输入任意 MIDI，一键生成完整 Blender 演奏动画
准备一个任务请求 JSON（例如 `job.json`）：
```json
{
  "api_version": 2,
  "task": "generate",
  "algorithm": "corridor-v3",
  "scene": "default",
  "soundfont": "fazioli",
  "midi": "path/to/your_piece.mid",
  "output_dir": "output/your_piece",
  "run_audit": true
}
```
运行统一 CLI 入口（支持将 `algorithm` 切换为 `upstream-v2` 运行原版第 2 代算法做同曲对照，也可添加 `"end_seconds": 30` 做快速试跑）：
```bash
python engines/run.py --request job.json
```

运行完成后，`output/your_piece/` 目录将生成：

| 文件 | 说明 |
|---|---|
| `performer.blend` | 含完整全身骨骼、逐帧踏板联动双腿 FK、琴键、踏板、头眼与试听音轨的成品动画 |
| `preview.wav` | 严格按实际演奏与踏板切音渲染的试听音频 |
| `motion.npz` | 60 fps 全部骨骼曲线及 8 维高维管道轨迹 `corridor_q`、椭球行列式与边界裕度 |
| `plan.json` | 逐音指法规划与省略明细 |
| `report.json` | 听感保真度、实体躯干最差间隙、各关节归一化负荷率、原生触键抽检、脚踝漂移与各阶段耗时 |

### 4. 可选：Blender 原生 3D 偏好校准（轻量化 RLHF / MAP）
如需让各关节负荷分配进一步贴合个人审美，可在 Blender 中载入 `corridor/blender_rlhf_panel.py`，在真实 3D 视口内对 30–60 组同腕位不同分摊姿态做 A/B 点选，再用 `corridor/physics_prior.py`（Bradley-Terry MAP）或 `corridor/rlhf_reward.py` 拟合偏好权重。

---

## 致谢与许可证

- 本项目深度基于并完整保留了 **[document97/midi-to-PianoMotion](https://github.com/document97/midi-to-PianoMotion)**（`fp32-numba` 分支）的指法规划、手部逆运动学与 Blender 渲染管线，特此向原作者 **document97** 致以诚挚谢意！
- 遵循上游开源协议，本项目继续以 **[AGPL-3.0](LICENSE)** 协议开源。
