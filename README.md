# PianoMotion Posture

**为 Blender 钢琴演奏动画求解肩肘、腰胸与跨身触键姿态。**

[English](README.en.md) · [快速开始](#快速开始) · [生成动画](#生成动画) · [验证与局限](#验证与局限)

当右手伸向低音区时，即使手指对准了琴键，手肘仍可能撞进躯干，或者把另一只手挤出原来的演奏位置。这个研究原型从已规划的演奏轨迹出发，联合求解肩肘与上半身，让琴键、腕位和双手活动空间共同决定姿态。求解在本机 CPU 上运行。

```mermaid
flowchart LR
    A["上游：指法计划与原始轨迹"] --> C["跨身判断、肩肘反解、连续姿态选择"]
    B["角色标定"] --> C
    C --> D["姿态曲线与逐帧误差"]
    D --> E["写入 Blender 演奏副本"]
```

## 动作算法

- **识别跨身侧。** 依据实际按下的琴键和肩根位置判断跨身方向。候选优先保护跨身侧的触键和手臂路线，再评估顺手侧的可达性。沿用上游的音符、左右手与指法安排。
- **联合求解肩肘和腰胸。** 从腕位反推肘部候选，结合键面高度、腕角、躯干和双臂间距检查姿态。转身分配给三节腰胸骨骼，前倾沿转身后的朝向叠加。
- **选择连续姿态。** 比较相邻帧的身体角度、大臂方向和腕位变化，在可接受的候选中选择整段轨迹。输出分别记录指腹触键误差和应急腕位修正幅度。

## 快速开始

在仓库根目录运行以下命令。本地验证使用 Python 3.12、NumPy 和 SciPy。五项合成数据测试无需 Blender、角色模型或 MIDI 文件。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python solve_posture.py --help
```

## 生成动画

以下命令供已经准备好演奏素材的使用者运行。本地使用 Blender 5.2 验证。若终端找不到 `blender`，可填写其可执行文件的完整路径。

1. **准备同一次演奏。** 用 document97 的兼容上游版本生成 `plan.json`、`motion.npz` 和带琴键、踏板及预览音轨的 `performer.blend`。将这三个文件放在示例命令使用的 `song/` 中。上游用 `pianist/performer/rig_export.py` 导出骨架标定，再用 `pianist/performer/blender_main.py` 生成演奏。[上游 d137860 的场景与生成步骤](https://github.com/document97/midi-to-PianoMotion/blob/d13786027f7871eab8771f68fe161d8bfa731546/README.md#用自己的角色)
2. **导出角色标定。** 从上游取得同一角色的中立坐姿 `rig.json` 和 `hand_calibration.json`。复制示例为 `mapping.json`，替换对象名、骨名和蒙皮顶点组。三节腰胸骨按从骨盆到胸部的父子顺序填写。用与上游标定相同的中立坐姿运行导出器，输出目录须是新目录。导出后把角色自己的 `hand_calibration.json` 放入该目录。[骨骼映射模板](examples/rig-mapping.json)

   ```bash
   blender -b seated-neutral.blend --python-exit-code 1 -P integrations/export_calibration.py -- --map mapping.json --rig upstream-rig.json --output calibration
   ```

3. **求解并写入副本。** 将 `CharacterArmature` 换成动画场景中实际的骨架对象名。输出文件名须可用。

   ```bash
   python solve_posture.py --rig-dir calibration --plan song/plan.json --motion song/motion.npz --output result/posture.npz
   blender -b song/performer.blend --python-exit-code 1 -P integrations/apply_blender.py -- --armature "CharacterArmature" --rig calibration/rig.json --posture result/posture.npz --output result/performance.blend
   ```

| 输入或输出 | 内容 |
| --- | --- |
| `plan.json` | 每个音的 MIDI 音高、所属手和手指、触键与物理松键时间。 |
| `motion.npz` | 采样时间、键深曲线、双腕轨迹和手指关节参数。 |
| `calibration/` | `rig.json`、`spine_skin.npz`、`collision_source.npz` 和自备的 `hand_calibration.json`。 |
| `posture.npz` | 腰胸、肩、手臂和手指的姿态曲线，以及按帧和左右手排列的 `pad_error_mm` 与 `wrist_correction_mm`。 |
| `performance.blend` | 写入新姿态曲线的演奏副本，使用基础场景的琴键、踏板和音轨。 |

场景使用米为单位，+X 指向高音区，+Y 指向键盘，+Z 指向上方。输入轨迹和基础动画须来自同一剪辑及演奏起点，时间以 Blender 第 1 帧为零点。求解按 24 Hz 采样，写入时按场景帧率换算。程序在 Windows 使用同卷重命名写出新文件，其他平台的输出目录须支持硬链接。

## 验证与局限

本版本是 v7 研究原型。以下是《Lightning Moment》开发用角色的同帧检查，统计范围是所列帧。

| 帧 | 观察 |
| --- | --- |
| 3637 | 右袖臂与躯干相交的网格三角形从 v6 的 18 对降到 v7 的 0 对。v7 双手最大指腹触键偏差约 38.6 毫米。 |
| 1727 | 顺手侧左小指仍偏离约 156 毫米，说明保护跨身侧后，另一只手可能需要更大的活动空间。 |

极端和弦可能触发腕位修正，连续帧也仍可能出现转身跳变。角色和曲目素材由使用者准备，数值会随骨架、标定和演奏变化。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| [`solve_posture.py`](solve_posture.py) | 命令行入口，读取演奏与标定，输出动作曲线。 |
| [`posture/`](posture/) | 跨身判断、手部接触、肩肘与腰胸求解、连续轨迹选择。 |
| [`integrations/`](integrations/) | Blender 标定导出和动画曲线写入。 |
| [`vendor/`](vendor/) | 求解和写入所需的上游运动学、接触几何与曲线工具。 |
| [`tests/`](tests/) | 五项无资产测试，覆盖跨身分类、候选优先级、肘部纵深、指腹落点和相邻帧选择。 |

## 来源与许可证

上游 document97/midi-to-PianoMotion 提供 MIDI 读取、指法规划和初始演奏轨迹。本项目围绕这些输入实现 v7 姿态求解与 Blender 集成，兼容基线为 `d137860`。源码按 GNU AGPL v3 分发。[上游版本](https://github.com/document97/midi-to-PianoMotion/tree/d13786027f7871eab8771f68fe161d8bfa731546) · [第三方代码清单](THIRD_PARTY.md) · [许可证](LICENSE)
