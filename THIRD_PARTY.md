# 来源与修改记录

本项目基于 document97 的 midi-to-PianoMotion 开发。核对基准为原始提交 `d13786027f7871eab8771f68fe161d8bfa731546`，日期为 2026-10-20。随附的 LICENSE 与该提交的 LICENSE 逐字节一致。公开整理日期为 2026-12-02。[上游仓库](https://github.com/document97/midi-to-PianoMotion) · [固定提交](https://github.com/document97/midi-to-PianoMotion/commit/d13786027f7871eab8771f68fe161d8bfa731546)

| 发布文件 | 上游来源和本地处理 |
|---|---|
| `vendor/performer/{__init__,arm,checks,contacts,regions}.py` | 对应 `pianist/performer/` 下五个同名文件，按原样分发。提供手臂运动学、碰撞检测及琴键接触区域。 |
| `vendor/recorded_curve_io.py` | 上游 `pianist/lib/recorded_curve_io.py`，原样分发。负责精确保留 Blender 线性关键帧时间。 |
| `vendor/performer/pose.py` | 上游同名文件。本地调整白键前端可弹区域，适应黑键起点靠前的钢琴几何。该调整在 2026-10-27 的本地基线中已经存在。 |
| `vendor/performer/kinematics.py` | 上游同名文件。2026-12-02 修改了手部标定的读取路径，支持调用者自己的角色文件。 |
| `vendor/blender_curves.py` | 2026-12-02 选取上游 `pianist/performer/blender_main.py` 中的 `write_curve`、`continuous_quaternions`，以及 `pianist/lib/thumb_driver.py` 中的 `animation_curves`，组成只写指定动画通道的支持模块。 |

MIDI 时间轴、音符分手、指法搜索、初始手部动作和键盘动画来自上游。本仓库的扩展包括分节腰胸、肩肘反解、双手跨身优先级和轨迹连续性选择，以及为这些功能提供数据的 Blender 骨骼标定和动画曲线写入。上游新版也提供肩部运动和碰撞处理，此处记录的是随附代码与固定上游提交之间的来源关系。

NumPy 和 SciPy 按其自身许可独立安装。Blender 集成脚本使用 Blender 提供的 `bpy` 和 NumPy。

## English summary

The table identifies the six unchanged upstream files, two modified files, and the Blender curve helpers extracted from two source files. The upstream project is document97/midi-to-PianoMotion at `d13786027f7871eab8771f68fe161d8bfa731546`. The bundled AGPL-3.0 license is identical to the license at that revision. NumPy and SciPy are installed separately under their own licenses.
