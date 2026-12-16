# Vibe Motion · 众擎 T800 Pro

**Zero-shot 动作规划**　从一句任务描述和机器人资产出发，无需事先采集同类示范。默认 25 DOF，腕部和手指 18 轴锁零，输出 50 fps Motion NPZ 和 GIF。

[规划 SOP 与仓库 Skill](.agents/skills/vibe-motion/SKILL.md) · [逐帧校验](reports/validation.json)

![T800 Pro 运动学回放，闪身步、运球转身与双手抬箱，26.22 秒](previews/vibe_motion.gif)

## Zero-shot Motion Planning SOP

1. **定义成功条件。** 将指令写成初态、目标、方向、次数、幅度和时长，选出可从轨迹直接验证的指标。
2. **检查可达性。** 按机器人尺寸、关节限位和物体几何确定站位，试解关键姿态。
3. **倒推接触时序。** 从目标倒排双脚支撑、手部接触、物体释放与落地。先排接触，再排骨盆、肩肘和视线。
4. **求解全身轨迹。** 在 50 Hz 时间轴上联合处理限位、速度、平滑、碰撞与接触。交互动作同步求手和物体的相对位姿。
5. **按指标验收。** 检验动作目标、脚滑、自碰和接触误差。回看 GIF，定位失败帧，修正关键姿态或时序后重算。

在本仓库调用 `$vibe-motion`，给出动作意图即可。参考视频可选。

## 动作示例

| 动作 | 帧数 | 时长 | Motion | 浅色视角 | 评测视角 |
|---|---:|---:|---|---|---|
| 闪身步 · 可循环 | 166 | 3.32 s | [NPZ](motions/sidestep.npz) | [GIF](previews/sidestep.gif) | [GIF](previews/lab/sidestep.gif) |
| 篮球 · 运球、转身、托球、抖肩 | 930 | 18.60 s | [NPZ](motions/basketball.npz) | [GIF](previews/basketball.gif) | [GIF](previews/lab/basketball.gif) |
| 桌前抬箱 · 双手夹持 | 215 | 4.30 s | [NPZ](motions/box_lift.npz) | [GIF](previews/box_lift.gif) | [GIF](previews/lab/box_lift.gif) |

- 闪身步先虚晃，再向右切步、并脚、反向回位。骨盆横向跨度约 64 cm。
- **篮球动作有视频参考。** 运球、转身和抖肩的节奏按 T800 Pro 的步幅和锁腕条件重新编排。原片未随仓库发布，复现只需仓库内的动作脚本和资产。11 次运球落地，含 5 次胯下换手。转身时双手护球，转球时用掌面承托。球出画后仍有完整的弹跳与滚动轨迹。
- 桌面高 78 cm，箱子尺寸 26 × 41.2 × 26.8 cm。第 76 帧夹紧，第 92 帧开始提起，抬高 29 cm，回落 1 cm 后抱稳。帧号从零开始。

这是运动学参考数据。接触和物体姿态随时间记录，尚未经过闭环策略跟踪或实机测试。

## 读取数据

每个 NPZ 可用 `np.load(path, allow_pickle=False)` 打开。25 个关节的顺序见 [source.json](assets/t800pro/source.json) 中的 `joint_order`。坐标采用米、秒、弧度，右手系，Z 向上。初始朝向约为 +X，机器人左侧为 +Y。

| 字段 | 约定 |
|---|---|
| `fps`、`timestamps_s`、`phase_frame`、`phase_name` | 50 Hz，每帧 20 ms，阶段起始帧及名称 |
| `root_pos`、`root_quat`、`dof_pos`、`joint_names` | 原生接口，分别为 T×3、T×4、T×25、25。四元数为 **XYZW** |
| `qpos`、`qvel` | MuJoCo 可直接使用。T×32 的 qpos 为 XYZ、**WXYZ**、25 关节角。T×31 的 qvel 中自由根的角速度在根坐标系 |
| `body_names`、`body_pos`、`body_quat`、`com_pos` | 46 个连杆的世界位姿和机器人质心。所有以 `_quat` 结尾的字段均为 XYZW |
| `dof_vel`、`*_lin_vel`、`*_ang_vel` | 关节速度，以及根、连杆和物体的世界系线速度与角速度。内部帧用中心差分，端点用单边差分 |
| `object_names`、`object_shape`、`object_size`、`object_pos`、`object_quat` | 按物体名排列，给出完整尺寸及中心位姿。球直径 24 cm。桌子位姿和尺寸以桌板为准。无交互时物体维度为 0 |
| `side_names`、`foot_contact`、`hand_contact` | 左、右两列。分别记录支撑脚和手与首个物体的接触 |
| `contact_points`、`contact_valid` | T×2×3×3 世界坐标及 T×2×3 有效位。篮球用首槽，纸箱依次为掌面、食指、中指 |
| `object_floor_contact`、`box_table_contact` | 逐帧标注球触地和纸箱接触桌面 |
| `locked_joint_names`、`locked_joint_pos` | 18 个锁定关节及固定角度 |

## 回放和复现

仓库已带回放网格、贴图及接触数据。建议 Python 3.11–3.13，系统需有 FFmpeg、ffprobe 和可用的 OpenGL 后端。默认使用 EGL，可设置 `MUJOCO_GL=osmesa`。安装 gifsicle 后会额外压缩 GIF。

```bash
python -m pip install -r requirements.txt
python .agents/skills/vibe-motion/scripts/bake.py .agents/skills/vibe-motion/assets/wave.py
python -m vibe.replay
python -m vibe.replay --style lab
python -m vibe.replay --overview-only
python -m vibe.verify --media
```

`python -m vibe.generate` 可从[动作编排](vibe/actions.py)和[篮球编排](vibe/basketball.py)重新求解三条轨迹。加入 `--output build/new` 可单独导出。回放脚本支持 `--source build/new --output build/new_preview`。运行 `python -m vibe.import_assets --unpack build/robot` 可得到能直接用 MuJoCo 打开的机器人 XML 和相对路径网格。

[资产与渲染来源](assets/README.md) · [验证脚本](vibe/verify.py) · [测试](tests/)
