# 从参考到少量关键帧

## 先确定需要保留的事实

把动作写成一行事件序列，标出支撑脚、躯干朝向、手和道具的关系。优先保留这些关系和幅度峰值。没有视频时直接用文字和相近配方起步。只有缺失信息会改变动作本身时才补问或补采。

有视频时，先用可用的视频理解工具通看，再回查快速接触。无法直接解码时用 FFmpeg 分段抽帧，并说明取样范围。镜头移动、镜像、遮挡和剪辑会影响左右侧与位移判断。按机器人本体区分左右，切镜前后分别标注。保留能确认的动作顺序，把不可见的深度、接触时刻或球路标作估计。

```bash
# VIDEO 指向本地参考视频。先看时长，再筛出感兴趣的片段。
ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate,r_frame_rate:format=duration "$VIDEO"
mkdir -p build/reference
ffmpeg -v error -i "$VIDEO" -vf "fps=2,scale=320:-2,tile=5x4" build/reference/sheet-%03d.jpg
# START 是事件前的秒数。逐帧查看这一秒，并保留原始时间戳。
ffmpeg -hide_banner -copyts -ss "$START" -t 1 -i "$VIDEO" -vf "showinfo,scale=640:-2" \
  -vsync 0 build/reference/event-%04d.png 2>build/reference/timing.log
```

时间戳用 `timing.log` 里逐帧的 `pts_time`。等速段先用 `round((pts - start) * 50)` 映射到目标帧，变帧率素材同样处理。改节奏时选几对“源秒数 → 目标帧”作为锚点，分段映射其余事件。拍球需按新间隔重算抛物线。原长篮球段取约 13.6–29.5 秒，重排后为 930 帧，保留换手、转身和抖肩的先后。写清做了哪些改编，勿把手工拟合标成实测动捕。

## 写一个可重复求解的配方

参照 [Score](../../../../vibe/score.py) 和 [wave.py](../assets/wave.py)。帧从 0 开始，3 秒用 `Score("my_wave", 150)`，最后一帧为 149。阶段字典 `s.phases` 从第 0 帧开始，按帧号递增。关键帧中坐标用米，角度用度。世界坐标 +X 向前、+Y 向左、+Z 向上。

| 调用 | 行格式 | 实操要点 |
|---|---|---|
| `s.body(keys)` | 帧，骨盆 x y z，根 roll pitch yaw，腰 yaw，头 pitch yaw | 先写支撑、蓄力、发力、制动、回稳。转整圈时让 yaw 连续穿过 180° |
| `s.steps(i, start, swings)` | 初始踝 x y 航向，每步为离地边界帧、落地帧、目标 x y 航向、抬脚高度 | 先调用 body，以便扣除根朝向。0 左 1 右。双脚都要写，站立时传空步表。摆动区间不含两端 |
| `s.arm(i, keys)` | 帧，肩 pitch roll yaw，肘 pitch yaw | 左右共用镜像约定，正 roll 打开、负肩 yaw 内收，负肘 pitch 屈肘。挥手由肩肘带动，保持锁腕 |
| `s.loop = True` | 标记可无缝循环 | 首尾脚位、根、关节和道具相合，留几帧静止过渡。一般持物收尾用默认非循环 |

每条键控通道至少写两行，帧号严格递增。先做最短的一个完整节拍。脚落地前让躯干开始制动，换向时让腰肩先于骨盆。过于机械时先错开视线、躯干和手的起止帧。只在缺少辨识度的重拍增加局部关键帧或提高该段姿态权重。

## 复用和入库

- 复用 [sidestep()](../../../../vibe/actions.py) 时同步改脚步目标、骨盆横移和反向配重。重新调用 `steps` 会再次累加髋部朝向，应在新 Score 上设置。
- 改交互先看[接触与排错](contacts.md)。新动作 ID 独立于场景，保留 `object_names` 及顺序即可复用同一套碰撞和回放。
- 试做输出保留在 `build/`。有入库要求时一起保存配方、来源说明、参数与内部验证结果，动作成品只保留 NPZ 和 GIF。新 ID 单独存放，确定要参加默认批处理时再更新 `vibe.generate.SCORES`、`vibe.replay.CLIPS` 和连播、测试。
- 分类记录哪些动作直接合成、哪些来自视频改编、哪些经过真实追踪。只在需要真实接触力、时延、负载极限或策略跟踪误差时补做对应实验，合成数据本身无法提供这些测量。
