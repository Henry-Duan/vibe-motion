# T800 Pro 资产说明

- [众擎原始描述](https://github.com/engineai-robotics/engineai_robotics_description/tree/1d2d7601f520f716863c32a83abe9c77b26ee06c/t800pro) 固定到 `1d2d7601f520f716863c32a83abe9c77b26ee06c`。官方 25 轴和 43 轴版本共用 44 个外观 DAE 与两张贴图。两个 URDF 是原始结构校验文件，保留上游相对引用。回放直接读取下方自带的 MJCF 和网格包。
- [tracking.xml](t800pro/tracking.xml) 与左右脚底凸包取自 EngineAI Toolkit 的 PartyMimic T800 Pro 训练资产。手腕、手指锁定值和 25 个活动轴的顺序见 [source.json](t800pro/source.json)。
- [lab.zip](t800pro/lab.zip) 来自本机 `engineai-humanoid-toolkit/outputs/mimic_planner_20261215/v2/visual`。保存原始 `t800pro-lab-render.xml`、93 个 OBJ、5 个固定头部传感器 STL、胸部和头部 PNG 及 `visual-provenance.json`。程序加载时将绝对路径重定向至包内。评测版本已修正镜像面绕序。
- [contact.npz](t800pro/contact.npz) 由原始 DAE 提取。求解末期在回放的完整三角网上校正篮球接触。碰撞检查遵循训练模型的相邻、刚接和显式排除关系。
- 本机 SuperMimic 的 `tools/render.py` 绑定 G1。这里沿用其[场景](t800pro/supermimic.xml)、头灯、3.6 m 跟随镜头、135° 方位角、−12° 仰角、0.75 m 目标高度、文字布局和 H.264 输出。机器人使用上述 T800 Pro 评测网格。单条参考轨迹没有策略对照，省去了半透明重影。按 50 Hz 逐帧调用 `mj_kinematics`，保留全部采样点。
- 深色版沿用 T800 Pro 评测的 1920 × 2160 单栏、布光、地面、雾效、脚下阴影和包围盒取景。物体使用独立的 mocap 刚体。镜头纳入桌板、桌腿和出手前的球。
- SuperMimic 版本为 `e6f8d4408d0ed79ed6dd0bec59d67a1f53082153`，附 [MIT 许可](SuperMimic-LICENSE.txt)。机器人资产来源和哈希见包内记录及[校验报告](../reports/validation.json)。

在原开发机上可用 `python -m vibe.verify --local` 额外核对上游 25 轴文件、实际渲染场景、训练库关节清单和原生读取器。常规回放和校验不依赖其他项目。
