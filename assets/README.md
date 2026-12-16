# T800 Pro 资产说明

- [众擎原始描述](https://github.com/engineai-robotics/engineai_robotics_description/tree/1d2d7601f520f716863c32a83abe9c77b26ee06c/t800pro) 固定到 `1d2d7601f520f716863c32a83abe9c77b26ee06c`。官方 25 轴和 43 轴版本共用 44 个外观 DAE 与两张贴图。两个 URDF 是原始结构校验文件，保留上游相对引用。回放直接读取下方自带的 MJCF 和网格包。
- [tracking.xml](t800pro/tracking.xml) 和左右脚底凸包用于计算运动学与接触。手腕、手指锁定值和 25 个活动轴的顺序见 [source.json](t800pro/source.json)。
- [lab.zip](t800pro/lab.zip) 包含使用相对路径的 `t800pro-lab-render.xml`、93 个 OBJ、5 个头部传感器 STL、两张 PNG 贴图和校验清单 `visual-provenance.json`。网格已修正镜像面的绕序。
- [contact.npz](t800pro/contact.npz) 从原始 DAE 提取。求解末期在回放的完整三角网上校正篮球接触。

## MuJoCo 回放

两种视角共用同一套机器人网格和轨迹，按 50 Hz 逐帧回放。默认的[浅色场景](t800pro/light.xml)使用 3.6 m 跟随镜头，方位角 135°，仰角 −12°，目标高度 0.75 m。[MIT 许可](t800pro/light-LICENSE.txt)适用于该场景配置。`--style lab` 切换到深色评测视角，取景范围包含机器人和交互物体。

运行 `python -m vibe.verify --media` 可复核[校验报告](../reports/validation.json)。如有众擎上游 Git 仓库的本地副本，可加 `--upstream <目录>` 核对指定版本的 25 轴 URDF、44 个网格和两张贴图。
