<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">银河全景拼接与流星合成</p>
<p align="center">
  <a href="./README.md">English</a> · <strong>简体中文</strong>
</p>

MeteorCraft 是面向星空摄影师的 Windows 桌面工具。你可以拼接银河全景，将不同时刻拍到的流星对齐到同一片星空，再分别导出底图、流星层和合成图。工作台默认使用深色，可在「设置与帮助 → 外观 → 主题」中切换为浅色。原片只读，从导入到导出均可在本地离线完成。

## 实片效果展示

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="敦煌石柱上空的银河与流星轨迹" />

*360° 银河全景与多帧流星对齐合成实片效果（素材来源：Roger_Niu）*

| 100% 局部 · 星点对齐与流星融合（左：底图 / 右：合成后） | 100% 局部 · 前景天空遮罩遮挡（左：遮罩前 / 右：应用遮罩后） |
| --- | --- |
| ![左侧为星空底图，右侧为流星对齐合成效果](./docs/images/meteor-blend-100pct.jpg) | ![左侧为两条流星轨迹穿过前景柱体，右侧为应用天空遮罩后的遮挡效果](./docs/images/meteor-occlusion-100pct.jpg) |

## Hα 对齐与叠加（源码版）

打开工程，在侧栏选择 **Hα 对齐与叠加**。选择外部 RGB TIFF，或使用工程里已经采用的全景。首次使用工程全景时，软件会按已采用的构图生成原尺寸底图。底图的裁剪、朝向和像素尺寸决定最终画布。此页面接受 8 位或 16 位整数 TIFF。带透明通道的 RGB TIFF 需使用直通 Alpha。

批量加入不同天区的 Hα TIFF，再点击 **处理所有待配准素材**。灰度素材直接使用单通道，彩色素材使用红通道。每张单独定位。自动配准会用邻近星群复核同名星。出现多个相近的候选位置时，软件会分别核对原图星群；仍无法区分时，可手工指定同名星。星点充足时会比较初步变换和局部形变校正，用独立核对星检验精度。点击单张已对齐素材的缩略图可查看覆盖范围和 P95 误差。点选覆盖区内的位置后，点击 **原像素闪烁** 可检查星点是否跳动。缩略图右上角的勾选框控制该片是否参与合成。配准失败的素材可重新处理或手工补选同名星。已经与底图同尺寸且同坐标的素材可选 **标为已配准**。

独立输出会为每张 Hα 生成与底图同画布的 16 位 RGB TIFF。红通道保存对齐后的 Hα 强度，绿、蓝通道为零，独立透明通道标明覆盖范围，可在 Photoshop 中原位叠放。软件内合成则可调节增强强度、星点保护和作用区域，使用天空遮罩保护地景，再另存 RGB 成片。合成调节仅用于预览和成片。

## 下载安装（推荐）

在本仓库的 **[Releases](https://github.com/menh6306-cyber/MeteorCraft/releases)** 页面下载 Windows 64 位独立安装包 **`MeteorCraft-1.1.2-windows-x64.msi`**。双击安装 **MeteorCraft 1.1.2**，安装包内置 Python、Qt、拼接工具和运行资源，并会在开始菜单和桌面创建快捷方式。此版本未做数字签名。

同一 Release 附有 `SHA256SUMS.txt`。在下载目录打开 PowerShell，运行以下命令，将结果与校验文件中 **MSI 文件名对应的那一行** 比对：

```powershell
Get-FileHash .\MeteorCraft-1.1.2-windows-x64.msi -Algorithm SHA256
```

## 核心功能

1. **素材与工程管理**。支持已显影的 8 位和 16 位 RGB TIFF，底图照片与流星照片分别导入。原片移动后可重新关联；工程快照和支持恢复的任务检查点便于中断后继续。
2. **星空全景拼接**。支持局部接片和 360° 全景，可采用推荐投影或手动切换，调整构图与旋转。自动选缝和分区多频段融合用于减轻接缝。全景可独立导出为 TIFF、PNG 或 JPEG，大图支持 16 位 LZW BigTIFF。
3. **流星定位与合成**。结合星表和星点解算定位流星照片。可逐条审核亮轨迹候选、批量保留或排除，用手工多边形补选漏检轨迹，并调整外扩与羽化。AI 天空遮罩用于处理前景遮挡，支持 DirectML GPU 加速与 CPU 自动回退。
4. **高清细节检视**。滚轮缩放时先显示当前预览，停稳后从原片补绘可见区域；在全景底图上按住鼠标，可查看成片原生比例 50% 的局部细节。支持的画布中，`F` 展开或收起，`0` 适应窗口，`1` 切到 100%；检查流星原图时按住 `Space` 可暂时隐藏标记。
5. **无损分层导出**。可一次导出保留透明缺口的全景底图、透明背景的流星合并层，以及同画布的完整合成图。16 位 TIFF 便于后续调色和分层编辑，独立底图可按需勾选。

## 软件特点与五步工作流

工程记录素材路径、构图和审核决定。保存后可继续编辑；未被照片覆盖的区域保留透明。只需全景的用户可在第 2 步直接导出。

| 步骤 | 操作 |
| --- | --- |
| 1. 导入 | 新建工程，分别导入底图 TIFF 与流星 TIFF。 |
| 2. 拼接 | 选择局部接片或 360° 全景，生成预览，检查星点与接缝，调整构图并采用底图。 |
| 3. 定位 | 在流星处理页对齐星点并检测亮轨迹候选。 |
| 4. 审核 | 保留、排除或补选轨迹，查看整组合成预览，放大核对落点与遮挡。 |
| 5. 导出 | 选择位深、尺寸、目录和所需图层，再执行导出。 |

## 开发者源码运行与打包

在 Windows x64 上准备 Python 3.10，在仓库根目录执行：

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

`--check` 核对解释器、Qt 和后端入口。源码版使用的星表与模型另行准备：首次联网执行 `.\.venv\Scripts\python.exe scripts/prepare_resources.py` 即可按清单下载并校验。拼接还需准备 Hugin 2026 与 Enblend，工具路径及冻结依赖见[资源与来源清单](docs/development/第三方来源与资源清单.md)和 [Windows 构建说明](packaging/windows/README.md)。

制作 MSI 时，使用项目指定的 64 位 CPython 3.10.20 环境，通过 `packaging/windows/freeze.py` 冻结输入，再运行冻结目录内的 `recipe/make_msi.py` 构建安装包。

## 第三方开源项目与致谢

感谢 Hugin、Enblend、Qt、PyQt、OpenCV、天空分割与星表项目的作者和维护者。项目与许可摘要见[第三方声明](THIRD_PARTY_NOTICES.md)，组件版本、数据来源和资源校验值见[详细清单](docs/development/第三方来源与资源清单.md)。
