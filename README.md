# 航展筛选工具

一个在本地运行的 Codex Skill。把一批航展 JPG 整理成分级清单和可离线放大的相册。支持 macOS 和 Linux 的 Python 3.12 环境，在 Apple Silicon Mac 上测试。

## 安装

在有仓库读取权限的电脑上，用 GitHub CLI 克隆到 Codex 技能目录。首次安装依赖需要可用的软件包源或本机缓存。

```bash
SKILL="${CODEX_HOME:-$HOME/.codex}/skills/airshow-culling"
gh repo clone Lengzhe1984/airshow-culling "$SKILL"
cd "$SKILL"
ENV="$HOME/.local/share/airshow-culling/venv"
python3.12 -m venv "$ENV"
"$ENV/bin/python" -m pip install -r scripts/requirements.txt
```

重启 Codex 后可直接说

> 用 $airshow-culling 从我选中的航展原片目录抽取 100 张，生成离线相册，标出空镜、明显失焦、精彩彩烟和连拍首选。

也可直接运行命令。将两个示例目录替换为自己的路径。

```bash
"$ENV/bin/python" scripts/airshow.py "$HOME/Pictures/航展原片" --output "$HOME/Pictures/航展试筛" --sample 100 --workers 3
```

用 `--all` 替代 `--sample 100` 可以筛全量。需要照片副本时加 `--organize`，会额外使用磁盘空间。原片与输出目录须分开。默认只写报告和缓存。扫描跳过符号链接及带 `.airshow-archive` 标记的已归档目录。

## 可选本地模型

仓库只含代码和测试。没有模型时可用基础模式试跑，主要适合背景简单的天空照片。复杂静展、细小主体、彩烟联合加分和场景判断更依赖模型。脚本不自动联网下载权重。已配置模型的电脑可将 `AIRSHOW_MODELS` 指向原有模型目录，或将以下文件放在 `~/.local/share/airshow-culling/models/`。迁移时请同时保留各模型的许可和说明。

| 文件 | 兼容格式 |
|---|---|
| yolo11n.onnx | COCO 类别顺序，RGB 640×640，浮点输入范围 0 到 1，原始输出形状为 1×84×8400 |
| mobileclip-s0.onnx | 图像编码器，输入名 pixel_values，RGB 256×256，浮点输入范围 0 到 1，输出为每张图的特征向量 |
| scene-labels.json | 与编码器配套，顶层 vectors 对象把场景名映射到同维度的归一化文本向量，至少两个场景 |

## 结果

打开 `照片预览.html` 查看主体框、放大图、原像素细节和同组照片。评分参考主体多尺度边缘、构图、曝光、噪声与记录价值。连拍结合 EXIF、序号、感知哈希、轮廓及纹理。优选清单保留 S/A 的不同动作，复核清单列出 B 级及读取异常。自动评级可能误判远景、热扰动和刻意慢门。

`JPG-RAW盘点.csv` 和 `RAW盘点.csv` 覆盖整个输入目录。试筛的评价与优选清单只覆盖样本。RAW 仅配对，原文件始终留在原处。报告包含本地路径、拍摄信息和图像，分享前请自行检查。

在仓库根目录运行 `"$ENV/bin/python" -m unittest discover -s tests -v` 可用临时数据检查评分、连拍、配对、缓存和原片保护。
