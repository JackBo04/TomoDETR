# TomoDETR

TomoDETR 直接预测冷冻电子断层成像（cryo-ET）数据中的三维粒子中心和类别。训练时只需要点标注，模型会利用重叠窗口的预测来修正定位结果。

[**交互式三维对比**](https://jackbo04.github.io/TomoDETR/#crowded) · [论文](https://openreview.net/forum?id=i45Kyug4G9) · [快速开始](#快速开始) · [实验结果](#实验结果) · [引用](CITATION.bib) · [English](README.md)

<p align="center">
  <a href="https://jackbo04.github.io/TomoDETR/#crowded">
    <img src="docs/figures/ts-89-8.png" width="720" alt="同一块三维区域内，DeepFinder 的两个预测中心均未命中，TomoDETR 命中全部四个粒子。">
  </a>
</p>

**四个粒子，连成一片。** 在 [CZII 的 TS_89_8 局部样本](site/assets/volume/PROVENANCE.md)中，圆环表示参考中心。左侧 DeepFinder 的分割结果连成一个前景区域，提取的两个中心（红叉）均超出 3 nm 容差。右侧 TomoDETR 的四个预测点（蓝点）全部命中。图中的计数仅针对这一局部样本。

<details>
<summary><strong>查看各阶段的实际输出</strong></summary>

![从原始断层图到局部预测和最终定位的逐阶段对比](site/assets/stages/recorded-stages.gif)

在这个区域，局部检测器找到了全部四个粒子，同时多报了两个点。跨窗口修正和最终筛选后，四个正确预测保留下来。动图按顺序展示各阶段保存的结果。

[查看另一个区域的三种基线方法](https://jackbo04.github.io/TomoDETR/#native-traces) · [图像出处](site/assets/stages/PROVENANCE.md)

</details>

## 方法

1. **局部检测**。在每个三维窗口内，检测器学习从点标注预测连续坐标和类别。
2. **跨窗口修正**。跨窗口查询细化模块（CWQR）让重叠窗口内相邻的候选点交换信息，联合修正坐标与类别得分。
3. **输出中心**。在验证集上确定筛选阈值，再逐个断层体输出最终预测。

六分类检测器包含 6,983,784 个参数。CWQR 增加 468,506 个参数，在[项目报告的计时实验](https://jackbo04.github.io/TomoDETR/#efficiency)中额外增加 2.9% 的推理时间。

## 快速开始

建议使用 Python 3.10 及以上版本，并安装与设备匹配的 PyTorch 2.3 或更高版本。训练建议使用支持 CUDA 的环境。

```bash
git clone https://github.com/JackBo04/TomoDETR.git
cd TomoDETR
python -m pip install -e '.[test]'
python -m tomodetr --help
python -m pytest -q
```

仓库提供源码、配置和示例，不含完整数据集和预训练权重。

<details>
<summary><strong>用合成数据检查完整流程</strong></summary>

指定一个尚不存在的目录。[示例](examples/smoke.py)会生成小型合成体数据，并用缩短的训练计划验证从检测到评估的完整流程。该流程的分数不能用于基准比较。

```bash
python examples/smoke.py --device cpu --output outputs/smoke
```

</details>

<details>
<summary><strong>在 CZII 上训练、校准并预测</strong></summary>

按照[数据准备说明](docs/DATA.md)建立 JSON 清单和 CSV 点标注（`z,y,x,class_id`）。每次运行请使用新的输出目录或空目录。

```bash
python -m tomodetr train-detector --config configs/czii.yaml \
  --manifest data.json --output outputs/detector --device cuda:0

python -m tomodetr export --config configs/czii.yaml \
  --manifest data.json --detector outputs/detector/latest.pt \
  --output cache --device cuda:0

python -m tomodetr train-cwqr --config configs/czii.yaml \
  --manifest data.json --cache cache --output outputs/cwqr --device cuda:0

python -m tomodetr calibrate --config configs/czii.yaml \
  --manifest data.json --cache cache --cwqr outputs/cwqr/latest.pt \
  --output outputs/calibration --device cuda:0

python -m tomodetr predict --config configs/czii.yaml \
  --manifest data.json --cache cache --cwqr outputs/cwqr/latest.pt \
  --calibration outputs/calibration/calibration.json \
  --output outputs/predictions --device cuda:0
```

其他数据集请换用 [SHREC2021](configs/shrec.yaml) 或 [DeePiCt](configs/deepict.yaml) 配置。若单独评估检测器，在校准和预测步骤都省略 `--cwqr`，并使用独立的输出目录。详见[训练说明](docs/GETTING_STARTED.md)。

</details>

## 实验结果

跨窗口修正在四种设置下均提升了平均分，SHREC2021 的 F₁ 增幅最大，配对提升 **6.09 个百分点**。

| 方法 | CZII 加权 F₄ | SHREC2021 F₁ | DeePiCt VPP pooled F₁ | DeePiCt Defocus pooled F₁ |
|---|---:|---:|---:|---:|
| DeepETPicker | 60.13 | 92.06 ± 0.71 | 81.47 ± 5.73 | 80.04 ± 1.40 |
| DeepFinder | 51.65 | 79.59 ± 2.52 | 77.80 ± 8.24 | 77.25 ± 1.85 |
| OCTOPI | 66.61 | 85.40 ± 0.62 | 72.60 ± 17.75 | 72.33 ± 4.01 |
| TomoDETR（无 CWQR） | 70.07 ± 0.40 | 86.99 ± 2.31 | 80.16 ± 5.25 | 79.08 ± 0.90 |
| **TomoDETR** | **72.92 ± 0.45** | **93.08 ± 0.16** | **82.34 ± 5.91** | **81.67 ± 0.56** |
| CWQR 配对增益 | +2.85 ± 0.18 | +6.09 ± 2.18 | +2.18 ± 0.73 | +2.58 ± 0.45 |

得分以百分数表示，增益以百分点表示。CZII 和 SHREC2021 使用三个训练随机种子，DeePiCt 使用三个固定划分。± 后为样本标准差。CZII 上的外部基线只复现了一次。每种数据集或成像条件分别训练模型。

<details>
<summary><strong>单独比较点集预测和热图方法</strong></summary>

在相同骨干网络、训练数据与更新预算下，CZII 的加权 F₄ 从热图加中心提取的 67.77 ± 0.54 提升至直接点集预测的 70.07 ± 0.40，配对提升 2.30 ± 0.15 个百分点。此处尚未加入 CWQR。

</details>

## 代码与引用

[模型与命令行](tomodetr/) · [配置](configs/) · [示例](examples/) · [测试](tests/) · [实现与论文的对应关系](docs/PAPER_ALIGNMENT.md) · [验证记录](docs/VALIDATION.md)

引用软件请使用 [BibTeX](CITATION.bib)。代码和文档采用 [MIT 许可](LICENSE)，图像和数据遵循[原数据集的使用条款](site/assets/PROVENANCE.md)。
