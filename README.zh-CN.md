<h1 align="center">MATE-Med</h1>
<p align="center"><strong>Margin-Guided Asymmetric Transfer across Expressions<br>for Medical Visual Question Answering</strong></p>
<p align="center">TAN XIN KAI</p>
<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="docs/README.md">文档</a> · <a href="docs/METHOD.md">方法</a> ·
  <a href="docs/RESULTS.md">实验结果</a> · <a href="#快速开始">快速开始</a> ·
  <a href="docs/RELATED_WORK.md">相关工作</a> · <a href="docs/GALLERY.md">图集</a>
</p>
<p align="center">
  <a href="https://github.com/TAN-XINKAI/MATE-Med/actions/workflows/smoke.yml"><img alt="CPU reproducibility checks" src="https://github.com/TAN-XINKAI/MATE-Med/actions/workflows/smoke.yml/badge.svg?branch=main"></a>
  <a href="pyproject.toml"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-2c5d9d"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.2 or newer" src="https://img.shields.io/badge/PyTorch-2.2%2B-00796d"></a>
</p>

## 研究动机

**模型明明答对了病名，为什么加一句“请简短回答”，就可能改口？**

在脑部 MRI 命名任务中，普通多问法监督微调（SFT）模型在 **84.83%** 的题组中至少答对过一次，四种问法都答对的却只有 **35.10%**。按显示的百分数相减，两者相差 49.73 个百分点（按原始计数为 49.72）。MATE-Med 研究同一个模型能否借助一种问法下的正确判断，改善另一种问法下的回答。

![同图同题加上简答要求后病名发生变化的示意图](assets/01-motivation.svg)

*图中影像和回答均为示意。两次输入的医学语义相同，第二次只增加了简答要求。* [题组与计分方法](docs/RESULTS.md#main-comparison)

## 整体框架

![同图配对提问、共享模型、候选病名打分、单向分差传递和独立推理](assets/02-framework.svg)

1. **构造等义问法。** 同一张有病名标注的 MRI 配两种表达，两问都学习标准答案。
2. **测量正确病名的优势。** 对完整病名计算平均词元对数概率，再用标注病名得分减去最高错名得分。
3. **单向传递。** 较大的正确分差超过 0.25 时，停止参考值的梯度，再将其上限设为 3。只惩罚较弱问法的分差缺口，更新共享的 LoRA 参数。

```math
d_j=\alpha\left[s_j(y)-\max_{a\ne y}s_j(a)\right],\qquad
t=\min(\mathrm{stopgrad}(\max(d_1,d_2)),3)
```

[损失函数](matemed/objective.py#L14-L48)用已知标签确定传递方向。模型即使对错名很自信，也无法凭这一点成为指导侧。训练无需额外教师或新增病灶区域标注，推理时无需额外模块，仍然一图一问。[公式与分差校准](docs/METHOD.md)

## 研究假设与证据

| 假设 | 检验 | 主要结果 |
|---|---|---|
| H1 跨表达正确性 | 同图同题，四种指令均正确 | 全对率提高 3.26 个百分点，两种新指令均答对提高 3.16 个百分点 |
| H2 传递方向 | 相同输入与损失下，只改变参考侧梯度 | 单向比双向高 5.35 个百分点 |
| H3 收益来源 | 追踪同一患者、题干与种子的回答 | 新增全对的 176 组中，133 组原本只错一次 |

[同题重配检验](docs/RESULTS.md#response-patterns-across-instructions)保留各指令正确率。超出随机重配预期的增幅为 0.59 个百分点（未校正 p = 0.097），尚不能确认有独立于单次正确率的稳定性增益。

## 主要结果

![单次正确、四次全对、新指令分别计分和新指令均答对](assets/04-results.svg)

各组使用 **Janus-Pro-1B**，观察相同表达，完成相同的 2,016 步混合训练。每次从 Cheng 数据中抽取 48 位患者训练，另用 72 位患者开发评估。五次训练共用开发集。

| 训练方法 | 单次正确 | 四次全对 | 两种新指令均答对 | 重复同一错名 |
|---|---:|---:|---:|---:|
| 普通多问法 SFT | 61.86 | 35.10 ± 3.56 | 46.81 | 7.95 |
| 对称 KL | 61.03 | 34.97 ± 2.39 | 45.03 | 8.37 |
| 双向分差 | 60.69 | 33.02 ± 2.97 | 43.44 | 7.12 |
| **MATE-Med · 完整病名** | **63.43** | **38.37 ± 5.02** | **49.97** | **8.33** |

表中百分数为五个种子的均值，四次全对率另列种子间样本标准差。两种新指令均答对要求同一影像、同一题干在新前缀和新后缀下都正确。[完整指标与标准差](docs/RESULTS.md) · [逐种子统计](results/seed_metrics.csv)

与普通多问法 SFT 相比，**四次全对率提高 3.26 个百分点**，患者配对 95% 置信区间为 [1.98, 4.58]。两种新指令均答对的比例提高 **3.16 个百分点**，区间为 [2.05, 4.31]。两项分别经 Holm 校正后均有 *p* < 0.001。差值使用未舍入数值计算。

## 传递方向消融

![前向损失相同，停止梯度和双向更新的作用不同](assets/03-gradient.svg)

图中两种分差约束在相同输入上的损失均为 0.55。允许参考侧接收梯度时，降低强侧分差也能缩小缺口。阻断这条路径后，四次全对率从双向分差的 **33.02%** 升至 **38.37%**，提高 **5.35 个百分点**，区间为 [3.85, 6.88]。[四组消融](docs/GALLERY.md#direction) · [配对检验](docs/RESULTS.md#direction-and-scoring)

## 泛化与失败分析

![四种问法下答对次数的转移矩阵，标出题组数与行内百分比](assets/07-transitions.svg)

**全对率的改善来自哪里？** 新增全对的 176 组中，**133 组（75.57%）** 原本答对三次。原本四次均错的 437 组中，**仅 1 组**转为全对。另有 82 组失去全对，净增 **94 组**。四次重复同一错名的题组从 229 个增至 240 个。仅凭这些变化无法断定模型学到了新的医学知识。

两种方法按同一影像、同一题干、同一种子配对，每组独立回答四种问法。同一批 72 位患者各有 8 个题干，五个种子的结果合计 2,880 次配对观测。[转移计数](results/transitions.csv) · [失败分析](docs/RESULTS.md#failure-analysis)

![分别展示短预算患者数量实验和通用医学问答对照](assets/06-generalization.svg)

* **少量标注。** 另用 288 步训练，在 6、12、24、48 位患者下分别比较，增幅为 1.35 至 2.22 个百分点。随着患者增加，每张切片被重复学习的次数减少，绝对全对率未持续上升。
* **其他医学任务。** SLAKE 参与基础训练与评价，VQA-RAD 仅用于外部评价。两套数据的开放题和封闭题未呈现一致收益。[数据划分与来源](docs/REPRODUCE.md#data-and-training-recipe)

## 快速开始

仅用 Python 标准库核对汇总数字、图表与文档。

```console
python scripts/verify.py
python scripts/figures.py --check
python scripts/check_docs.py
```

在 CPU 上用合成数据运行四种训练目标，无需下载模型权重或医学影像。

```console
python -m pip install -r requirements.txt
python -m matemed.demo
python -m unittest discover -s tests
```

[最小 PyTorch 示例](docs/REPRODUCE.md#minimal-pytorch-example) · [Hugging Face 示例](examples/hf_causal.py) · [配对问法构造](matemed/pairs.py) · [重新生成图表](docs/GALLERY.md)

## 可复现性与研究局限

本课程研究使用三类肿瘤阳性影像，开发集曾多次用于方法探索。偶然答对也可能来自类别偏好。遮挡实验尚未证实模型更依赖病灶。公开代码覆盖损失、提问顺序、解码器接入、回答计分与汇总分析。重训 Janus 还需要获授权的输入、未公开的预处理、样本划分和缓存。[复现指南](docs/REPRODUCE.md)

**[后续实验设计](docs/RESULTS.md#proposed-experiments)。** 在接受指导信号前，固定问题并更换影像，检查模型是否随影像改变判断。再用包含阴性病例的独立患者数据和采用不同分词器的模型，检验这种筛选能否减少重复错误。

## 引用

请注明软件来源及使用的提交版本。[CITATION.cff](CITATION.cff)

```bibtex
@software{tan_mate_med,
  author = {Tan, Xin Kai},
  title = {{MATE-Med}: Margin-Guided Asymmetric Transfer across Expressions for Medical Visual Question Answering},
  version = {1.2.0},
  url = {https://github.com/TAN-XINKAI/MATE-Med}
}
```

## 致谢

感谢 [Janus](https://github.com/deepseek-ai/Janus)、[Cheng MRI](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)、[SLAKE](https://www.med-vqa.com/slake/) 和 [VQA-RAD](https://www.nature.com/articles/sdata2018251) 的贡献者。数据和模型的获取与使用遵循各自提供方的条款。
