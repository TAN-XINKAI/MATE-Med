# Related work

[Documentation](README.md) · [Method and gradients](METHOD.md) · [Training objective](../matemed/objective.py)

Two questions can ask for the same diagnosis and elicit different answers. A consistency loss can also reward two identical mistakes. MATE-Med uses the verified name to decide which expression, if either, supplies a useful training target. It compares the score of that name with the strongest competing name under each wording.

## What crosses from one expression to another?

The last column describes the relevant training signal. Where a method has several losses, the direction refers to the indicated term only. These studies use different tasks and protocols, so the table compares mechanisms, not scores.

| Study | Task and variation | Reference and target | Supervision and update |
|---|---|---|---|
| [Shah et al.](https://openaccess.thecvf.com/content_CVPR_2019/papers/Shah_Cycle-Consistency_for_Robust_Visual_Question_Answering_CVPR_2019_paper.pdf) | VQA with rephrased questions | Generate a question from an answer, filter it and answer it again | Training with labels. The cycle loss trains the answerer against the original answer. |
| [Jiang et al.](https://papers.miccai.org/miccai-2025/paper/3893_paper.pdf) | Medical VQA with word, sentence and semantic perturbations | The original input anchors positive variants against other questions in the batch | Training with labels. Supervise all answers and contrast pooled hidden states. |
| [Qiang et al.](https://aclanthology.org/2024.findings-eacl.91/) | Intent classification and slot filling with perturbed utterances | No teacher selection. Compare output distributions | Training with labels on both views and a symmetric Jensen–Shannon penalty. |
| [Zhu et al.](https://arxiv.org/abs/2307.12574) | Semantic segmentation with CNN and transformer peers | Ground-truth loss selects the more reliable peer by region or pixel | Supervised training. Feature and logit transfer can run in opposite directions at different locations. |
| [Gupta and Gandelsman](https://arxiv.org/abs/2607.20351) | VLMs with swapped image and question order | Recompute and detach the image-first distribution at each step | Label-free test-time updates. The KL term trains the question-first prediction. |
| [Sadrieh](https://arxiv.org/abs/2610.37683) | Instruction tuning across paraphrases | No teacher. Combine per-prompt gradients with Prompt-TIES or Prompt-DARE | Training with target responses. Resolve interference while merging parameter gradients. |
| **MATE-Med** | Medical image naming with paired question stems and answer formats | Select the larger gold margin per pair. Use a capped, detached scalar target if it passes the threshold | Supervised training. Only a positive shortfall receives a direct auxiliary gradient. Both views still receive answer supervision. |

**The closest comparisons differ in what determines direction.** Zhu et al. use labels to choose between two networks. Gupta and Gandelsman choose an input order in advance and update at test time. MATE-Med chooses between two phrasings of the same example during training. Either phrasing can serve as the reference. At evaluation a single prompt is decoded without a gold name or a second view.

## Why margins and detached targets?

- **Margin learning.** [Crammer and Singer, JMLR 2001](https://www.jmlr.org/papers/v2/crammer01a.html) formulate multiclass separation in terms of competing scores. MATE-Med scores complete candidate names by mean token log probability. The other expression sets the target gap. A positive gap among the supplied names does not ensure correct free generation.
- **Self-distillation and confidence.** [Furlanello et al., ICML 2018](https://proceedings.mlr.press/v80/furlanello18a.html) train successive students with the same architecture as the teacher. [Sohn et al., NeurIPS 2020](https://arxiv.org/abs/2001.07685) retain confident pseudo-labels from weakly augmented images to supervise stronger augmentations. MATE-Med uses one model and the verified answer. A confidently wrong view can have a large maximum probability but a negative gold margin.
- **Stop-gradient and interference.** [Chen and He, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.pdf) detach the target of each directional SimSiam term and exchange roles. MATE-Med detaches the stronger margin only in the transfer term. Shared weights can still change both predictions. Measuring interference would require gradients of the individual losses on those weights.

The contribution under investigation is **label-guided, sample-adaptive, asymmetric decision-margin transfer across equivalent expressions within a shared vision-language model**. The bidirectional control tests the effect of allowing the reference to receive a gradient. It does not isolate the information supplied by the matched reference. A future test could keep the same active pairs and weak views, shuffle the reference magnitudes among comparable pairs, then compare with a fixed target. This would test whether matching matters beyond selecting difficult examples.

## Sources and publication status

1. Meet Shah, Xinlei Chen, Marcus Rohrbach and Devi Parikh. [Cycle-Consistency for Robust Visual Question Answering](https://openaccess.thecvf.com/content_CVPR_2019/papers/Shah_Cycle-Consistency_for_Robust_Visual_Question_Answering_CVPR_2019_paper.pdf). CVPR 2019, §3.
2. Songtao Jiang, Yuxi Chen, Sibo Song, Yan Zhang, Yeying Jin, Yang Feng, Jian Wu and Zuozhu Liu. [Knowing or Guessing? Robust Medical Visual Question Answering via Joint Consistency and Contrastive Learning](https://papers.miccai.org/miccai-2025/paper/3893_paper.pdf). MICCAI 2025, §2.2.
3. Yao Qiang, Subhrangshu Nandi, Ninareh Mehrabi, Greg Ver Steeg, Anoop Kumar, Anna Rumshisky and Aram Galstyan. [Prompt Perturbation Consistency Learning for Robust Language Models](https://aclanthology.org/2024.findings-eacl.91/). Findings of EACL 2024, §§3.5–3.6.
4. Jinjing Zhu, Yunhao Luo, Xu Zheng, Hao Wang and Lin Wang. [A Good Student is Cooperative and Reliable: CNN-Transformer Collaborative Learning for Semantic Segmentation](https://arxiv.org/abs/2307.12574). ICCV 2023.
5. Aditi Gupta and Yossi Gandelsman. [Test-Time Training for Modality Order Consistency in Vision-Language Models](https://arxiv.org/abs/2607.20351). arXiv preprint, 2026, §3.2.
6. Frederic Sadrieh. [Prompt-agnostic Language Models](https://arxiv.org/abs/2610.37683). Master's thesis, University of Potsdam, Hasso Plattner Institute, 2026. The thesis record lists a separate paper covering part of this work.
