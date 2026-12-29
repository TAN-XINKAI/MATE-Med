<h1 align="center">MATE-Med</h1>
<p align="center"><strong>Margin-Guided Asymmetric Transfer across Expressions<br>for Medical Visual Question Answering</strong></p>
<p align="center">TAN XIN KAI</p>
<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="docs/README.md">Documentation</a> · <a href="docs/METHOD.md">Method</a> ·
  <a href="docs/RESULTS.md">Results</a> · <a href="#quick-start">Quick Start</a> ·
  <a href="docs/GALLERY.md">Figure Gallery</a>
</p>
<p align="center">
  <a href="https://github.com/TAN-XINKAI/MATE-Med/actions/workflows/smoke.yml"><img alt="CPU reproducibility checks" src="https://github.com/TAN-XINKAI/MATE-Med/actions/workflows/smoke.yml/badge.svg?branch=main"></a>
  <a href="pyproject.toml"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-2c5d9d"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.2 or newer" src="https://img.shields.io/badge/PyTorch-2.2%2B-00796d"></a>
</p>

## Overview

**If a model names a tumor correctly, why does asking for a shorter answer sometimes change the diagnosis?**

In a brain MRI naming task, paired supervised fine-tuning (SFT) produced at least one correct response in **84.83%** of four-prompt groups. Only **35.10%** were correct all four times. MATE-Med tests whether a stronger answer under one expression can help the same model answer another.

![Illustrative MRI diagram and two responses to the same medical question](assets/01-motivation.svg)

*Illustration only. The clinical question stays fixed. The second input adds a request for brevity.* [What counts as a correct group](docs/RESULTS.md#main-comparison)

## Overall framework

![Paired expressions, one shared VLM, candidate scores, asymmetric transfer and independent inference](assets/02-framework.svg)

1. **Pair equivalent questions.** Reuse each labeled MRI with two expressions. Both receive standard answer supervision.
2. **Measure the correct lead.** Score each complete name by its mean token log probability. Compare the verified name with the highest-scoring wrong name.
3. **Transfer in one direction.** If the stronger gold margin exceeds 0.25, detach its capped value. Penalize the other view's shortfall while updating shared LoRA parameters.

$$
d_j=\alpha\left[s_j(y)-\max_{a\ne y}s_j(a)\right],\qquad
t=\operatorname{stopgrad}\left(\min(3,\max(d_1,d_2))\right)
$$

The [loss](matemed/objective.py#L14-L48) uses the known label to choose the direction. A confidently wrong prediction cannot qualify on confidence alone. Inference needs one image and one question. There is no external teacher, additional lesion annotation or inference module. [Derivation and scale calibration](docs/METHOD.md)

## Main results

![Strict, individual and held-out instruction scores](assets/04-results.svg)

On **Janus-Pro-1B**, all methods saw the same expressions and had the same 2,016 mixed updates. Each run used 48 training patients and 72 separate development patients from Cheng. The five runs share the development set.

| Training objective | Individual | Strict, all four | Both unseen | Same wrong name |
|---|---:|---:|---:|---:|
| Paired SFT | 61.86 | 35.10 ± 3.56 | 46.81 | 7.95 |
| Symmetric KL | 61.03 | 34.97 ± 2.39 | 45.03 | 8.37 |
| Bidirectional margin | 60.69 | 33.02 ± 2.97 | 43.44 | 7.12 |
| First-token transfer | 63.58 | 38.78 ± 4.69 | 50.28 | 8.68 |
| **MATE-Med · full name** | **63.43** | **38.37 ± 5.02** | **49.97** | **8.33** |

Percentages are means over five seeds. Strict accuracy includes sample SD. Both unseen requires the new prefix and suffix to yield correct answers on the same image and stem. [All metrics and SDs](docs/RESULTS.md) · [Seed values](results/seed_metrics.csv)

**Strict accuracy rose by 3.26 percentage points** versus paired SFT (patient-paired 95% CI [1.98, 4.58]). Both unseen improved by **3.16 points** [2.05, 4.31]. Both comparisons passed their respective Holm corrections (*p* < 0.001). Differences use unrounded scores.

## What changes when the reference can move?

![Detached versus bidirectional gradients with the same forward loss](assets/03-gradient.svg)

At identical margins, both margin objectives return 0.55 in this example. Allowing gradients through the reference can shrink the gap by weakening the better view. Detaching it raised strict accuracy by **5.35 points** over bidirectional transfer [3.85, 6.88]. The first-token arm had a slightly higher mean than full names. Their difference was inconclusive. All three names start with different tokens. [Direction ablation](docs/GALLERY.md#direction) · [Pairwise tests](docs/RESULTS.md#direction-and-scoring)

## Generalization and failure analysis

![Short label-budget experiment and general medical QA contrasts shown separately](assets/06-generalization.svg)

* **Limited labels.** In a separate 288-update experiment, gains ranged from 1.35 to 2.22 points at 6, 12, 24 and 48 patients. More patients meant fewer repeats per slice. Absolute accuracy did not increase steadily.
* **Other tasks.** SLAKE provided general QA training and evaluation. VQA-RAD only evaluated transfer. Neither showed consistent gains across open and closed questions. [Dataset splits and access](docs/REPRODUCE.md#data-and-training-recipe)
* **Repeated errors.** Of 176 newly strict groups, 133 had already answered three prompts correctly. Only one of 437 previously all-wrong groups became strict. Another 82 lost strict status. Repeating one wrong name rose from 229 to 240 groups. [Transition counts](results/transitions.csv) · [Masking and failure analysis](docs/RESULTS.md#failure-analysis)

## Quick start

Check aggregates, SVGs and documentation with the Python standard library.

```console
python scripts/verify.py
python scripts/figures.py --check
python scripts/check_docs.py
```

Run the five objectives on fabricated inputs, without downloading model weights or medical images.

```console
python -m pip install -r requirements.txt
python -m matemed.demo
python -m unittest discover -s tests
```

[Minimal PyTorch example](docs/REPRODUCE.md#minimal-pytorch-example) · [Hugging Face example](examples/hf_causal.py) · [Expression schedule](matemed/pairs.py) · [Rebuild figures](docs/GALLERY.md)

## Reproducibility and limitations

This course study uses three tumor-positive classes and a repeatedly consulted development set. A correct response can reflect a class preference. The masking experiment did not establish greater lesion dependence. The public code covers the loss, prompt schedule, decoder integration, scoring and aggregate analysis. Repeating the Janus study requires authorized inputs and additional private preprocessing, splits and caches. [Reproduction guide](docs/REPRODUCE.md)

**Next experiment.** Hold the question fixed and change the image before accepting a teaching signal. Test whether this filter reduces repeated errors on independent patients, including negative cases, and on models with different tokenizers.

## Citation

Cite the software and record the commit used. [CITATION.cff](CITATION.cff)

```bibtex
@software{tan_mate_med,
  author = {Tan, Xin Kai},
  title = {{MATE-Med}: Margin-Guided Asymmetric Transfer across Expressions for Medical Visual Question Answering},
  version = {1.1.0},
  url = {https://github.com/TAN-XINKAI/MATE-Med}
}
```

## Acknowledgements

Thanks to the contributors of [Janus](https://github.com/deepseek-ai/Janus), [Cheng MRI](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), [SLAKE](https://www.med-vqa.com/slake/) and [VQA-RAD](https://www.nature.com/articles/sdata2018251). Access and reuse follow the original providers' terms.
