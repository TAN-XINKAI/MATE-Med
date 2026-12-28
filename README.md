# MATE-Med

**Margin-Guided Asymmetric Transfer across Expressions for Medical Visual Question Answering**

[中文说明](README.zh-CN.md) · [Study protocol](docs/protocol.md) · [Training objective](matemed/objective.py) · [Results](results/)

A model can name a brain tumor on an MRI and change its answer when asked to keep the response short. MATE-Med uses the known label to identify which of two expressions gives the correct name a stronger lead. It transfers that lead during fine-tuning. Inference still needs just one image and one question.

## Training framework

```mermaid
flowchart LR
    I["MRI and verified name"] --> A["Question"]
    I --> B["Question with a different response instruction"]
    A --> S["Shared model scores each full name"]
    B --> S
    S --> D["Gold score minus strongest alternative"]
    D --> G{"Larger margin above 0.25?"}
    G -- Yes --> T["Detach capped reference and penalize the shortfall"]
    G -- No --> C["Answer supervision for both expressions"]
    T --> L["Update shared LoRA"]
    C --> L
    S --> C
    L --> P["One image and one question at inference"]
```

## Findings

Five seeds, 72 development patients, eight held-out questions and four independent instructions per question. Each row uses the same 2,016 mixed updates after medical QA fine-tuning.

| Method | Individual correct | All four correct | New instructions | Same wrong name four times |
|---|---:|---:|---:|---:|
| Paired SFT | 61.86% | 35.10% | 62.01% | 7.95% |
| First-token transfer | 63.58% | 38.78% | 63.37% | 8.68% |
| Full-name transfer | 63.43% | 38.37% | 63.44% | 8.33% |

Full-name transfer improved strict accuracy by **3.26 percentage points** over paired SFT (patient-paired 95% interval 1.98 to 4.58, Holm-adjusted p < 0.001). The first-token comparison was inconclusive. All three labels have distinct starting tokens. The gain did not carry over consistently to general questions on SLAKE or VQA-RAD. More consistent responses can still repeat a wrong answer.

## Direction controls and limited-label runs

Under the same 2,016-step schedule, symmetric KL achieved 34.97% and bidirectional margin transfer achieved 33.02% strict accuracy. Detaching the reference improved on both (adjusted p < 0.001 for each patient-paired comparison). The bidirectional control has the same forward loss as the full-name method.

| Training patients | Paired SFT | Full-name transfer | Change in percentage points |
|---:|---:|---:|---:|
| 6 | 11.18% | 13.16% | +1.98 |
| 12 | 11.25% | 12.60% | +1.35 |
| 24 | 10.45% | 11.84% | +1.39 |
| 48 | 11.18% | 13.40% | +2.22 |

These shorter runs used 288 updates and a separate fixed multiplier of 4. Repeating the same wrong answer remained common (35.80% with 48 patients, compared with 32.50% for paired SFT). Do not compare these rows directly with 2,016-step models or infer a scaling law.

## Run locally

```text
python scripts/verify.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The first command checks five-seed means and contrasts using only Python. Unit tests cover gradient direction, thresholds, tied prefixes, padding and calibration. Integrate the objective into a model that can score candidate continuations.

```python
from matemed import objective

# logp has shape [batch, 2, candidates, tokens]. Gold name is first.
loss, margins, transfer = objective(logp, lengths, ordinary_ce, arm="F")
loss.backward()
```

## Repository scope

| Directory | Contents |
|---|---|
| matemed | PyTorch loss and scale calibration |
| configs | Training settings |
| results | Aggregate scores, seed means and paired estimates |
| scripts, tests | Checks that require no patient data |
| docs | Splits, evaluation and implementation details |

This is a portable objective and aggregate audit release. Full GPU training also requires the source datasets, model weights and local preprocessing pipeline. No patient-level materials are distributed. This course study measures response robustness on a repeatedly used development set. It does not establish diagnostic safety or a general reduction in hallucinations.
