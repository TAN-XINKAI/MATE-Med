# MATE-Med research guide

[English](../README.md) · [中文](../README.zh-CN.md) · [Figures](GALLERY.md) · [Related work](RELATED_WORK.md) · [Proposed experiments](RESULTS.md#proposed-experiments)

| Question | Evidence | Implementation |
|---|---|---|
| Can one instruction change the predicted name? | [Motivation](GALLERY.md#motivation) and [answer transitions](RESULTS.md#failure-analysis) | [Independent prompts](../matemed/pairs.py) |
| Which expression should guide the other? | [Margin, calibration and threshold](METHOD.md) | [Scoring](../matemed/scoring.py) and [objective](../matemed/objective.py) |
| Does direction matter at fixed forward loss? | [Direction controls](RESULTS.md#direction-and-scoring) | [Gradient assertions](../tests/test_integration.py) |
| What transfers to new instructions and tasks? | [Generalization](RESULTS.md#generalization) | [Scoring contract](../matemed/evaluation.py) |
| Which groups reach four correct responses? | [Transition matrix](GALLERY.md#transitions) | [Count reconstruction](../scripts/transitions.py) |
| What can I reproduce locally? | [Commands, data and scope](REPRODUCE.md) | [CPU demo](../matemed/demo.py) and [private-input statistics](../scripts/reanalyse.py) |

Compare the gradients in [Figure 3](GALLERY.md#mechanism) with strict accuracy in [Figure 5](GALLERY.md#direction). For a quantitative check, run `python scripts/verify.py`.
