# From a correct margin to a training signal

[Documentation](README.md) · [PyTorch objective](../matemed/objective.py) · [Gradient test](../tests/test_mate.py)

## Pair and score

A pair contains one image $x$, a verified name $y$, and two questions $q_1,q_2$ with the same clinical intent. A question about location cannot supervise a question about tumor type. The [pair generator](../matemed/pairs.py) crosses eight training stems with three response formats. Half of the updates vary only the format. Half also change the stem. Both views use the same trainable parameters.

During training the three names form a candidate set $\mathcal A$. Store the gold answer first and the other names in the same order across views. This is a tensor convention. The question contains no multiple-choice list. For each candidate, teacher-force its own previous tokens. Let $T_a$ exclude the end token EOS.

$$
s_j(a)=\frac{1}{T_a}\sum_{t=1}^{T_a}\log P_\theta(a_t\mid x,q_j,a_{<t})
$$

$$
r_j=s_j(y)-\max_{a\ne y}s_j(a), \qquad d_j=\alpha r_j
$$

[Teacher forcing](../matemed/scoring.py) → [masking, reduction and rival selection](../matemed/objective.py#L24-L38). The code scales all candidates before taking the difference. A common positive factor preserves the maximum. Answer supervision includes EOS. The name score excludes EOS. Both ignore padding.

The first-token control uses only the initial log probability of each name with scale one. All three study names have distinct initial tokens. Two candidates starting with the same token would tie. The [shared-prefix test](../tests/test_mate.py) shows how using the full continuation can resolve a tie. This dataset cannot establish a clinical advantage for that setting.

## Calibration

The [scale estimator](../matemed/objective.py#L5-L12) uses five paired-SFT checkpoints at mixed step 144. Each supplies every sixth minibatch from the first 144 training updates, giving $5\times24\times6=720$ training pairs or 1,440 margins.

$$
\alpha=\frac{\operatorname{median}|r^{\mathrm{first}}|}{\operatorname{median}|r^{\mathrm{full}}|}
=\frac{0.500}{0.13564116}\approx3.6862
$$

Scaling preserves the sign but changes threshold activation. In this [training sample](../results/calibration.json), 9.72% of pairs passed before scaling and 35.28% after. This operation does not estimate a probability of correctness. The separate 288-step study fixed $\alpha=4$ to avoid using a larger calibration pool.

## Asymmetric transfer

![The same margin loss sends different gradients](../assets/03-gradient.svg)

The larger gold margin selects the reference. A positive shortfall on the weaker view can receive a gradient. Equal scores produce no shortfall. The gate opens **strictly above** 0.25.

$$
m=\max(d_1,d_2),\qquad t=\operatorname{stopgrad}(\min(m,3)),\qquad e_j=\max(0,t-d_j)
$$

$$
L_{\mathrm{AMT}}=\frac{\mathbf{1}[m>0.25]}{2}\sum_{j=1}^{2}\rho(e_j)
$$

For $0\le e<1$, $\rho(e)=e^2/2$. Otherwise $\rho(e)=e-0.5$. The [implementation](../matemed/objective.py#L14-L22) gates the gap before smooth L1, equivalently because the gate is binary and the penalty vanishes at zero. The batch mean includes inactive pairs.

For margins $(1.40,-0.20)$ the gap is 1.60 and the penalty 1.10. Averaging over both views gives 0.55. At these same inputs, the two forward losses are identical.

| Auxiliary objective | Gradient w.r.t. A | Gradient w.r.t. B | Local effect of gradient descent |
|---|---:|---:|---|
| Bidirectional | +0.50 | −0.50 | Decrease A and increase B |
| Detached reference | 0 | −0.50 | Increase B with no direct pull on A |

These derivatives concern only the auxiliary term. Shared parameter updates can still reduce A's margin. Above the cap, clipping itself can remove the reference gradient. The two methods need not differ at every step.

[Symmetric KL](../matemed/objective.py#L41-L43) uses $p_j=\operatorname{softmax}(\alpha s_j)$ over the candidates and averages both directed KL divergences. Two wrong distributions can agree. Comparing this control with MATE-Med changes both the target and its gradients. The bidirectional comparison isolates the gradient choice more directly.

## Joint objective and inference

$$
L=0.75L_{\mathrm{QA}}+0.25\left(L_{\mathrm{name}}+0.15\overline{L}_{\mathrm{AMT}}\right)
$$

[Joint loss](../matemed/objective.py#L35-L48). Ordinary QA averages answer-level mean token losses over 36 questions. The naming term averages gold continuation loss over both views of six images. The auxiliary weight is 0.0375. When the gate is closed, both answers still receive supervision. AdamW updates rank-48 LoRA weights in the last block's output and down projections.

For evaluation remove the labels, candidates and paired prompt. Greedily decode up to 24 tokens from a fresh history and [score the complete answer](../matemed/evaluation.py). A positive three-name margin does not guarantee a correct free response.
