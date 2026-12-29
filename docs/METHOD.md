# From a correct margin to a training signal

[Documentation](README.md) · [PyTorch objective](../matemed/objective.py) · [Gradient tests](../tests/test_mate.py) · [Related work](RELATED_WORK.md)

## Pair and score

A training pair contains one image $x$, a verified name $y$ and two questions $q_1,q_2$ that ask for the same answer. A question about location cannot supervise a question about tumor type. The [pair generator](../matemed/pairs.py) crosses eight training stems with three response formats. Half of the updates vary only the format. The other half also change the stem. Both views share the same trainable parameters.

The three candidate names form a set $\mathcal{A}$. Putting the verified name first in the tensor lets the loss locate its score. The prompt contains no answer list. [Teacher forcing](../matemed/scoring.py) conditions each token on the candidate's **own** prefix. For candidate $a$, let $T_a$ count the name tokens, excluding the end token (EOS).

```math
s_j(a)=\frac{1}{T_a}\sum_{t=1}^{T_a}\log P_\theta(a_t\mid x,q_j,a_{\lt t})
```

```math
r_j=s_j(y)-\max_{a\in\mathcal{A},\,a\ne y}s_j(a),\qquad d_j=\alpha r_j
```

A high score for the correct name can still lose to a higher-scoring rival. The margin measures the lead over the closest competitor. A positive margin means the gold name wins within this candidate set. A negative margin identifies a view where a rival wins. The [implementation](../matemed/objective.py#L24-L38) scales all scores before subtraction. A shared positive scale preserves the winning rival.

A sum of log probabilities charges longer names for every extra token. Averaging compares per-token support while keeping evidence from later tokens. The name score excludes EOS, whereas the supervised answer loss includes it. Both ignore padding. The [shared-prefix test](../tests/test_mate.py) checks that later tokens contribute to the score.

## Calibration

The [scale estimator](../matemed/objective.py#L5-L12) uses training data only. Five paired-SFT checkpoints at mixed step 144 each supply every sixth minibatch from the first 144 updates. That yields $5\times24\times6=720$ pairs and 1,440 margins. On those same examples the original training protocol recorded an absolute reference median of $b=0.500$. We use this archived value as the target scale.

```math
\alpha=\frac{b}{\mathrm{median}(|r^{\mathrm{full}}|)}
=\frac{0.500}{0.13564116}\approx3.6862
```

Absolute values measure gap size without cancellation. The median limits the influence of extreme gaps. Rescaling puts typical full-name gaps on the reference scale so the same threshold and cap have a comparable interpretation. It leaves signs unchanged. In this [calibration sample](../results/calibration.json), the fraction of **pairs** with at least one view above the threshold rose from 70/720 (9.72%) to 254/720 (35.28%). This is a gate rate, not a probability that an answer is correct. The separate 288-step study used a fixed scale of four.

## Asymmetric transfer

![The same margin loss sends different gradients](../assets/03-gradient.svg)

Use the larger gold margin as the reference. The threshold excludes pairs in which even the stronger view has little or no lead. The cap limits the score the weaker view is asked to reach. Both are [study settings](../configs/janus1b.json), with no claim of optimality.

```math
m=\max(d_1,d_2),\qquad t=\min(\mathrm{stopgrad}(m),3),\qquad G=\mathbf{1}[m\gt0.25]
```

```math
e_j=G\max(0,t-d_j),\qquad L_{\mathrm{AMT}}=\frac{1}{2}\sum_{j=1}^{2}\rho(e_j)
```

The [implementation](../matemed/objective.py#L14-L22) detaches the reference before clipping. The gate is strictly greater than 0.25. Ties and pairs with both margins at or above three have zero shortfall. Inactive pairs remain in the batch average.

### Smooth L1 and its derivative

For the nonnegative shortfall and the default transition point of one, the penalty and slope are

```math
\rho(e)=\begin{cases}
e^2/2 & 0\le e\lt1 \\
e-1/2 & e\ge1
\end{cases}
\qquad
\rho'(e)=\begin{cases}
e & 0\le e\lt1 \\
1 & e\ge1
\end{cases}
```

For a **single pair**, detaching the reference gives

```math
\frac{\partial L_{\mathrm{AMT}}}{\partial d_j}
=-\frac{G}{2}\mathbf{1}[d_j\lt t]\min(e_j,1).
```

Small shortfalls produce proportionally smaller updates. Once the shortfall reaches one, the direct gradient magnitude for that view stays at 0.50. The reference cap limits the target, while Smooth L1 limits the slope. A batch of $B$ pairs divides these derivatives by $B$ before weighting the auxiliary loss.

For **A = 1.40** and **B = −0.20**, the shortfall is 1.60 on B and zero on A. The per-pair loss is $(1.60-0.50)/2=0.55$ in both variants. The [unit tests](../tests/test_mate.py) differentiate the actual objective.

| Auxiliary objective | Forward loss | Gradient on A | Gradient on B | Local pressure on the margins |
|---|---:|---:|---:|---|
| Bidirectional | 0.55 | +0.50 | −0.50 | Lower A and raise B |
| Detached reference | 0.55 | 0 | −0.50 | Raise B without directly pulling A down |

In the bidirectional example, shrinking A also reduces the loss. Detaching removes this path. Above the cap, clipping alone can remove it even in the bidirectional control. The reference prediction can still change after a step because the weaker view, both supervised answers and ordinary QA update shared parameters.

The [symmetric KL control](../matemed/objective.py#L41-L43) averages both directed KL divergences over candidate distributions $p_j=\mathrm{softmax}(\alpha s_j)$. Two wrong distributions can agree. Changing from symmetric KL to a margin changes the target and the gradient. The bidirectional margin control isolates the direct reference gradient more closely.

## Joint objective and inference

```math
L=0.75L_{\mathrm{QA}}+0.25\left(L_{\mathrm{name}}+0.15\overline{L}_{\mathrm{AMT}}\right)
```

[Joint loss](../matemed/objective.py#L35-L48). The study averages ordinary QA losses over 36 questions. The naming loss averages the per-answer mean token losses over two views of six images. The bar denotes the average across those six pairs. The effective auxiliary coefficient is 0.0375. Even when the gate is closed, both views receive answer supervision. AdamW updates rank-48 LoRA weights in the last block's output and down projections.

At evaluation the model receives one prompt and one image without the gold label, candidate list or second expression. Greedy decoding runs for up to 24 tokens from a fresh history. The [scorer](../matemed/evaluation.py) checks the complete response. Winning among three supplied candidates during training does not guarantee correct free generation.

## What the comparison leaves open

Improvement could reflect information specific to the paired expression, dynamic selection of difficult examples, or extra margin supervision on the weak side. A [proposed control](RESULTS.md#proposed-experiments) would preserve the selected examples and weak views but shuffle the reference magnitudes among comparable pairs. This tests what matching contributes beyond selection.
