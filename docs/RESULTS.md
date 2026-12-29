# Results and interpretation

[Documentation](README.md) · [Method](METHOD.md) · [Raw-to-aggregate procedure](REPRODUCE.md#private-input-reanalysis)

## Main comparison

Every run starts with 250 updates on SLAKE. The main comparison then uses 2,016 mixed updates with matched data order. Each of 72 Cheng development patients contributes one image. Eight held-out stems per image are each asked independently in four formats. Five runs produce 2,880 groups or 11,520 answers. The independent unit for patient-paired inference remains the patient.

| Method | Individual | Strict | Unseen individual | Both unseen | Same wrong name |
|---|---:|---:|---:|---:|---:|
| C · Paired SFT | 61.86 ± 2.04 | 35.10 ± 3.56 | 62.01 ± 1.75 | 46.81 ± 3.56 | 7.95 ± 0.93 |
| J · Symmetric KL | 61.03 ± 1.12 | 34.97 ± 2.39 | 60.33 ± 2.56 | 45.03 ± 3.59 | 8.37 ± 1.61 |
| V · Bidirectional margin | 60.69 ± 1.62 | 33.02 ± 2.97 | 60.40 ± 2.71 | 43.44 ± 3.07 | 7.12 ± 2.02 |
| D · First-token transfer | 63.58 ± 2.62 | 38.78 ± 4.69 | 63.37 ± 3.54 | 50.28 ± 5.82 | 8.68 ± 2.50 |
| F · Full-name transfer | 63.43 ± 2.94 | 38.37 ± 5.02 | 63.44 ± 3.37 | 49.97 ± 5.21 | 8.33 ± 2.55 |

Percentages are means ± sample SD over [five seeds](../results/seed_metrics.csv). Individual counts correct complete answers. Strict requires four correct answers per group. Unseen individual uses the two new instructions separately, both unseen requires both correct. Same wrong name requires four identical recognized but incorrect names. Nonstandard outputs count as errors. [Evaluation function](../matemed/evaluation.py)

## Direction and scoring

| Strict contrast | Change (pp) | Patient 95% interval | Holm p | What varies |
|---|---:|---:|---:|---|
| Full − paired | +3.26 | [1.98, 4.58] | < 0.001 | Auxiliary signal |
| Full − first | −0.42 | [−1.22, 0.38] | 0.3515 | Scoring granularity and scale |
| Full − symmetric KL | +3.40 | [2.12, 4.69] | < 0.001 | Target and direction |
| Full − bidirectional | +5.35 | [3.85, 6.88] | < 0.001 | Reference gradient |

[Main estimates](../results/full_paired.csv) · [Direction estimates](../results/comparisons.csv). Values use unrounded scores. One pp is a percentage point. The first two comparisons form one Holm family. The final two form another.

**Direction.** The two full-name margin arms compute equal loss at identical inputs. Allowing both sides to move creates a path to reduce the loss by weakening the stronger view. Detaching that path improves strict accuracy in the matched comparison. Parameters can diverge after a single step. The scalar loss need not remain equal throughout training.

**Token choice.** First-token transfer yields more strict successes (1,117 versus 1,105) and more repeated wrong names (250 versus 240). The three names have distinct opening tokens. Shared prefixes motivate complete-name scoring, but no measured advantage over the first-token variant was established.

**Timing.** Strict accuracy was 23.85% with fixed prompts for 1,728 steps followed by transfer for 288 steps (X), 36.25% when replacing the fixed prompts with paired SFT (L), 37.15% with transfer for only the first 1,728 steps (W), and 38.37% with transfer throughout. Full minus L was +2.12 pp (adjusted p < 0.001). Full minus W was +1.22 pp (adjusted p = 0.089). [Schedules](../results/focus_summary.csv) · [Four timing contrasts](../results/focus_paired.csv)

## Generalization

**Unseen instructions.** Two new instructions tested on held-out stems gave 3,572 → 3,654 correct individual answers out of 5,760. Both correct increased from 1,348 to 1,439 out of 2,880 groups. The gain was +3.16 pp [2.05, 4.31]. In a post hoc family of 12 exact paired tests (eight stems, two single instructions, their mean and their conjunction), adjusted p was 0.0084 for the mean and < 0.001 for the conjunction. The suffix and prefix separately did not pass correction (0.0708 and 0.1992). Seven stems improved, but only Q6 and Q8 passed correction. [Hits and exact tests](../results/exact_paired.csv) · [Prompts](../matemed/pairs.py)

**Limited labels.** A separate experiment starts at the same SLAKE checkpoint but runs for 288 mixed updates. M is paired SFT and U uses full names with a fixed factor of 4. Patient counts refer to the supplementary MRI labels, excluding SLAKE.

| Patients | Slices | Draws per slice | Paired strict (%) | Transfer strict (%) | Difference (pp) and 95% CI |
|---:|---:|---:|---:|---:|---:|
| 6 | 24 | 72 | 11.18 | 13.16 | +1.98 [0.97, 3.09] |
| 12 | 48 | 36 | 11.25 | 12.60 | +1.35 [0.42, 2.33] |
| 24 | 96 | 18 | 10.45 | 11.84 | +1.39 [0.66, 2.19] |
| 48 | 192 | 9 | 11.18 | 13.40 | +2.22 [1.11, 3.37] |

All four [within-budget contrasts](../results/comparisons.csv) pass their own Holm correction. More patients reduce exposure per slice. The absolute results show no monotonic trend. At 48 patients repeated wrong names rise from 32.50% to 35.80% and individual accuracy reaches only 29.29%, below the balanced constant-class score of 33.33%. These results do not estimate a scaling law or how many labels can be saved.

**General QA.** The 2,016-step checkpoints were evaluated on SLAKE and VQA-RAD. Open measures reference-token recall. Closed and open exact match compare complete normalized strings.

| Metric | Paired SFT | Full name | Difference (pp) | Image 95% interval | Holm p |
|---|---:|---:|---:|---:|---:|
| SLAKE Open | 74.71 | 74.37 | −0.34 | [−0.75, 0.09] | 0.719 |
| SLAKE Closed | 77.64 | 76.92 | −0.72 | [−1.35, −0.14] | 0.277 |
| VQA-RAD Open | 11.76 | 11.90 | +0.13 | [−0.26, 0.55] | 1.000 |
| VQA-RAD Closed | 56.99 | 57.06 | +0.07 | [−0.57, 0.69] | 1.000 |

[Seed values](../results/full_by_seed.csv) · [Open exact and paired paraphrases](../results/full_metrics.csv) · [Image-paired tests](../results/full_paired.csv). None of these changes passed the eight-test correction, which also includes full versus first-token transfer. SLAKE Closed had unadjusted p = 0.0346. No non-inferiority margin was defined. In 105 VQA-RAD paraphrase pairs, both correct changed from 22.86% to 23.24%, +0.38 pp [−0.55, 1.33].

## Failure analysis

* **Where did the extra successes come from?** [Transition counts](../results/transitions.csv) use the number of correct answers before (rows) and after (columns). Of 176 newly strict groups, 133 had already scored three out of four. Only 1 of 437 previously all-wrong groups became strict. Another 82 lost strict status, leaving 94 net gains. This pattern fits more stable use of partially correct responses. Chance hits can also enter the partially correct group.
* **Can consistency amplify mistakes?** Label switching fell from 56.56% to 52.47%, but repeated wrong labels rose from 229 to 240 groups (+0.38 pp, CI [−0.35, 1.08]). [Class breakdown](../results/focus_byclass.csv) shows strict performance barely changed for meningioma (45.31% → 45.21%), while glioma and pituitary tumor improved.
* **Does the model rely more on the lesion?** In 36 disjoint pairs with different labels, getting both images right under the same prompt improved by 2.22 pp. The differential response to equal-area lesion versus control masks changed by −0.10 pp [−0.96, 0.76], adjusted p = 0.848. [Visual probes](../results/focus_visual.csv) · [Paired tests](../results/focus_paired.csv). Better cross-image performance does not establish better lesion localization.
* **Can a step-level safeguard help?** A training-time reference protection variant (H) reached 37.53% strict, below both full transfer and the fixed reduced-weight control (I) at 38.37%. H − F was −0.83 pp [−1.49, −0.21], adjusted p = 0.021. [Metrics](../results/protection_metrics.csv) · [Contrasts](../results/protection_paired.csv). H and I are archived analyses, outside the portable training objective.

## Inference and uncertainty

For Cheng, average within patients over seeds and questions, then resample 72 paired patients 20,000 times. Intervals are individual percentile intervals. Archived tests used two-sided paired sign flips with 100,000 draws or enumeration on small supports. The study's [published analysis](../results/full_paired.csv) and [independent replay](../results/comparisons.csv) use different random streams. For F − C the upper limit is 4.58 versus 4.55 pp. Jointly resampling seeds and patients gives [1.04, 5.83] pp. All five seeds improved, but a two-sided sign test on five seeds alone gives p = 0.0625.

The [new exact replay](../scripts/reanalyse.py) convolves integer signed hit differences at the patient level and applies Holm adjustment within each named family. Its [output](../results/exact_paired.csv) includes pointwise bootstrap intervals using the replay random stream. Exact and Monte Carlo p-values are kept distinct. Patient-level outcomes are required to rerun these tests. No patient-level data are included. The development and external results informed repeated project decisions. Independent evaluation remains open.
