# Results and interpretation

[Documentation](README.md) · [Method](METHOD.md) · [Raw-to-aggregate procedure](REPRODUCE.md#private-input-reanalysis)

## Main comparison

Every run starts with 250 updates on SLAKE. The main comparison then uses 2,016 mixed updates with matched data order. Each of 72 Cheng development patients contributes one image. Eight held-out stems per image are each asked independently in four formats. Five runs produce 2,880 groups or 11,520 answers. The independent unit for patient-paired inference remains the patient.

| Method | Individual | Strict | Unseen individual | Both unseen | Same wrong name |
|---|---:|---:|---:|---:|---:|
| C · Paired SFT | 61.86 ± 2.04 | 35.10 ± 3.56 | 62.01 ± 1.75 | 46.81 ± 3.56 | 7.95 ± 0.93 |
| J · Symmetric KL | 61.03 ± 1.12 | 34.97 ± 2.39 | 60.33 ± 2.56 | 45.03 ± 3.59 | 8.37 ± 1.61 |
| V · Bidirectional margin | 60.69 ± 1.62 | 33.02 ± 2.97 | 60.40 ± 2.71 | 43.44 ± 3.07 | 7.12 ± 2.02 |
| F · Full-name transfer | 63.43 ± 2.94 | 38.37 ± 5.02 | 63.44 ± 3.37 | 49.97 ± 5.21 | 8.33 ± 2.55 |

Percentages are means ± sample SD over [five seeds](../results/seed_metrics.csv). Individual counts correct complete answers. Strict requires four correct answers per group. Unseen individual uses the two new instructions separately, both unseen requires both correct. Same wrong name requires four identical recognized but incorrect names. Nonstandard outputs count as errors. [Evaluation function](../matemed/evaluation.py)

## Direction and scoring

| Strict contrast | Change (pp) | Patient 95% interval | Holm p | What varies |
|---|---:|---:|---:|---|
| Full − paired | +3.26 | [1.98, 4.58] | < 0.001 | Auxiliary signal |
| Full − symmetric KL | +3.40 | [2.12, 4.69] | < 0.001 | Target and direction |
| Full − bidirectional | +5.35 | [3.85, 6.88] | < 0.001 | Reference gradient |

[Main estimates](../results/full_paired.csv) · [Direction estimates](../results/comparisons.csv). Values use unrounded scores. One pp is a percentage point. The primary contrast keeps its original two-test adjustment. The two direction contrasts form a separate family.

**Direction.** The two full-name margin arms compute equal loss at identical inputs. Allowing both sides to move creates a path to reduce the loss by weakening the stronger view. Detaching that path improves strict accuracy in the matched comparison. Parameters can diverge after a single step. The scalar loss need not remain equal throughout training.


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

[Seed values](../results/full_by_seed.csv) · [Open exact and paired paraphrases](../results/full_metrics.csv) · [Image-paired tests](../results/full_paired.csv). None of these changes passed the eight-test correction, which we retain for the reported subset. SLAKE Closed had unadjusted p = 0.0346. No non-inferiority margin was defined. In 105 VQA-RAD paraphrase pairs, both correct changed from 22.86% to 23.24%, +0.38 pp [−0.55, 1.33].

## Response patterns across instructions

| Correct out of four | Paired SFT | MATE-Med | Net groups |
|---|---:|---:|---:|
| None | 437 (15.17%) | 443 (15.38%) | +6 |
| One to three | 1,432 (49.72%) | 1,332 (46.25%) | −100 |
| All four | 1,011 (35.10%) | 1,105 (38.37%) | +94 |

**Regrouping check.** Individual improvements can raise the all-four score. For each patient and seed, hold each instruction’s accuracy over eight stems fixed. Independently reassign stems within each instruction. The expected strict rate equals the product of the four rates, averaged over patients and seeds. [Expected rates](../results/regrouping.csv) were 28.49% and 31.17%. Observed minus expected was 6.61 and 7.20 points. The difference was +0.59 points (patient interval [−0.09, 1.30], unadjusted p = 0.097, [excess row](../results/focus_paired.csv)). Regrouping also disrupts shared question difficulty. The joint accuracy gain is clear, but this check cannot isolate a separate consistency effect.

## Failure analysis

A [matrix cell](GALLERY.md#transitions) counts one seed, patient and held-out stem per observation. The [analysis](../scripts/reanalyse.py) sums four correctness flags in each arm, then increments the cell at row C and column F. It pools observations across seeds without voting. The same patient contributes 40 times. The diagonal means equal counts, even if different prompts succeeded.

Paired SFT answered at least once correctly in 2,443 of 2,880 groups (84.83%) and all four correctly in 1,011 (35.10%). The displayed rates differ by 49.73 points. Using the exact numerator, 1,432 groups scored one to three correct (49.72%). This within-arm comparison describes expression sensitivity.

* **Where did the extra successes come from?** [Transition counts](../results/transitions.csv) use the number of correct answers before (rows) and after (columns). Of 176 newly strict groups, 133 (75.57%) had already scored three out of four. Conversely, 133 of the 594 groups that started at three reached four (22.39%). Only 1 of 437 previously all-wrong groups became strict. Another 82 lost strict status, leaving 94 net gains. This pattern fits more stable use of partially correct responses. Chance hits can also enter the partially correct group.
* **Can consistency amplify mistakes?** Label switching fell from 56.56% to 52.47%, but repeated wrong labels rose from 229 to 240 groups (+0.38 pp, CI [−0.35, 1.08]). [Class breakdown](../results/focus_byclass.csv) shows strict performance barely changed for meningioma (45.31% → 45.21%), while glioma and pituitary tumor improved.
* **Does the model rely more on the lesion?** In 36 disjoint pairs with different labels, getting both images right under the same prompt improved by 2.22 pp. The differential response to equal-area lesion versus control masks changed by −0.10 pp [−0.96, 0.76], adjusted p = 0.848. [Visual probes](../results/focus_visual.csv) · [Paired tests](../results/focus_paired.csv). Better cross-image performance does not establish better lesion localization.
* **Can a step-level safeguard help?** A training-time reference protection variant (H) reached 37.53% strict, below both full transfer and the fixed reduced-weight control (I) at 38.37%. H − F was −0.83 pp [−1.49, −0.21], adjusted p = 0.021. [Metrics](../results/protection_metrics.csv) · [Contrasts](../results/protection_paired.csv). H and I are archived analyses, outside the portable training objective.

## Inference and uncertainty

For Cheng, average within patients over seeds and questions, then resample 72 paired patients 20,000 times. Intervals are individual percentile intervals. Archived tests used two-sided paired sign flips with 100,000 draws or enumeration on small supports. The study's [published analysis](../results/full_paired.csv) and [independent replay](../results/comparisons.csv) use different random streams. For F − C the upper limit is 4.58 versus 4.55 pp. Jointly resampling seeds and patients gives [1.04, 5.83] pp. All five seeds improved, but a two-sided sign test on five seeds alone gives p = 0.0625.

The primary and external QA tables retain the original Holm families of two and eight tests. The release shows the relevant contrasts only. The external values can be checked against the archive, but their complete adjustment cannot be regenerated from a subset. The separate exact replay treats its single primary contrast as one test. Its primary p-value is distinct from the reported, adjusted study result.

The [new exact replay](../scripts/reanalyse.py) convolves integer signed hit differences at the patient level and applies Holm adjustment within each named family. Its [output](../results/exact_paired.csv) includes pointwise bootstrap intervals using the replay random stream. Exact and Monte Carlo p-values are kept distinct. Patient-level outcomes are required to rerun these tests. No patient-level data are included. The development and external results informed repeated project decisions. Independent evaluation remains open.

## Proposed experiments

The [direction comparison](#direction-and-scoring) leaves three explanations open. The stronger view may supply a useful sample-specific target, the gate may select informative difficult cases, or the weaker side may benefit from extra margin supervision alone. These controls are proposals. None is a new result.

| Control | What it would distinguish |
|---|---|
| Fixed margin | Use one training-set target for both views, matched for auxiliary weight. Test whether a generic separation penalty suffices. |
| Weak-only margin | Keep the active pairs and weaker sides but substitute a constant target. Separate hard-example selection from target magnitude. |
| Random teacher | Randomize the reference within eligible pairs. Match update frequency and inspect inactive gaps to separate direction from fewer updates. |
| Shuffled teacher margin | Preserve each selected weak side and permute detached targets across other patients within label and training step. Match active-gap rates and report loss scale. A matched-target advantage would support sample-specific information beyond difficulty. |
| Confidence and CE teachers | Compare maximum candidate probability with lowest gold answer cross-entropy as separate selection rules. Test the role of labels and the strongest rival. |
| Asymmetric KL | Keep the same teacher selection but transfer its detached candidate distribution. Test the choice of a scalar target at fixed direction. |
| Gradient conflict | Measure per-loss gradient dot products on shared LoRA weights and track reference predictions after updates. Quantify indirect interference. |
| Image replacement | Hold text fixed and swap the scan before accepting a reference. Check whether responses track the image, with same-label image swaps as controls. |
| Cross-model and independent-patient evaluation | Repeat on a different VLM and tokenizer, then evaluate a frozen protocol on previously unseen patients, including negative cases. Separate portability from development-set reuse. |

[Related work](RELATED_WORK.md) compares reference selection and gradient direction across tasks.
