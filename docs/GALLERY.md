# Figure gallery

[Documentation](README.md) · [Source](../scripts/figures.py)

Run `python scripts/figures.py` from the repository root. The standard library writes editable SVG with a white background, embedded labels and no remote fonts or scripts. `python scripts/figures.py --check` compares fresh plots against the tracked files.

## Motivation

![One illustrated scan yields two names](../assets/01-motivation.svg)

**Figure 1.** Geometric illustration of a change in format with a fixed label. No patient image or case record appears.

## Framework

![Paired prompts share one model](../assets/02-framework.svg)

**Figure 2.** Candidate bars illustrate score order. A gold lead supplies a target during training. Inference is independent free generation. [Method](METHOD.md)

## Mechanism

![Gradients with a detached and live reference](../assets/03-gradient.svg)

**Figure 3.** Illustrative scores rounded to margins of 1.4 and −0.2. Check both gradients with `python -m matemed.demo`.

## Main results

![Four definitions of success on the same MRI questions](../assets/04-results.svg)

**Figure 4.** Individual responses, strict groups, single unseen responses and pairs of unseen responses have different denominators. [Scores](../results/performance.csv) · [Seed-level measurements](../results/seed_metrics.csv)

## Direction

![Strict accuracy per training seed and method](../assets/05-ablation.svg)

**Figure 5.** The bidirectional and full-name losses differ in their backward paths. The first-token variant changes the score. Points are seed estimates. SD is across seeds. [Paired contrasts](../results/comparisons.csv)

## Generalization

![Separate training budgets and external QA contrasts](../assets/06-generalization.svg)

**Figure 6.** Left, 288 mixed updates with matched [label budgets](../results/performance.csv). Right, 2,016-update models and [image-paired QA estimates](../results/full_paired.csv). Intervals are pointwise. The eight-test correction applies to p-values.
