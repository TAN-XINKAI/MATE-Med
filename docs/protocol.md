# Study protocol

## Population and split

Cheng has 3,064 slices from 233 patients. We excluded 41 patients used in earlier work. The remaining split assigns 120 to the training side and 72 to development. Of 104 eligible training patients with four or more slices, each full training run uses 48 and begins with 12. Development uses one slice per patient and 24 patients per label. No training patient enters development. The task uses three tumor types on tumor-positive images. There is no healthy control here.

SLAKE contributes 4,918 cleaned English training questions from 450 images. Its test split contains 645 open and 416 closed questions. VQA-RAD has 179 open and 272 closed evaluation questions. Use the original access terms for [Cheng](https://doi.org/10.6084/m9.figshare.1512427), [SLAKE](https://www.med-vqa.com/slake/) and [VQA-RAD](https://doi.org/10.1038/sdata.2018.251).

## Inputs and objective

1. Adapt Janus-Pro-1B to English SLAKE questions. Start every treatment from that same checkpoint. Train the last transformer block's output and down projections using rank-48 LoRA. The four mixed-training phases are specified in [the configuration](../configs/janus1b.json).
2. Select six MRI slices with two expressions each. Use eight training questions crossed with three formats. Preserve the clinical intent and label, vary the response instruction and sometimes the wording. Never pair questions asking for different attributes.
3. For each candidate, teacher-force its own prefix and gather log probability of each answer token plus EOS. Order candidates with the gold answer first. Right-pad and pass the tensor and valid lengths to the objective. Cross-entropy includes EOS. The margin score averages over name tokens only. No competing label is given as an input option during evaluation.
4. For calibration use the plain paired baseline at step 144, sampling every sixth minibatch of its first 144 steps, across five seeds. The 720 training pairs give a ratio of median absolute margins of 0.5 / 0.13564116. This restores the approximate margin scale. It does not calibrate correctness probabilities.
5. With two margins, stop the gradient of the larger margin clipped above at 3. If the larger margin exceeds 0.25, penalize each positive shortfall with smooth L1, averaged across expressions. Optimize 0.75 times ordinary QA cross-entropy plus 0.25 times the sum of naming cross-entropy and 0.15 times the auxiliary loss.
6. At evaluation, greedily generate up to 24 tokens independently for each question. Compare the entire normalized response to the name. Eight held-out questions times four formats yield 32 responses per patient. Strict success requires all four to be correct. Repeating the same wrong class four times is tracked separately.

## Comparisons and uncertainty

C is paired cross-entropy, D uses first-token margins, F uses full names, J uses symmetric KL between scaled candidate distributions and V allows reference gradients. H tests per-step margin protection against an answer-only AdamW candidate. I fixes the average coefficient. M and U use 288 updates at a specified number of patients, with U using scale 4 to avoid a separate calibration sample.

The signed differences average over questions and seeds within each patient before resampling 72 patients 20,000 times. The paired sign-flip test uses 100,000 simulations unless small enough to enumerate. The C/D, J/V and four budget comparisons form separate Holm families. The independent recheck in comparisons.csv has a separate random stream, so interval endpoints can differ slightly from full_paired.csv. The jlo and jhi columns also resample the five seeds. Open is reference-token recall. Closed and open exact match use entire normalized answers. Test sets have been consulted repeatedly. All results are exploratory.
