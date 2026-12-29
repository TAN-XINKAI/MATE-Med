# Reproduction guide

[Documentation](README.md) · [Training protocol](protocol.md) · [Objective](METHOD.md) · [Result definitions](RESULTS.md)

## Three kinds of reproduction

| Goal | Inputs | Coverage |
|---|---|---|
| Inspect the numerical claims and rebuild the figures | Python 3.10+ | All aggregate files are public. A check of an interval against archived endpoints cannot independently recover patient uncertainty. |
| Exercise the algorithm on CPU | PyTorch 2.2+ | Prompt schedule, candidate-specific teacher forcing, joint loss, optimizer steps, score normalization and tests. The tiny decoder uses fabricated inputs. |
| Repeat Janus training or patient inference | Authorized datasets, model, tokenizer, original sampling records, cache and hardware | The training recipe and portable components are available. The study's Janus preprocessing, split manifest, feature banks and end-to-end launcher are outside this release. |

## Public checks

Run commands from the root in a fresh virtual environment. For a CPU-only machine, install a compatible CPU wheel of PyTorch before installing the other dependencies.

```console
python scripts/verify.py
python scripts/figures.py --check
python scripts/check_docs.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m matemed.demo --arms paired kl bidirectional full
```

The [synthetic demo](../matemed/demo.py) runs 16 optimizer steps per arm from the same starting parameters. Each pair shares an image intensity and uses different prompt IDs. The code samples no real patient. The displayed loss and gradient vectors for the two-margin example are deterministic. Final toy losses have no clinical interpretation. The short-budget objective can also be exercised with `python -m matemed.demo --config configs/short.json --arms paired full`. Only the scale is read from the study configuration by this toy experiment.

The [optional Transformers example](../examples/hf_causal.py) initializes GPT-2 from a tiny config and backpropagates through its causal logits. It downloads no checkpoints.

```console
python -m pip install -r requirements-examples.txt
python -m examples.hf_causal
```

## Minimal PyTorch example

```python
import torch
from matemed import asymmetric

margins = torch.tensor([[1.4, -0.2]], requires_grad=True)
loss = asymmetric(margins)
loss.backward()
torch.testing.assert_close(loss, torch.tensor(0.55))
torch.testing.assert_close(margins.grad, torch.tensor([[0.0, -0.5]]))
```

## Adapting a decoder

[score_candidates](../matemed/scoring.py) expects a causal decoder returning `.logits` with a position for each input ID. Pass two unpadded prompts per image and K unpadded answer continuations per image, gold first. Use the tokenizer's actual continuation boundary, including any leading space required after the chat template. Prompts must end just before answer generation. Omit EOS from the candidate input. The function appends EOS as a target, right-pads, expands image tensors along the batch axis and gathers shifted log probabilities.

```python
from matemed import objective
from matemed.scoring import score_candidates

def training_step(model, prompts, answers, pixels, eos, pad, qa_loss, optimizer):
    optimizer.zero_grad()
    logp, lengths = score_candidates(
        model, prompts, answers, eos, pad, image_kwargs={"pixel_values": pixels}
    )
    loss, margins, auxiliary = objective(logp, lengths, qa_loss, arm="F")
    loss.backward()
    import torch
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()
```

This is an adapter pattern. For a VLM that expands visual placeholders internally, align the answer positions after expansion or supply its gathered log probabilities directly. The adapter rejects a sequence-length mismatch. The public decoder example exercises the text interface. It does not implement Janus visual embedding preparation. The [integration test](../tests/test_integration.py) checks the tensor path with unequal lengths and image conditioning against token-by-token scoring.

## Data and training recipe

1. Obtain [Cheng brain tumor MRI](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), [SLAKE](https://www.med-vqa.com/slake/), [VQA-RAD](https://www.nature.com/articles/sdata2018251) and [Janus-Pro](https://github.com/deepseek-ai/Janus) under their own access terms.
2. Group 3,064 Cheng slices by 233 people. Exclude 41 people used in earlier evaluation. Split the remaining 192 into a training pool of 120 and development set of 72. Require four distinct slices per eligible training patient, leaving 104. Choose class-balanced nested subsets per seed. Five 48-person runs cover 95 different training patients. Keep one slice per development patient and 24 patients per tumor class. Check patient disjointness, image duplicates, nonempty annotations, dimensions and grayscale range. Normalize per slice and use 384 × 384 inputs. Region annotations are only used for screening and the separate masking diagnostic.
3. Drop the empty English SLAKE training record (qid 1622). Retain 4,918 questions from 450 images. Start all arms at the same 250-update SLAKE checkpoint. Use 36 ordinary QA answers plus six two-view MRI pairs per update. The [prompt stream](../matemed/pairs.py) generates 2,016 pairs per seed, one common pair of strings per minibatch. Each 144-step block balances all 24 first-view cells. Its first and second question indices were compared against all 10,080 original scheduled updates. This does not reconstruct patient or ordinary QA order.
4. Use [the main configuration](../configs/janus1b.json) for the full study. Restart AdamW at phase boundaries, with weight decay 0.01 and gradient norm clipping at 1. Update the last block's output and down projections with rank-48 LoRA (565,248 parameters). The local training run reused frozen pre-projection activations for every candidate prefix. The portable loss works with either cached or online logits.
5. [Short-budget runs](../configs/short.json) start at the same warmup and use 288 updates at 0.00005. Each arm uses 6, 12, 24 or 48 training patients, four slices each, and 1,728 total slice draws. Keep the two arms paired within each budget. Never pool the two schedules.
6. For Cheng decode independently with the prompts produced by `evaluation_views`. Use greedy full-vocabulary generation, no answer list and at most 24 generated tokens. Pass each four-answer list to [score_group](../matemed/evaluation.py). SLAKE test contains 645 open and 416 closed questions on 96 images. VQA-RAD has 179 open and 272 closed questions on 203 images. Open uses normalized token multiset intersection divided by the reference length per response. Exact match compares the complete normalized strings. The original external evaluation normalizer and question-level outputs are outside the public package.

## Private-input reanalysis

With authorized, aligned study outputs and NumPy (included in `requirements-examples.txt`), run the following **outside any public data path**. Keep private inputs and all individual predictions untracked.

```console
python scripts/reanalyse.py private/answer_codes.npz private/aggregates
```

[Analysis code](../scripts/reanalyse.py) expects an NPZ archive that loads without pickle.

| Field | Shape and meaning |
|---|---|
| `pred` | 12 × 5 × 72 × 8 × 4 integer predictions, ordered arm, seed, patient, question, expression. 0 indicates an unrecognized response. |
| `labels` | 72 aligned integer labels. 1 meningioma, 2 glioma, 3 pituitary tumor. |
| `arms` | 12 strings. C, F, J, V and M/U followed by 6, 12, 24 or 48. |
| `seeds` | 63, 107, 211, 337 and 461 in order. |

The script writes `regrouping.csv`, `seed_metrics.csv`, `transitions.csv` and `exact_paired.csv`. It never reconstructs individual predictions from means. External QA and visual intervention results have separate archived summaries and are outside this script. To rerun the exact experiments, an authorized collaborator would additionally need the original private ordering and frozen model/cache versions.
