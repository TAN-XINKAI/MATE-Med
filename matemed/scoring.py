"""Teacher forcing for decoder-only models with input-aligned causal logits."""
import torch
from torch.nn.utils.rnn import pad_sequence


def score_candidates(model, prompts, answers, eos_id, pad_id, image_kwargs=None):
    """Score two prompts per image and K answers per prompt. Supply unpadded 1-D
    LongTensors on the model device. Answers omit EOS, ordered gold first for
    each image. image_kwargs carries tensor inputs with leading axis B.

    The caller handles chat templates and multimodal token expansion. Logits
    must cover each input position, including image placeholders.
    """
    if not prompts or len(answers) != len(prompts):
        raise ValueError("Provide B pairs and B candidate lists")
    b, k = len(prompts), len(answers[0])
    if k < 2 or any(len(p) != 2 or len(a) != k for p, a in zip(prompts, answers)):
        raise ValueError("Expected two prompts per image and a fixed K >= 2")
    rows, targets, offsets = [], [], []
    for pair, choices in zip(prompts, answers):
        for prompt in pair:
            for answer in choices:
                if any(t.ndim != 1 or not t.numel() or t.dtype != torch.long
                       for t in (prompt, answer)):
                    raise ValueError("Use nonempty one-dimensional token IDs")
                if (answer == eos_id).any():
                    raise ValueError("Omit EOS from the answer")
                rows.append(torch.cat((prompt, answer)))
                targets.append(torch.cat((answer, answer.new_tensor([eos_id]))))
                offsets.append(len(prompt) - 1)
    ids = pad_sequence(rows, batch_first=True, padding_value=pad_id)
    lengths = ids.new_tensor([len(t) for t in targets])
    pos = torch.arange(ids.size(1), device=ids.device)
    attention = pos[None] < ids.new_tensor([len(t) for t in rows])[:, None]
    extra = {}
    for key, tensor in (image_kwargs or {}).items():
        if len(tensor) != b:
            raise ValueError("Expected one image input per pair")
        extra[key] = tensor.repeat_interleave(2 * k, dim=0)
    logits = model(input_ids=ids, attention_mask=attention.long(), **extra).logits
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("Align expanded visual tokens to the model's logits first")
    targets = pad_sequence(targets, batch_first=True, padding_value=0)
    steps = pos[:targets.size(1)][None]
    valid = steps < lengths[:, None]
    where = (ids.new_tensor(offsets)[:, None] + steps).masked_fill(~valid, 0)
    batch = torch.arange(len(rows), device=ids.device)[:, None]
    pred = logits[batch, where].float().log_softmax(-1)
    logp = pred.gather(-1, targets.unsqueeze(-1)).squeeze(-1).masked_fill(~valid, 0)
    return logp.reshape(b, 2, k, -1), lengths.reshape(b, 2, k)
