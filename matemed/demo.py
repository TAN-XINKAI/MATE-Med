"""Exercise the study loss on synthetic CPU inputs. No model downloads."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .objective import asymmetric, objective
from .scoring import score_candidates

ARMS = {"paired": "C", "first": "D", "full": "F", "kl": "J", "bidirectional": "V"}


class ToyDecoder(nn.Module):
    """A causal recurrent decoder. One synthetic intensity conditions each pair."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(20, 12)
        self.image = nn.Linear(1, 12)
        self.decoder = nn.GRU(12, 12, batch_first=True)
        self.head = nn.Linear(12, 20)

    def forward(self, input_ids, attention_mask, pixel_values):
        hidden, _ = self.decoder(self.tokens(input_ids), self.image(pixel_values)[None])
        return SimpleNamespace(logits=self.head(hidden))


def demo(arms, scale):
    torch.set_num_threads(1)
    for bidirectional in (True, False):
        d = torch.tensor([[1.4, -0.2]], requires_grad=True)
        term = asymmetric(d, bidirectional=bidirectional)
        term.backward()
        print("bidirectional" if bidirectional else "detached",
              f"loss={term.item():.2f} gradient={d.grad.tolist()}")
    for arm in arms:
        torch.manual_seed(63)
        model = ToyDecoder()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        ids = torch.tensor
        prompts = [[ids([2, 3]), ids([2, 3, 4])], [ids([2, 3]), ids([2, 3, 4])]]
        answers = [[ids([5, 8]), ids([6]), ids([7])],
                   [ids([6]), ids([7]), ids([5, 8])]]
        images = {"pixel_values": torch.tensor([[1.], [-1.]])}
        before = model.head.weight.detach().clone()
        active = 0
        for step in range(16):
            opt.zero_grad()
            logp, lengths = score_candidates(model, prompts, answers, 1, 0, images)
            qa = model(ids([[2, 9]]), ids([[1, 1]]), ids([[0.]]))
            ordinary = nn.functional.cross_entropy(qa.logits[0], ids([9, 1]))
            loss, margins, aux = objective(logp, lengths, ordinary, ARMS[arm], scale)
            active += int(aux.item() > 0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if torch.equal(before, model.head.weight):
            raise RuntimeError("No parameter changed")
        print(f"{arm:14s} final loss={loss.item():.4f} steps with auxiliary loss={active}/16")
    print("PASS | Synthetic CPU updates only. No study measurements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--config", type=Path, default=Path("configs/janus1b.json"))
    args = p.parse_args()
    demo(args.arms, json.loads(args.config.read_text(encoding="utf-8"))["scale"])
