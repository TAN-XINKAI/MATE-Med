"""CPU gradient check with a tiny, randomly initialized Transformers model."""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from matemed import objective
from matemed.scoring import score_candidates


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=32, n_positions=32, n_embd=16, n_layer=1, n_head=2,
        pad_token_id=0, eos_token_id=1, bos_token_id=2, use_cache=False,
        resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.,
    ))
    # Fixed symbolic IDs illustrate two equivalent prompts. Two names share a prefix.
    ids = torch.tensor
    prompts = [[ids([2, 3]), ids([2, 3, 4])]]
    choices = [[ids([5, 6]), ids([5, 7]), ids([8])]]
    lp, lengths = score_candidates(model, prompts, choices, eos_id=1, pad_id=0)
    qa = model(input_ids=ids([[2, 9, 10, 1]]), labels=ids([[-100, -100, 10, 1]]))
    total, margins, transfer = objective(lp, lengths, qa.loss)
    total.backward()
    grad = model.transformer.wte.weight.grad
    if not torch.isfinite(grad).all() or grad.norm() == 0:
        raise RuntimeError("Expected a finite gradient")
    print("PASS | Random GPT-2 decoder, no downloaded weights.", margins.detach().tolist())


if __name__ == "__main__":
    main()
