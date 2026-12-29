import unittest
from types import SimpleNamespace
import torch

from matemed.demo import ToyDecoder
from matemed.pairs import TRAIN, HELD_OUT, evaluation_views, training_pairs
from matemed.scoring import score_candidates
from matemed import objective


class Integration(unittest.TestCase):
    def test_schedule(self):
        pairs = list(training_pairs(63))
        self.assertEqual(len(pairs), 2016)
        self.assertEqual(pairs, list(training_pairs(63)))
        self.assertNotEqual(pairs, list(training_pairs(107)))
        self.assertFalse(set(TRAIN) & set(HELD_OUT))
        for k in range(0, 2016, 144):
            cells = [a for a, b in pairs[k:k+144]]
            self.assertEqual(len(set(cells)), 24)
            self.assertTrue(all(cells.count(a) == 6 for a in cells))
        self.assertFalse({p for pair in pairs for p in pair} &
                         {p for q in HELD_OUT for p in evaluation_views(q)})
        self.assertTrue(all(a != b for a, b in pairs))

    def test_teacher_forcing(self):
        model = ToyDecoder()
        t = torch.tensor
        prompts = [[t([2]), t([2, 3])], [t([4]), t([4, 6])]]
        candidates = [[t([8]), t([8, 5])], [t([7, 6]), t([8])]]
        pix = t([[0.8], [-1.1]])
        logp, lengths = score_candidates(model, prompts, candidates, 1, 0, {"pixel_values": pix})
        for i in range(2):
            for j, prompt in enumerate(prompts[i]):
                for k, answer in enumerate(candidates[i]):
                    history = prompt.tolist()
                    for n, token in enumerate(answer.tolist()+[1]):
                        y = model(t([history]), None, pix[i:i+1])
                        expected = y.logits[0, -1].log_softmax(-1)[token]
                        torch.testing.assert_close(logp[i, j, k, n], expected)
                        history.append(token)
        total, _, _ = objective(logp, lengths, 0.)
        total.backward()
        self.assertGreater(model.image.weight.grad.norm().item(), 0.)

    def test_alignment(self):
        t = torch.tensor
        def unaligned(**kw):
            return SimpleNamespace(logits=torch.zeros(4, 7, 18))
        with self.assertRaisesRegex(ValueError, "Align"):
            score_candidates(unaligned, [[t([2]), t([2])]], [[t([3]), t([4])]], 1, 0)

    def test_gate_and_direction_after_candidate_scoring(self):
        logp = torch.tensor([[[[-.2, -.8], [-1.6, -.2]],
                              [[-.6, -.8], [-.4, -.2]]]], requires_grad=True)
        lengths = torch.full((1, 2, 2), 2)
        a, d, f = objective(logp, lengths, 0., "F", 1)
        b, _, v = objective(logp, lengths, 0., "V", 1)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(f, v)
        self.assertAlmostEqual(f.item(), .55)
        grad = torch.autograd.grad(f, logp)[0]
        self.assertEqual(grad[:, 0].abs().sum(), 0.)
        self.assertLess(grad[0, 1, 0, 0].item(), 0.)
