import unittest
import torch
from matemed import objective, asymmetric, calibrate

class Tests(unittest.TestCase):
    def test_direction(self):
        x=torch.tensor([[1.4,-.2]],requires_grad=True)
        y=asymmetric(x)
        self.assertAlmostEqual(y.item(),.55,places=5)
        y.backward()
        self.assertEqual(x.grad.tolist(),[[0.,-.5]])
        x.grad=None
        asymmetric(x,bidirectional=True).backward()
        self.assertEqual(x.grad.tolist(),[[.5,-.5]])
    def test_gate_and_cap(self):
        self.assertEqual(asymmetric(torch.tensor([[.25,-2.],[-1.,-3.],[4.,3.]])).item(),0.)
    def test_shared_prefix(self):
        x=torch.tensor([[[[-1.,-.2,-3.,0.],[-1.,-1.,-.4,0.]],
                         [[-1.,-.5,-.2,0.],[-1.,-.2,-.4,0.]]]])
        n=torch.full((1,2,2),3)
        self.assertTrue(torch.allclose(objective(x,n,0.,"F",1)[1],torch.tensor([[.4,-.15]])))
        self.assertGreater(objective(x,n,0.,"F",1)[1][0,0].item(),0.)
        loss=objective(x,n,0.,"C")[0].item()
        x[...,3]=-50.
        self.assertEqual(objective(x,n,0.,"C")[0].item(),loss)
        for k in "CJVF":self.assertTrue(torch.isfinite(objective(x,n,0.,k)[0]))
    def test_calibrate(self):
        self.assertAlmostEqual(calibrate(torch.tensor([1.,-2.]),torch.tensor([.25,-.5])),4.)


    def test_margin_gradient_regimes(self):
        # Expected loss and gradients for one pair, before joint-loss weighting.
        cases = [
            ((1.40, -0.20), 0.55, (0., -0.5), (0.5, -0.5)),
            ((0.50, 0.90), 0.04, (-0.2, 0.), (-0.2, 0.2)),
            ((1.25, 0.25), 0.25, (0., -0.5), (0.5, -0.5)),
            ((4., 2.5), 0.0625, (0., -0.25), (0., -0.25)),
            ((0.25, -2.), 0., (0., 0.), (0., 0.)),
            ((0.7, 0.7), 0., (0., 0.), (0., 0.)),
        ]
        for pair, expected, detached, both in cases:
            for bidirectional, grad in [(False, detached), (True, both)]:
                with self.subTest(pair=pair, bidirectional=bidirectional):
                    x = torch.tensor([pair], dtype=torch.float64, requires_grad=True)
                    loss = asymmetric(x, bidirectional=bidirectional)
                    self.assertAlmostEqual(loss.item(), expected)
                    loss.backward()
                    torch.testing.assert_close(x.grad, x.new_tensor([grad]))

    def test_inactive_pair_keeps_batch_denominator(self):
        x = torch.tensor([[1.4, -0.2], [0.25, -2.]], requires_grad=True)
        loss = asymmetric(x)
        self.assertAlmostEqual(loss.item(), 0.275, places=6)
        loss.backward()
        torch.testing.assert_close(x.grad, x.new_tensor([[0., -0.25], [0., 0.]]))

    def test_stop_gradient_does_not_freeze_a_shared_parameter(self):
        # The two margins share a scalar with opposite signs.
        w = torch.tensor(1.4, requires_grad=True)
        pair = torch.stack((w, 1.2 - w)).unsqueeze(0)
        pair.retain_grad()
        asymmetric(pair).backward()
        self.assertEqual(pair.grad[0, 0].item(), 0.)
        self.assertAlmostEqual(w.grad.item(), 0.5)
        self.assertLess((w - 0.1 * w.grad).item(), w.item())
