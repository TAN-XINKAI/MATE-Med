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
        self.assertEqual(objective(x,n,0.,"D")[1].abs().sum().item(),0.)
        loss=objective(x,n,0.,"C")[0].item()
        x[...,3]=-50.
        self.assertEqual(objective(x,n,0.,"C")[0].item(),loss)
        for k in "CDJVF":self.assertTrue(torch.isfinite(objective(x,n,0.,k)[0]))
    def test_calibrate(self):
        self.assertAlmostEqual(calibrate(torch.tensor([1.,-2.]),torch.tensor([.25,-.5])),4.)
