import unittest
import torch

from span_loss import boundary_risk
from stage24 import patch, ROOT, QA


class RiskTest(unittest.TestCase):
    def risk(self, s, e, target=(2, 3), width=3):
        return boundary_risk(s, e, torch.tensor([[0,0,1,1,1,0]]),
                             torch.tensor([target[0]]), torch.tensor([target[1]]), width)

    def scores(self, i):
        x = torch.zeros(1, 6)
        x[0, i] = 40
        return x

    def test_exact_and_near_misses(self):
        self.assertAlmostEqual(self.risk(self.scores(2), self.scores(3)).item(), 0)
        self.assertAlmostEqual(self.risk(self.scores(2), self.scores(4)).item(), .6, places=6)
        self.assertAlmostEqual(self.risk(self.scores(4), self.scores(4)).item(), 1)

    def test_null(self):
        null = self.scores(0)
        self.assertAlmostEqual(self.risk(null, null, (0,0)).item(), 0)
        self.assertAlmostEqual(self.risk(null, null).item(), 1)
        self.assertAlmostEqual(self.risk(self.scores(2), self.scores(3), (0,0)).item(), 1)

    def test_mask_and_gradients(self):
        z = torch.zeros(1,6,requires_grad=True)
        r = self.risk(z,z)
        r.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[0,1], 0)
        self.assertEqual(z.grad[0,5], 0)
        self.assertLess(z.grad[0,2], 0)
        self.assertGreater(z.grad[0,0], 0)

    def test_unrepresentable(self):
        self.assertEqual(self.risk(self.scores(0),self.scores(0),width=1).item(),0)

    def test_empty_context(self):
        x = torch.zeros(1,4)
        p = torch.zeros(1,dtype=torch.long)
        self.assertEqual(boundary_risk(x,x,x,p,p).item(),0)

    def test_bundle(self):
        src = patch((ROOT/QA).read_text())
        self.assertIn('context_mask = batch.pop("context_mask")', src)
        self.assertIn('0.5 * risk', src)
        self.assertRaises(ValueError, patch, src)


if __name__ == "__main__":
    unittest.main()
