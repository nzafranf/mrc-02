"""Small local checks for folds, candidate handling and paired learning."""
import unittest
import numpy as np

from compare import candidate_set, design, pair_fit, predict, synthetic, vector


class ReviewTests(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(candidate_set("Maret", ("MARET.", "exact"), ("", "blank")), ["Maret", ""])
        self.assertEqual(candidate_set("Bali", ("Bali", "exact"), ("", "invalid")), ["Bali"])
        self.assertEqual(candidate_set("", ("X", "invalid"), ("Y", "exact")), ["", "Y"])

    def test_candidate_support(self):
        raw = dict(pred="Jawa", pred_argmax="Jawa", na_prob=-20., score=7.0)
        x = vector("Di mana?", raw, ("", "invalid"), ("", "blank"), "")
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[-6:].tolist(), [0, 0, 0, 1, 1, 1])

    def test_requires_grounding(self):
        with self.assertRaisesRegex(ValueError, "Nonliteral"):
            design([dict(id="a", context="A")], {"a": dict(pred_argmax="A")},
                   {"a": ("C", "exact")}, {"a": ("A", "exact")})

    def test_no_passage_leakage(self):
        with self.assertRaisesRegex(ValueError, "Passage reused"):
            predict([{"context": "Kota[12]  Batu"}], [{"context": "KOTA Batu"}], {}, {}, {}, {})

    def test_pair_reversal(self):
        train = [dict(id="a", answers=[{"text": "B"}])]
        m = pair_fit(train, {"a": (["A", "B"], np.array([[0., 1.], [1., 0.]]))})
        self.assertGreater(m.decision_function([[1., 0.]])[0], 0)
        diff = m.decision_function([[1., -1.], [-1., 1.]])
        self.assertAlmostEqual(diff[0], -diff[1])

    def test_synthetic_fallback(self):
        preds = synthetic([{"id": "i"}], {"i": ("awal", "exact")}, {"i": ("", "blank")},
                          {"i": ("", "invalid")})
        self.assertEqual(preds["gemma"]["i"], "awal")
        self.assertEqual(preds["qwen"]["i"], "")
        self.assertEqual(preds["fill"]["i"], "awal")


if __name__ == "__main__":
    unittest.main()
