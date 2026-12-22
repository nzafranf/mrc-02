import unittest
from assess24 import threshold, conservative


class PolicyTest(unittest.TestCase):
    def test_tied_margins_change_together(self):
        split = [dict(id=i, answers=[{"text":"ok"}] if i == 0 else []) for i in range(3)]
        raw = {i:dict(na_prob=1.0, pred="ok") for i in range(3)}
        self.assertLess(threshold(split, raw), 1)
        raw[0]["na_prob"] = -2
        self.assertEqual(threshold(split, raw), -2)

    def test_must_agree_on_a_reviewed_span(self):
        self.assertEqual(conservative("a", "b", "b", ["a", "b"]), "b")
        self.assertEqual(conservative("a", "b", "c", ["a", "b"]), "a")
        self.assertEqual(conservative("a", "c", "c", ["a", "b"]), "a")

    def test_no_abstention_change(self):
        self.assertEqual(conservative("", "x", "x", ["", "x"]), "")
        self.assertEqual(conservative("x", "", "", ["", "x"]), "x")


if __name__ == "__main__":
    unittest.main()
