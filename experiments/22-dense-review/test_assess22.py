"""Offline checks with invented answers only."""
import unittest

from assess22 import fill, synthetic, verify
from stage22 import swap_model
from support import options


class ReviewTest(unittest.TestCase):
    def test_matching_reference(self):
        verify({"q": "Jawa"}, {"q": 2}, [{"id": "q", "pred": "Jawa", "fold": 2}])

    def test_reject_incomplete_or_changed_reference(self):
        ref = [{"id": "q", "pred": "Jawa", "fold": 2}]
        for p, f in [({}, {}), ({"q": ""}, {"q": 2}), ({"q": "Jawa"}, {"q": 1})]:
            with self.subTest(p=p, f=f), self.assertRaises(ValueError):
                verify(p, f, ref)

    def test_dense_fill_is_limited(self):
        sparse, dense = ("Jawa", "exact"), ("Bali", "aligned")
        self.assertEqual(fill(sparse, dense), sparse)
        for missing in [("", "blank"), ("", "invalid")]:
            self.assertEqual(fill(missing, dense), dense)
            self.assertEqual(fill(missing, ("", "invalid")), missing)

    def test_valid_abstention_distinct_from_invalid_text(self):
        out = synthetic([{"id": "q"}], {"q": ("Bali", "exact")},
                        {"q": ("", "invalid")}, {"q": ("", "blank")})
        self.assertEqual(out, {"sparse": {"q": "Bali"}, "dense": {"q": ""}, "fill": {"q": "Bali"}})

    def test_candidate_coverage(self):
        row = {"context": "Bali Jawa Lombok"}
        base = {"pred_argmax": "", "pred": "Jawa"}
        first, sparse, dense = ("Bali", "exact"), ("Lombok", "exact"), ("", "invalid")
        self.assertEqual(options(row, base, first, sparse, dense), ["", "Lombok", "Bali", "Jawa"])
        self.assertEqual(options(row, base, ("", "blank"), sparse, dense), [""])
        with self.assertRaises(ValueError):
            options(row, base, ("Sumatra", "exact"), sparse, dense)

    def test_reject_unknown_source(self):
        with self.assertRaises(ValueError):
            swap_model("print('unknown')")


if __name__ == "__main__":
    unittest.main()
