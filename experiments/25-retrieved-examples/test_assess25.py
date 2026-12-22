import unittest

from assess25 import parse, groups


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.split = [dict(id="1", question="Kapan?", context="Tahun 1997.")]
        self.packets = [dict(questions=["Kapan?"], context="Tahun 1997.")]
        self.manifest = [["1"]]

    def parse(self, results):
        return parse(self.packets, self.manifest, self.split, results)

    def test_ground(self):
        self.assertEqual(self.parse([[0, ["1997"], False]]), ({"1":("1997","exact")},0))
        self.assertEqual(self.parse([[0, ["2000"], True]]), ({"1":("","invalid")},1))
        self.assertEqual(self.parse([[0, [""], False]]), ({"1":("","blank")},0))

    def test_bad_results(self):
        good = [0, ["1997"], False]
        for result in ([], [good,good], [[0,[],False]], [[1,[""],False]], [[0,[2],False]]):
            with self.assertRaises(ValueError):
                self.parse(result)
        self.packets[0]["context"] += "x"
        with self.assertRaises(ValueError):
            self.parse([good])

    def test_context_groups(self):
        rows = [dict(id=i, context=str(i//3)) for i in range(30)]
        covered = []
        for train,held in groups(rows,5):
            covered.extend(r["id"] for r in held)
            contexts = {r["context"] for r in train}
            self.assertTrue(all(r["context"] not in contexts for r in held))
            for inner,check in groups(train,3):
                inner_contexts = {r["context"] for r in inner}
                self.assertFalse(inner_contexts.intersection(r["context"] for r in check+held))
        self.assertCountEqual(covered, range(30))


if __name__ == "__main__":
    unittest.main()
