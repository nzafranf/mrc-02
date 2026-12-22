import unittest

from em26 import changes, category, contains


class TestExact(unittest.TestCase):
    def test_containment(self):
        self.assertTrue(contains("pada tahun 2001","tahun 2001"))
        self.assertFalse(contains("tahun 2001","200"))
        self.assertFalse(contains("tahun",""))

    def test_preserve_blank(self):
        self.assertEqual(set(changes("",["x"]*3,["","x"]).values()),{""})
        self.assertEqual(set(changes("x",[""]*3,["","x"]).values()),{"x"})

    def test_unseen_alternative(self):
        new = changes("tahun 2001",["2001","2001","tahun 2001"],["tahun 2001",""])
        self.assertEqual(new["new_option"],"2001")
        self.assertEqual(new["new_unanimous"],"tahun 2001")
        repeated = changes("tahun 2001",["2001"]*3,["tahun 2001","2001"])
        self.assertEqual(repeated["unanimous"],"2001")
        self.assertEqual(repeated["new_unanimous"],"tahun 2001")

    def test_aliases(self):
        self.assertEqual(category(["A","A B"],"a b"),"correct")
        self.assertEqual(category(["A"],"A B"),"too_long")
        self.assertEqual(category(["A B"],"B"),"too_short")
        self.assertEqual(category([],"ABC"),"should_abstain")
        self.assertEqual(category(["B"],""),"missed_answer")


if __name__=="__main__":
    unittest.main()
