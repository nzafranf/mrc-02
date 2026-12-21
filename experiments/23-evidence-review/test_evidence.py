import unittest

from assess23 import parse, override, signal
from judge import body, decode
from stage23 import choices


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.packet = dict(context="Dua kota Medan dan Bandung", question="Di kota mana?",
                           choices=["Medan", "", "Bandung"])
        self.forward = [0, False, 0, [.8, .1, .1], 3]
        self.reverse = [0, True, 0, [.9, .1, 0], 2]

    def read(self, *lines):
        return parse([self.packet], [["val_tune","q"]], lines)["q"]

    def test_choices(self):
        self.assertEqual(choices("Medan, Medan", ["Medan","Medan,"]),["","Medan"])
        with self.assertRaises(ValueError):
            choices("Medan", ["Jakarta"])

    def test_unshuffle(self):
        self.assertIn("A. Bandung", body(self.packet, True)["messages"][0]["content"])
        answer = {"choices":[{"message":{"content":"C"},"logprobs":{"content":[
            {"top_logprobs":[{"token":"C","logprob":0.0},{"token":"A","logprob":-3.0}]}]}}]}
        pick, p, count = decode(answer, 3, True)
        self.assertEqual((pick,count),(0,2))
        self.assertGreater(p[0],.95)
        self.assertAlmostEqual(sum(p),1)

    def test_unsupported_answer(self):
        with self.assertRaises(ValueError):
            decode({"choices":[{"message":{"content":"Z"}}]},2,True)

    def test_integrity(self):
        for lines in [(self.forward,), (self.forward,self.forward), (self.forward,[0,True,3,[1,0,0],1]),
                      (self.forward,[0,True,0,[0,0,0],1]), (self.forward,[0,True,0,[1,float("nan"),0],1])]:
            with self.assertRaises(ValueError):
                self.read(*lines)

    def test_consensus(self):
        record = self.read(self.forward, self.reverse)
        self.assertAlmostEqual(signal(record,"Medan")[0],.85)
        self.assertEqual(override(record,"Bandung"),"Medan")
        self.assertEqual(override(record,"",True),"")
        self.assertEqual(override(record,""),"Medan")

    def test_order_sensitive(self):
        record=self.read(self.forward,[0, True, 1, [0,1,0],1])
        self.assertEqual(override(record,"Bandung"),"Bandung")


if __name__ == "__main__":
    unittest.main()
