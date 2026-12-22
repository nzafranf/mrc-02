from copy import deepcopy
import json
import unittest

import numpy as np

from stage27 import HERE, N, variants, auxiliary, endpoints
from correct import validate, train, SEEDS
from assess27 import choose, load_local, unpack


def synthetic():
    aux = [dict(x=[[1,i],[0,i]],y=[1,0]) for i in range(30)]
    rows = [dict(**r,group=i,fold=i%5,z=[[1],[0]]) for i,r in enumerate(aux)]
    return dict(aux=aux,samples=rows)


class TestBoundary(unittest.TestCase):
    def test_bidirectional(self):
        ctx = "Ia ke Kota Bandung pada Minggu. Mereka pulang."
        spans, n = variants(ctx, ["Kota Bandung", "Kota Bandung", ""])
        self.assertEqual(n,1)
        texts = {ctx[a:b] for a,b in spans}
        self.assertTrue({"Bandung","Kota","ke Kota Bandung","Kota Bandung pada Minggu"}<=texts)
        self.assertFalse(any("Mereka" in t for t in texts))

    def test_reject_overlap(self):
        row = dict(question="Kapan?", context="satu dua tiga empat lima enam tujuh delapan",
                   answers=[dict(text="satu",answer_start=0)])
        other = dict(question="Siapa?",context="satu dua tiga empat lima enam tujuh delapan lagi")
        self.assertEqual(list(auxiliary([row],[other])),[])

    def test_token_gaps(self):
        z = np.array([[[0,0],[2,3],[4,1]]]*3)
        start,end = endpoints("a b",[(np.array([[-1,-1],[0,1],[1,3]]),z)])
        np.testing.assert_array_equal(start[2],[0,0,0])
        np.testing.assert_array_equal(end[3],[-2,-2,-2])

    def test_abstention_and_unrelated(self):
        opts = ["kota Bandung","Bandung","Jakarta"]
        self.assertEqual(choose("",opts,[0,0,1]),"")
        self.assertEqual(choose(opts[0],opts,[.4,.5,.95]),opts[0])
        self.assertEqual(choose(opts[0],opts,[.2,.6,.95]),opts[1])
        self.assertEqual(choose(opts[1],opts,[.7,.4,.9]),opts[0])

    def test_split(self):
        data = synthetic()
        data["samples"][1]["group"] = 0
        self.assertRaises(ValueError,validate,data)

    def test_held_labels(self):
        a = synthetic()
        b = deepcopy(a)
        for r in b["samples"]:
            if r["fold"]==0:
                r["y"].reverse()
        self.assertEqual(train(a,(42,),4)[::5],train(b,(42,),4)[::5])

    def test_manifest(self):
        p = HERE/"build"
        h,manifest,split,folds,old = load_local()
        data = json.loads((p/"data/packets.json").read_bytes())
        validate(data)
        examples = data["samples"]
        self.assertEqual(len(examples),2003)
        self.assertEqual(len({s["group"] for s in examples}),968)
        self.assertEqual(len(data["aux"]),4415)
        fake = []
        for j,(r,m,s) in enumerate(zip(split,manifest,examples,strict=True)):
            self.assertEqual(folds[r["id"]],s["fold"])
            aliases = {N(t["text"]) for t in r["answers"]}
            self.assertEqual(s["y"],[int(N(t) in aliases) for t in m["options"]])
            scores = {k+str(seed):[.5]*len(s["y"]) for k in ("em","control") for seed in SEEDS}
            fake.append(dict(index=j,fold=s["fold"],scores=scores))
        self.assertEqual(unpack(split,manifest,fake,old)["em"],old)
        fake[0]["index"] = 1
        self.assertRaises(ValueError,unpack,split,manifest,fake,old)
        meta = json.loads((p/"kernel/kernel-metadata.json").read_text())
        dataset = json.loads((p/"data/dataset-metadata.json").read_text())
        self.assertTrue(meta["is_private"] and dataset["isPrivate"])
        self.assertFalse(meta["enable_internet"] or meta["competition_sources"] or meta["kernel_sources"])
        self.assertEqual(meta["dataset_sources"],[dataset["id"]])
        self.assertEqual((p/"kernel/run.py").read_text(),f"EXPECTED_SHA = {h!r}\n"+(HERE/"correct.py").read_text())


if __name__=="__main__":
    unittest.main()
