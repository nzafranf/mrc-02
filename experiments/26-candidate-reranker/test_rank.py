import json
import unittest
from copy import deepcopy
from hashlib import sha256

import numpy as np

from rank import validate, pairs, predict_pairs, crossfit
from stage26 import HERE, OUT, VAL, candidates, rows, groups
from assess26 import unpack, METHODS


class Dummy:
    def predict_proba(self,x):
        p = 1/(1+np.exp(-x[:,0]))
        return np.column_stack([1-p,p])


def synthetic():
    return [dict(fold=i%5, group=i, x=[[1,i],[0,i],[-1,i]], y=[1.,.3,0.]) for i in range(25)]


class TestRank(unittest.TestCase):
    def test_blank_and_duplicates(self):
        raw = dict(pred_argmax="Nama",pred="nama")
        options = candidates(raw,[dict(pred="lain")],[("asli","exact"),("salah","invalid")])
        self.assertEqual(options,["Nama","","lain","asli"])

    def test_pairs(self):
        x,y,w = pairs([dict(x=[[1],[2],[3]],y=[0,.5,.5])])
        self.assertEqual(x.shape,(4,1))
        np.testing.assert_allclose(x[::2],-x[1::2])
        np.testing.assert_array_equal(y[::2],~y[1::2])
        np.testing.assert_allclose(w,np.ones(4))

    def test_order(self):
        x = np.array([[2.],[1.],[3.]])
        a,b,c = predict_pairs(Dummy(),[x,x[::-1],x[:1]])
        np.testing.assert_allclose(a,b[::-1])
        self.assertEqual(int(a.argmax()),2)
        self.assertEqual(c.tolist(),[1])

    def test_overlap(self):
        samples = synthetic()
        samples[1]["group"]=0
        with self.assertRaises(ValueError):
            validate(samples)

    def test_held_out_targets_do_not_affect_predictions(self):
        samples = synthetic()
        copy = deepcopy(samples)
        for s in copy:
            if s["fold"]==0:
                s["y"].reverse()
        a,b = [crossfit(s,seeds=(42,)) for s in (samples,copy)]
        self.assertEqual(a[::5],b[::5])

    def test_bundle(self):
        path = HERE/"build"
        raw = (path/"data/packets.json").read_bytes()
        manifest = json.loads((OUT/(sha256(raw).hexdigest()+".json")).read_text())
        samples = json.loads(raw)
        validate(samples)
        self.assertEqual(len(samples),2003)
        self.assertEqual(len({r["group"] for r in samples}),968)
        self.assertTrue(all(len(row)==77 for r in samples for row in r["x"]))
        k = json.loads((path/"kernel/kernel-metadata.json").read_text())
        d = json.loads((path/"data/dataset-metadata.json").read_text())
        self.assertTrue(k["is_private"] and d["isPrivate"])
        self.assertFalse(k["enable_internet"] or k["competition_sources"] or k["kernel_sources"])
        self.assertEqual(k["dataset_sources"],[d["id"]])
        split = rows(VAL)
        folds = {r["id"]:fold for fold,(_,te) in enumerate(groups(split,5)) for r in te}
        self.assertEqual(folds,{m["id"]:m["fold"] for m in manifest})
        fake = [dict(index=j,fold=s["fold"],scores={k:[0.]*len(s["x"]) for k in METHODS})
                for j,s in enumerate(samples)]
        res = unpack(samples,manifest,fake,split)
        self.assertEqual(len(res["pair"]),2003)
        fake[1]["index"]=0
        with self.assertRaises(ValueError):
            unpack(samples,manifest,fake,split)


if __name__=="__main__":
    unittest.main()
