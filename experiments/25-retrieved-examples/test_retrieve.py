import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from stage25 import HERE, VAL, rows, excerpt, pool, worker
from generate import request, run_group


class RetrievalTest(unittest.TestCase):
    def test_overlap(self):
        val = [dict(question="Siapa?", context="a b c d e f g h i j")]
        train = [dict(question=q, context=c, answers=[]) for q,c in
                 [("Siapa!", "zzz"), ("apa", "b c d e f g h i k"), ("apa", "unik")]]
        self.assertEqual([s for s,_ in pool(train,val)], ["unik"])

    def test_end_boundary(self):
        row = dict(question="apa", context="a"*800+"xyz", answers=[dict(text="xyz", answer_start=800)])
        self.assertTrue(excerpt(row)["cuplikan"].endswith("xyz"))

    def test_retry(self):
        packet = dict(context="target", questions=["q","p"], demos=[1,2,3])
        with patch("generate.infer", side_effect=[ValueError(), ["A"], ["B"]]) as mock:
            self.assertEqual(run_group(packet), (["A","B"], True))
            self.assertEqual(mock.call_args.args[0], dict(context="target", questions=["p"], demos=[1,2]))

    def test_private_inputs(self):
        path = HERE/"build"
        h = sha256((path/"data/packets.json").read_bytes()).hexdigest()
        packets = json.loads((path/"data/packets.json").read_text())
        ids = json.loads((HERE/"out"/f"{h}.json").read_text())
        val = {r["id"]:r for r in rows(VAL)}
        seen = []
        for item, group in zip(packets, ids, strict=True):
            self.assertEqual(set(item), {"demos","context","questions"})
            self.assertTrue(all(set(d) == {"cuplikan","pertanyaan","jawaban"} for d in item["demos"]))
            self.assertTrue(all(d["jawaban"] in d["cuplikan"] for d in item["demos"]))
            self.assertEqual(len(item["demos"]), 2*len(group)+1)
            self.assertEqual(request(item)["seed"],42)
            for i,q in zip(group, item["questions"], strict=True):
                self.assertEqual((val[i]["question"],val[i]["context"]), (q,item["context"]))
                seen.append(i)
        self.assertCountEqual(seen, list(val))
        meta = json.loads((path/"kernel/kernel-metadata.json").read_text())
        dataset = json.loads((path/"data/dataset-metadata.json").read_text())
        self.assertTrue(meta["is_private"] and dataset["isPrivate"])
        self.assertEqual(meta["dataset_sources"], [dataset["id"]])
        self.assertFalse(meta["competition_sources"] or meta["kernel_sources"])
        src = worker(h)
        self.assertEqual(src, (path/"kernel/run.py").read_text())
        env = {"__name__":"smoke"}
        exec(src, env)
        self.assertEqual(env["request"](packets[0]), request(packets[0]))


if __name__ == "__main__":
    unittest.main()
