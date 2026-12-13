"""Small deterministic tests. No weights, course data or network access required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_seeds import align, check_decode, MODELS, postprocess, select


class TestAlignment(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b = [Path(folder.name) / name for name in ("a.npz", "b.npz")]
        self.rows = [dict(id="a", context="satu dua"), dict(id="b", context="satu dua")]
        self.z = np.full((2, 384, 2), -np.inf, dtype=np.float32)
        self.z[:, :3, :] = [[[1, 1], [3, 3], [2, 2]]]
        off = np.full(self.z.shape, -1, dtype=np.int32)
        off[:, 1:3] = [[0, 4], [5, 8]]
        self.data = dict(offsets=off, logits=self.z, ids=["a", "b"], index=[0, 1],
                         revision=MODELS["large"][1])
        np.savez(self.a, **self.data)

    def test_mean(self):
        z = self.z.copy()
        z[:, 2, :] = 9
        np.savez(self.b, **dict(self.data, logits=z))
        feats, scores = align(self.rows, {"a": self.a, "b": self.b})
        avg = np.mean(list(scores.values()), axis=0)
        pred = postprocess(self.rows, feats, avg[:, :, 0], avg[:, :, 1])
        self.assertEqual(pred["a"]["pred"], "dua")
        self.assertEqual(pred["b"]["na_prob"], -9.0)

    def test_tied_spans_only(self):
        feats, _ = align(self.rows, {"a": self.a})
        self.z[0, 2] = 3
        pred = postprocess(self.rows, feats, self.z[:, :, 0], self.z[:, :, 1])
        alt = "dua" if pred["a"]["pred"] == "satu" else "satu"
        orig = dict(pred, a=dict(pred["a"], pred=alt, start_char=5 if alt == "dua" else 0))
        self.assertEqual(check_decode(self.rows, feats, self.z, pred, orig), 1)
        orig["a"]["score"] -= 1
        with self.assertRaises(ValueError):
            check_decode(self.rows, feats, self.z, pred, orig)
        orig["a"].update(score=pred["a"]["score"], pred="atu", start_char=1)
        with self.assertRaises(ValueError):
            check_decode(self.rows, feats, self.z, pred, orig)

    def test_reject(self):
        changed = self.data["offsets"].copy()
        changed[1, 1, 1] = 5
        errors = [dict(offsets=changed), dict(ids=["b", "a"]), dict(index=[1, 0]),
                  dict(index=[1, 1]), dict(revision="wrong")]
        for value in (np.nan, np.inf, -np.inf):
            invalid = self.z.copy()
            invalid[0, 1] = value
            errors.append(dict(logits=invalid))
        for replacement in errors:
            with self.subTest(changed=list(replacement)), self.assertRaises(ValueError):
                np.savez(self.b, **dict(self.data, **replacement))
                align(self.rows, {"a": self.a, "b": self.b})

    def test_fold_isolation(self):
        path = self.a.with_suffix(".jsonl")
        path.write_text(''.join('{"id":"%s","pred":"dua","start_char":5,"na_prob":1}\n' % i
                                for i in ("a", "b")))
        folds = [([0], [1]), ([1], [0])]
        pred, _ = select(self.rows, dict(a=["dua"], b=[]), {"test": path}, folds)
        self.assertEqual(pred, {"a": "", "b": "dua"})


if __name__ == "__main__":
    unittest.main()
