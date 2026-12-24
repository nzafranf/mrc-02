"""Unit and packaging checks. No training or API calls."""

import json
import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch
import train32 as worker
from stage32 import HERE, OUT, N, course, edges, folds, labels


class Checks(unittest.TestCase):
    def test_supervision(self):
        ctx = "Pulau Bali disebut Bali."
        gold = [
            {"text": "Bali", "answer_start": 6},
            {"text": "Pulau Bali", "answer_start": 0},
        ]
        y = labels(ctx, ["", "Bali", "Pulau", "Bali disebut", "Bali."], gold)
        self.assertEqual(y[0], [0, 0, 0, 0, 0, 1])
        self.assertEqual(y[1], [1, 1, 1, 1, 1, 1])
        self.assertEqual(y[2][3:], [1, 0, 1])
        self.assertEqual(y[3][3:], [1, 0, 1])
        self.assertEqual(y[4][1:], [1, 1, 1, 1, 1])
        self.assertEqual(labels(ctx, [""], []), [[1, 1, 1, 0, 0, 0]])

    def test_selection(self):
        ptr = np.array([0, 3, 6])
        old = np.array([0, 4])
        out = worker.choose(
            ptr, np.arange(2), old, np.array([0.1, 0.99, 0.2, 0.95, 0.73, 0.80])
        )
        np.testing.assert_array_equal(out[0], [1, 3])
        np.testing.assert_array_equal(out[1], [0, 5])
        np.testing.assert_array_equal(out[2], [0, 4])

    def test_margin_requires_strict_improvement(self):
        scores = np.array([0.7, 0, worker.MARGIN, 0.7, 0, worker.MARGIN + 0.01])
        _, staged, careful = worker.choose(
            np.array([0, 3, 6]), np.arange(2), np.array([1, 4]), scores
        )
        np.testing.assert_array_equal(staged, [2, 5])
        np.testing.assert_array_equal(careful, [1, 5])

    def test_isolation(self):
        x = np.array([[1.0], [2.0], [800.0]], dtype="f")
        scaled = worker.standardize(x, np.array([0, 1]))
        np.testing.assert_array_equal(scaled[:, 0], [-1.0, 1.0, 5.0])
        with self.assertRaises(AssertionError):
            list(
                worker.assignments(
                    {
                        "fold": np.arange(5),
                        "group": np.array([0, 0, 1, 2, 3]),
                        "report": np.array([0, 0, 1, 1, 1], dtype=bool),
                    }
                )
            )

    def test_heads(self):
        y = torch.ones(2, 6)
        for joint in (False, True):
            net = worker.Network(2, 3)
            logits = net(torch.zeros(2, 2), torch.zeros(2, 3))
            loss = worker.objective(
                logits, y, torch.ones(2), torch.tensor([False, True]), joint
            )
            grad = torch.autograd.grad(loss, logits)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(bool(grad[1, 1:].abs().sum()), joint)
            self.assertTrue((grad[0, 3:5] == 0).all())

    @unittest.skipUnless(
        (HERE / "build/data/choices32.npz").exists(), "private inputs absent"
    )
    def test_real_package(self):
        path = HERE / "build/data/choices32.npz"
        digest = sha256(path.read_bytes()).hexdigest()
        meta = json.loads((HERE / "build/kernel/kernel-metadata.json").read_text())
        self.assertTrue(meta["is_private"])
        self.assertFalse(
            any(
                meta[k]
                for k in (
                    "enable_gpu",
                    "enable_internet",
                    "competition_sources",
                    "kernel_sources",
                )
            )
        )
        self.assertEqual(
            (HERE / "build/kernel/run.py").read_text(),
            (HERE / "train32.py").read_text().replace("@INPUT_SHA@", digest),
        )
        records = json.loads((OUT / (digest + ".json")).read_text())
        with np.load(path, allow_pickle=False) as package:
            data = {k: package[k] for k in package.files}
        for a in data.values():
            self.assertIn(a.dtype.kind, "bif")
            self.assertTrue(np.isfinite(a).all())
        split = edges.rows(edges.VAL)
        np.testing.assert_array_equal(folds(split), data["fold"])
        for j, (r, m) in enumerate(zip(split, records, strict=True)):
            self.assertEqual(m["id"], r["id"])
            a, b = data["ptr"][j : j + 2]
            opts = m["options"]
            self.assertEqual(opts[0], "")
            self.assertEqual(len(opts), b - a)
            self.assertEqual(len(set(map(N, opts))), len(opts))
            self.assertTrue(all(t in r["context"] for t in opts))
            self.assertEqual(bool(data["report"][j]), m["report"] is not None)
            for k, key in [("anchor", "old"), ("anchor_report", "report")]:
                idx = data[k][j]
                if m[key] is None:
                    self.assertEqual(idx, -1)
                else:
                    self.assertEqual(N(opts[idx - a]), N(m[key]))

        def stub(*args):
            return np.zeros(len(args[5]), dtype=np.float32)

        with (
            patch.object(worker, "fit", side_effect=stub) as fit,
            patch("builtins.print"),
        ):
            scores = worker.predictions(
                {k: v for k, v in data.items() if not k.startswith("anchor")}
            )
        self.assertEqual(fit.call_count, 36)
        # With identical candidate scores the free decoder must always pick blank.
        tab = worker.metrics(data, scores)
        self.assertEqual(tab["oof"]["mean"]["baseline"]["score"], 85.5288)
        self.assertEqual(tab["report"]["mean"]["baseline"]["score"], 86.8981)
        gold = course.read_reference(edges.VAL)
        empty = 100 * course.score_rows(gold, dict.fromkeys(gold, ""))["score"]
        self.assertEqual(tab["oof"]["mean"]["single_task"]["score"], round(empty, 4))
        self.assertEqual(tab["oof"]["mean"]["stage_margin"]["changed"], 0)


if __name__ == "__main__":
    unittest.main()
