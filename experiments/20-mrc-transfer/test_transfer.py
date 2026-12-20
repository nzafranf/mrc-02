import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate
import kernel
import prepare
import review_prompt
from policy import cautious, paraphrase
from confidence import support
import numpy as np
from replay import agree
from boundaries import shorten


class TransferTest(unittest.TestCase):
    def test_cuda_binary_selection(self):
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root) / "llama-server"
            binary.touch()
            with patch.object(kernel.platform, "libc_ver", return_value=("glibc", "2.38")), \
                    patch.object(kernel, "unpack") as unpack:
                self.assertEqual(kernel.server_executable(Path(root)), binary)
                unpack.assert_called_once_with(Path(root), kernel.BINARY, kernel.BIN_SHA)
            with patch.object(kernel.platform, "libc_ver", return_value=("glibc", "2.35")), \
                    patch.object(kernel.subprocess, "run") as run, \
                    patch.object(kernel.subprocess, "check_output", side_effect=[
                        "78a515242438a27c7ae230e1a631be93cbc0fb59", "7.5\n7.5\n"]):
                self.assertEqual(kernel.server_executable(Path(root)), Path(root) / "cmake-build/bin/llama-server")
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", run.call_args_list[1].args[0])

    def test_review_pairing(self):
        packet = dict(context="Sari lahir di Medan.", questions=["Siapa?", "Di mana?"],
                      suggestions=[["Sari"], ["Medan"]])
        req = review_prompt.request(packet)
        pairs = json.loads(req["messages"][0]["content"].split("Pertanyaan:\n")[-1])
        self.assertEqual(pairs["1"]["saran"], ["Sari"])
        self.assertEqual(pairs["2"]["saran"], ["Medan"])
        with self.assertRaises(ValueError):
            review_prompt.request({**packet, "suggestions": [[]]})

    def test_override(self):
        raw = {"pred_argmax": "A", "na_prob": -5}
        empty, invalid, good = ("", "blank"), ("", "invalid"), ("B", "exact")
        self.assertEqual(cautious(raw, empty, empty), "")
        self.assertEqual(cautious(raw, invalid, empty), "A")
        self.assertEqual(cautious(raw, good, empty), "A")
        self.assertEqual(cautious({**raw, "na_prob": -6}, empty, empty), "A")
        self.assertEqual(paraphrase("Siapa?", good, invalid)["review"], "B")

    def test_seed_support(self):
        offsets = np.array([[-1, -1], [0, 3], [4, 7]])
        logits = np.array([[[0., 0.], [2., 3.], [1., 1.]]] * 3)
        windows = [(offsets, logits)]
        self.assertEqual(support("ABC DEF", windows, "ABC")[-2], 3)
        self.assertEqual(support("ABC DEF", windows, "DEF")[-2], 0)
        self.assertTrue(np.isfinite(support("ABC DEF", windows, "AB")).all())

    def test_shortening(self):
        examples = [
            ("Kapan ia pergi?", "tahun 2019", "2019"),
            ("Berapa meja di sana?", "dua puluh meja", "dua puluh"),
            ("Berapa beratnya?", "dua puluh kg", "dua puluh kg"),
            ("Siapa saja yang datang?", "Tuan A, Tuan B", "Tuan A, Tuan B"),
            ("Mengapa ia berhenti?", "karena cuaca buruk", "cuaca buruk"),
            ("Di kota apa dia lahir?", "Kota  Bogor", "Bogor"),
            ("Siapa dia?", "", ""),
        ]
        for question, source, expected in examples:
            self.assertEqual(shorten(question, source), expected)

    def test_ground(self):
        self.assertEqual(evaluate.ground("Kota  Batu.", "Kota Batu"), ("Kota  Batu", "aligned"))
        self.assertEqual(evaluate.ground("Di Jakarta.", "jakarta"), ("Jakarta", "aligned"))
        self.assertEqual(evaluate.ground("25 rumah", "25"), ("25", "exact"))
        self.assertEqual(evaluate.ground("25 rumah", "35"), ("", "invalid"))
        self.assertEqual(evaluate.ground("ABC", ""), ("", "blank"))

    def test_consensus(self):
        self.assertEqual(agree(["Kota Batu", "Batu", "Batu"]), "Batu")
        self.assertEqual(agree(["A", "B", "C"]), "A")
        self.assertEqual(agree(["A", "", ""]), "")

    def test_interleaved_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {"demo": [dict(id=f"hidden{i}", question=f"Which {i}?", context="Foo Bar",
                                  answers=[dict(text="secret")]) for i in range(6)]}
            with patch.object(prepare, "OUT", path), patch.object(evaluate, "OUT", path):
                digest = prepare.package(data, path)
                payload = (path / "packets.json").read_bytes()
                self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
                self.assertNotIn(b"secret", payload)
                self.assertNotIn(b"hidden", payload)
                packet = json.loads(payload)[0]
                req = kernel.request(packet)
                self.assertEqual(len(req["response_format"]["json_schema"]["schema"]["required"]), 5)
                result = path / f"{digest}.jsonl"
                result.write_text('[1, ["bar"]]\n[0, ["Foo", "Foo", "Foo", "Foo", "Foo"]]\n')
                got = evaluate.load_results(path, result, data)
                self.assertEqual(got["demo"]["hidden5"], ("Bar", "aligned"))
                for bad in ('[1, ["bar"]]\n', '[1, ["bar"]]\n[1, ["bar"]]\n', '[1, []]\n'):
                    result.write_text(bad)
                    with self.assertRaises(ValueError):
                        evaluate.load_results(path, result, data)

    def test_training_and_routing(self):
        tune, base, generated = [], {}, {}
        for i in range(6):
            k = str(i)
            tune.append(dict(id=k, question="Kapan?", answers=[{"text": "2000" if i % 2 else "1999"}]))
            base[k] = dict(pred="1999", pred_argmax="1999", na_prob=-1 if i % 2 else -25, score=10)
            generated[k] = ("2000", "exact")
        model = evaluate.fit(tune, base, generated)
        self.assertEqual(evaluate.route(model, tune[0], base["0"], ("", "invalid")), "1999")
        self.assertEqual(evaluate.route(model, tune[1], base["1"], generated["1"]), "2000")


if __name__ == "__main__":
    unittest.main()
