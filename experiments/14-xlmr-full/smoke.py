"""Offline integration test for averaging, using a randomly initialized miniature encoder."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import subprocess
import torch
from transformers import BertConfig, BertForQuestionAnswering, BertTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "04-plm-indobert"))
from plm_qa import load_jsonl, update_average


def main():
    torch.manual_seed(42)
    layer = torch.nn.Linear(3, 2)
    snapshots = []
    mean = None
    for n in range(1, 8):
        with torch.no_grad():
            layer.weight.add_(n)
        snapshots.append(layer.weight.detach().clone())
        mean = update_average(layer, mean, n)
    torch.testing.assert_close(mean["weight"], torch.stack(snapshots).mean(0))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "results"
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "apa", "di", "ke", "?", "."]
        tok = BertTokenizer(vocab={v: i for i, v in enumerate(vocab)})
        tok.save_pretrained(tmp)
        BertForQuestionAnswering(BertConfig(vocab_size=len(tok), hidden_size=24, intermediate_size=32,
                                            num_hidden_layers=2, num_attention_heads=2)).save_pretrained(tmp)
        cli = [sys.executable, "-B", "experiments/04-plm-indobert/plm_qa.py"]
        subprocess.run(cli + ["--model-name", tmp, "--max-train-samples", "8", "--max-eval-samples", "8",
                              "--batch-size", "4", "--epochs", "2", "--average-from", "1", "--out-dir", str(folder),
                              "--save-checkpoint"], check=True, cwd=ROOT)
        path = folder / "sample.jsonl"
        path.write_text("".join((ROOT / "data/processed/dev.jsonl").read_text().splitlines(True)[:8]))
        for state, pred in [("average", "average"), ("checkpoint", "dev")]:
            dest = folder / "restored.jsonl"
            subprocess.run(cli + ["--predict-only", "--checkpoint", str(folder / f"{state}.pt"),
                                  "--split-file", str(path), "--out", str(dest)], check=True, cwd=ROOT)
            assert load_jsonl(dest) == load_jsonl(folder / f"preds_{pred}.jsonl")
        assert len(list(folder.glob("preds_epoch*.jsonl"))) == 2
        print("Both checkpoints round-trip and all epoch outputs exist.")


if __name__ == "__main__":
    main()
