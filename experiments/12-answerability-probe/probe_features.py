"""Cache one vector per window and layer. Gold is read only for training targets."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "04-plm-indobert"))
from plm_qa import build_eval_features, collate, load_jsonl

MODEL = "deepset/xlm-roberta-base-squad2"
REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
LAYERS = (7, 12)


def contains_gold(example, offsets):
    valid = [o for o in offsets if o is not None and o[0] != o[1]]
    if not valid or example["is_impossible"]:
        return False
    lo, hi = valid[0][0], valid[-1][1]
    for a in example["answers"]:
        text = a["text"]
        start = a["answer_start"] + len(text) - len(text.lstrip())
        end = a["answer_start"] + len(text.rstrip())
        if lo <= start < end <= hi:
            return True
    return False


@torch.inference_mode()
def extract(rows, model, tok, split, device, path, batch_size):
    feats = build_eval_features(tok, rows, 384, 128)
    feats.sort(key=lambda f: len(f["input_ids"]))
    indices = np.asarray([f["ex"] for f in feats])
    record = dict(ids=np.asarray([r["id"] for r in rows]), index=indices, model=MODEL, revision=REVISION)
    if split == "train":
        labels = np.array([contains_gold(rows[f["ex"]], f["offsets"]) for f in feats])
        covered = set(indices[labels])
        actual = {i for i, r in enumerate(rows) if not r["is_impossible"]}
        if covered != actual:
            raise ValueError(f"Gold alignment misses {len(actual ^ covered)} training questions")
        record["labels"] = labels
    for layer in LAYERS:
        record[f"layer{layer}"] = np.empty((len(feats), model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(feats), batch_size):
        batch = collate(feats[i:i + batch_size], tok.pad_token_id)
        outputs = model.base_model(**{k: v.to(device) for k, v in batch.items()}, output_hidden_states=True)
        for layer in LAYERS:
            record[f"layer{layer}"][i:i + batch_size] = outputs.hidden_states[layer][:, 0, :].float().cpu().numpy()
        del outputs
        if i % (batch_size * 40) == 0:
            print(split, i, len(feats), flush=True)
    if any(not np.isfinite(record[f"layer{layer}"]).all() for layer in LAYERS):
        raise ValueError("Non-finite hidden states")
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **record)
    temp.replace(path)
    print(split, len(rows), "questions", len(feats), "windows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--splits", nargs="+", choices=["train", "dev", "official_val", "test"],
                    default=["train", "dev", "official_val"])
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    if args.check_only:
        data = load_jsonl(ROOT / "data/processed/train.jsonl")
        features = build_eval_features(tok, data, 384, 128)
        matched = {f["ex"] for f in features if contains_gold(data[f["ex"]], f["offsets"])}
        assert matched == {i for i, r in enumerate(data) if not r["is_impossible"]}
        print("Matched all", len(matched), "answerable questions in", len(features), "windows")
        return
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL, revision=REVISION,
                                                         use_safetensors=True).eval().to(args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        source = ROOT.parent / "test.jsonl" if split == "test" else ROOT / f"data/processed/{split}.jsonl"
        extract(load_jsonl(source), model, tok, split, args.device, args.out / f"{split}.npz", args.batch_size)


if __name__ == "__main__":
    main()
