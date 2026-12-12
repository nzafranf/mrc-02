"""Extract frozen reader logits and character offsets without referring to gold answers."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "04-plm-indobert"))
from plm_qa import build_eval_features, collate, load_jsonl, postprocess, write_preds

MODELS = {"large": ("deepset/xlm-roberta-large-squad2", "dafe59921a75cdffc06ed3ad6e45c581b22b85cc"),
          "zero": ("deepset/xlm-roberta-base-squad2", "a5fab9908c8d856e8c583fd41ba6d92444e46477")}


@torch.inference_mode()
def extract(rows, model, tok, split, args):
    feats = build_eval_features(tok, rows, 384, 128)
    feats.sort(key=lambda f: len(f["input_ids"]))
    logits = np.full((len(feats), 384, 2), -np.inf, dtype=np.float32)
    offsets = np.full(logits.shape, -1, dtype=np.int32)
    for start in range(0, len(feats), args.batch):
        windows = feats[start:start + args.batch]
        batch = collate(windows, tok.pad_token_id)
        result = model(**{k: v.to(args.device) for k, v in batch.items()})
        values = torch.stack([result.start_logits, result.end_logits], dim=-1).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite token scores")
        for j, feat in enumerate(windows):
            n = len(feat["input_ids"])
            logits[start+j, :n] = values[j, :n]
            offsets[start+j, :n] = [o or (-1, -1) for o in feat["offsets"]]
        if start % (args.batch * 40) == 0:
            print(split, start, len(feats), flush=True)
    preds = postprocess(rows, feats, logits[:, :, 0], logits[:, :, 1])
    for r in rows:
        p = preds[r["id"]]
        s = p["start_char"]
        if p["pred"] and (s < 0 or r["context"][s:s+len(p["pred"])] != p["pred"]):
            raise ValueError("Invalid offsets")
    write_preds(preds, rows, args.out / f"preds_{split}.jsonl")
    np.savez_compressed(args.out / f"{split}.npz", offsets=offsets, logits=logits,
                        index=[f["ex"] for f in feats], ids=[r["id"] for r in rows],
                        revision=MODELS[args.reader][1])
    print(split, len(preds), len(feats), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--splits", choices=["train", "dev", "official_val", "test"], nargs="+",
                        default=["dev", "official_val"])
    parser.add_argument("--reader", choices=MODELS, default="large")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    name, rev = MODELS[args.reader]
    tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(name, revision=rev,
                                                         use_safetensors=True).eval().to(args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        path = ROOT.parent / "test.jsonl" if split == "test" else ROOT / f"data/processed/{split}.jsonl"
        extract(load_jsonl(path)[:args.limit], model, tok, split, args)


if __name__ == "__main__":
    main()
