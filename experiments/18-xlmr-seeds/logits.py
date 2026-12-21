"""Export token logits on fixed splits without accessing any reference answers."""
import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "13-span-scoring"))
from extract import MODELS, ROOT, extract, load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="mps")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--save-half", action="store_true")
    ap.add_argument("--splits", nargs="+", choices=["official_val", "test"], default=["official_val"])
    args = ap.parse_args()
    if args.save_half and args.splits != ["official_val"]:
        ap.error("Only package model weights on validation")
    args.reader = "large"
    args.out = args.folder / "archive"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    name, rev = MODELS[args.reader]
    path = args.folder / ("average.pt" if args.save_half else "deploy.pt")
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg = ck["args"]
    if (cfg["model_name"], cfg["revision"], cfg["average_from"], cfg["epochs"], cfg["seed"]) != (
            name, rev, 4, 10, int(args.folder.name.removeprefix("seed"))):
        raise ValueError("Unexpected checkpoint")
    if args.save_half:
        ck["state"] = {k: v.half() for k, v in ck["state"].items()}
        torch.save(ck, args.folder / "deploy.pt")
    tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True)
    config = AutoConfig.from_pretrained(name, revision=rev, num_labels=2)
    with torch.device("meta"):
        model = AutoModelForQuestionAnswering.from_config(config)
    model.load_state_dict(ck["state"], assign=True, strict=True)
    # Nonpersistent position buffers must be materialized before moving off meta.
    emb = model.base_model.embeddings
    pos = torch.arange(config.max_position_embeddings).expand((1, -1))
    emb.register_buffer("position_ids", pos, persistent=False)
    emb.register_buffer("token_type_ids", torch.zeros_like(pos), persistent=False)
    if any(b.is_meta for b in model.buffers()):
        raise ValueError("Uninitialized buffers")
    model.eval().to(device=args.device, dtype=torch.float16 if args.device != "cpu" else torch.float32)
    for split in args.splits:
        path = ROOT.parent / "test.jsonl" if split == "test" else ROOT / "data/processed/official_val.jsonl"
        rows = load_jsonl(path)
        if len(rows) != {"test": 1935, "official_val": 2003}[split]:
            raise ValueError("Unexpected number of questions")
        extract(rows, model, tok, split, args)


if __name__ == "__main__":
    main()
