"""Save immutable lower-layer XLM-R representations once per split. Never cache labels."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from transformers.masking_utils import create_bidirectional_mask

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "04-plm-indobert"))
from plm_qa import build_eval_features, collate, load_jsonl

REPO = "deepset/xlm-roberta-large-squad2"
REV = "dafe59921a75cdffc06ed3ad6e45c581b22b85cc"
BACK = 6
WIDTH = 1024
OUT = HERE / "out"
PATHS = {"train": ROOT / "data/raw/train.jsonl", "official_val": ROOT / "data/processed/official_val.jsonl",
         "test": ROOT.parent / "test.jsonl"}


def load():
    return AutoModelForQuestionAnswering.from_pretrained(
        REPO, revision=REV, local_files_only=True, use_safetensors=True, dtype=torch.float32).eval()


def splitter(model):
    layers = model.base_model.encoder.layer
    if len(layers) != 24 or model.config.hidden_size != WIDTH:
        raise ValueError("Unexpected architecture")
    head = Top(layers[-BACK:], model.qa_outputs, model.config)
    model.base_model.encoder.layer = layers[:-BACK]
    return model.base_model, head


class Top(torch.nn.Module):
    def __init__(self, layers, qa, config):
        super().__init__()
        self.layers, self.qa, self.config = layers, qa, config

    def forward(self, x, mask):
        att = create_bidirectional_mask(config=self.config, inputs_embeds=x, attention_mask=mask)
        for layer in self.layers:
            x = layer(x, att)
        return self.qa(x)


def prepare(split, tokenizer, limit=None):
    path = PATHS[split]
    rows = load_jsonl(path)[:limit]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated IDs")
    if not limit and len(rows) != {"train": 8042, "official_val": 2003, "test": 1935}[split]:
        raise ValueError("Unexpected split size")
    windows = build_eval_features(tokenizer, rows, 384, 128)
    lengths = np.array([len(f["input_ids"]) for f in windows])
    order = np.argsort(lengths, kind="stable")
    start = np.zeros(len(windows), dtype=np.int64)
    start[order[1:]] = lengths[order].cumsum()[:-1]
    fingerprint = sha256()
    for w in windows:
        fingerprint.update(np.asarray(w["input_ids"], dtype="<i4").tobytes())
    meta = dict(revision=REV, split=split, frozen=24-BACK, width=WIDTH, dtype="float16",
                rows=len(rows), windows=len(windows), tokens=int(lengths.sum()),
                file_sha256=sha256(path.read_bytes()).hexdigest(), token_sha256=fingerprint.hexdigest())
    return rows, windows, order, start, meta


def tokenizer():
    return AutoTokenizer.from_pretrained(REPO, revision=REV, use_fast=True, local_files_only=True)


@torch.no_grad()
def cache(args):
    tok = tokenizer()
    model = load()
    # Include unequal sequence lengths in the split equivalence check.
    example = build_eval_features(tok, load_jsonl(PATHS["train"])[:4], 384, 128)
    batch = collate(example, tok.pad_token_id)
    original = model(**batch)
    expected = torch.stack([original.start_logits, original.end_logits], dim=-1)
    bottom, top = splitter(model)
    top.eval()
    x = bottom(**batch).last_hidden_state
    direct = top(x, batch["attention_mask"])
    torch.testing.assert_close(direct, expected, atol=1e-5, rtol=1e-5)
    rounded = top(x.half().float(), batch["attention_mask"])
    max_diff = (rounded-expected).abs().max().item()
    print("Split equivalence OK, max absolute logit error after fp16 storage", max_diff, flush=True)
    if not max_diff < .05:
        raise ValueError("Excessive rounding error")
    del model, top, original, direct, expected, rounded, x
    bottom.eval().to(args.device)
    dest = OUT / "smoke" if args.limit else OUT
    dest.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        _, feats, order, offsets, info = prepare(split, tok, args.limit)
        path = dest / f"{split}.npy"
        meta = dest / f"{split}.json"
        if meta.exists():
            if info != json.loads(meta.read_text()) or not path.exists():
                raise ValueError("Stale cache")
            print("Already cached", split, flush=True)
            continue
        temp = dest / f"{split}.partial.npy"
        array = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(info["tokens"], WIDTH))
        before = time.monotonic()
        print(split, info, flush=True)
        for j in range(0, len(order), args.batch):
            indices = order[j:j+args.batch]
            batch = collate([feats[i] for i in indices], tok.pad_token_id)
            x = bottom(**{k: v.to(args.device) for k, v in batch.items()}).last_hidden_state
            data = x.half().cpu().numpy()
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite activations")
            for i, item in zip(indices, data, strict=True):
                n = len(feats[i]["input_ids"])
                array[offsets[i]:offsets[i]+n] = item[:n]
            if j % (args.batch * 80) == 0:
                print(split, j, len(order), round(time.monotonic()-before), "seconds", flush=True)
        array.flush()
        del array
        os.replace(temp, path)
        meta.write_text(json.dumps(info, indent=2) + "\n")
        print("Cached", split, len(order), "windows", round(time.monotonic()-before), "seconds", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", choices=list(PATHS), nargs="+", default=["train", "official_val"])
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int)
    torch.set_num_threads(2)
    cache(ap.parse_args())
