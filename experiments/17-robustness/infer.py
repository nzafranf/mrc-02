"""Compare frozen and adapted QA heads on identical lower-layer states."""
import argparse
import copy
import gc
import sys

import numpy as np
import torch

from views import BASE, HERE, OUT, TEST, VAL, VIEWS, read

sys.path.insert(0, str(HERE.parent / "16-cached-xlmr"))
from encoder import load, splitter, tokenizer
from train import Cached
from plm_qa import build_eval_features, collate, postprocess, write_preds


def batches(view, rows, tok, bottom, args):
    if view in ("official_val", "test"):
        split = Cached(BASE, view, tok)
        if view == "official_val":
            split.compare_offsets()
        feats = [split.feats[i] for i in split.order]
        def stream():
            for j in range(0, len(feats), args.batch):
                yield split.batch(split.order[j:j+args.batch], args.device)
    else:
        feats = build_eval_features(tok, rows, 384, 128)
        feats.sort(key=lambda f: len(f["input_ids"]))
        def stream():
            for j in range(0, len(feats), args.batch):
                batch = collate(feats[j:j+args.batch], tok.pad_token_id)
                tensors = {k: v.to(args.device) for k, v in batch.items()}
                x = bottom(**tensors).last_hidden_state
                yield x.half().float(), tensors["attention_mask"].bool()
    return feats, stream()


@torch.inference_mode()
def run(args):
    tok = tokenizer()
    bottom, frozen = splitter(load())
    tuned = copy.deepcopy(frozen)
    tuned.load_state_dict(torch.load(BASE / "average.pt", map_location="cpu", weights_only=True))
    if any(view in VIEWS[1:] for view in args.views):
        bottom.eval().to(args.device)
    else:
        del bottom
        bottom = None
    frozen.eval().to(args.device)
    tuned.eval().to(args.device)
    gc.collect()
    for view in args.views:
        path = {"test": TEST, "official_val": VAL}.get(view, OUT / f"{view}.jsonl")
        rows = read(path)
        feats, stream = batches(view, rows, tok, bottom, args)
        z = np.full((2, len(feats), 384, 2), -np.inf, dtype=np.float32)
        pos = 0
        for x, mask in stream:
            for k, top in enumerate((frozen, tuned)):
                item = top(x, mask).float().cpu().numpy()
                if not np.isfinite(item).all():
                    raise ValueError("Nonfinite logits")
                for j, scores in enumerate(item):
                    n = len(feats[pos+j]["input_ids"])
                    z[k, pos+j, :n] = scores[:n]
            if pos % (args.batch*80) == 0:
                print(view, pos, len(feats), flush=True)
            pos += len(x)
        if pos != len(feats):
            raise ValueError("Missing windows")
        for key, logits in (("frozen", z[0]), ("adapted", z[1]), ("mixture", .25*z[0]+.75*z[1])):
            pred = postprocess(rows, feats, logits[:, :, 0], logits[:, :, 1])
            folder = OUT / key
            folder.mkdir(exist_ok=True, parents=True)
            write_preds(pred, rows, folder / f"preds_{view}.jsonl")
        print("Completed", view, len(rows), "examples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+", choices=VIEWS + ["test"], default=VIEWS)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    torch.set_num_threads(2)
    run(parser.parse_args())
