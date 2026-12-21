"""Fine-tune the upper six XLM-R blocks and span head, without backprop through the frozen encoder."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from encoder import BACK, HERE, OUT, REV, WIDTH, load, prepare, splitter, tokenizer
from plm_qa import build_train_features, postprocess, write_preds

SEED = 42
EPOCHS = 5
AVG_START = 2
BATCH = 16


class Cached:
    def __init__(self, folder, split, tok, limit=None):
        self.rows, self.feats, self.order, self.offset, self.info = prepare(split, tok, limit)
        if self.info != json.loads((folder / f"{split}.json").read_text()):
            raise ValueError(f"{split} feature fingerprint changed")
        self.x = np.load(folder / f"{split}.npy", mmap_mode="r", allow_pickle=False)
        if self.x.shape != (self.info["tokens"], WIDTH) or self.x.dtype != np.float16:
            raise ValueError("Invalid representation shape")
        self.lengths = np.array([len(f["input_ids"]) for f in self.feats])
        self.labels = None
        if split == "train":
            feats = build_train_features(tok, self.rows, 384, 128)
            if any(f["input_ids"] != t["input_ids"] for f, t in zip(self.feats, feats, strict=True)):
                raise ValueError("Window order mismatch")
            self.labels = np.array([(f["start_positions"], f["end_positions"]) for f in feats])
            if any(not 0 <= a <= b < n for (a, b), n in zip(self.labels, self.lengths, strict=True)):
                raise ValueError("Invalid training boundary")
            print("Non-null windows", int((self.labels[:, 0] != 0).sum()), flush=True)

    def batch(self, indices, device):
        lengths = self.lengths[indices]
        # Limit the number of distinct shapes compiled by MPS.
        size = 32 * math.ceil(lengths.max() / 32)
        x = np.zeros((len(indices), size, WIDTH), dtype=np.float16)
        for j, (idx, ln) in enumerate(zip(indices, lengths, strict=True)):
            x[j, :ln] = self.x[self.offset[idx]:self.offset[idx] + ln]
        mask = np.arange(size)[None, :] < lengths[:, None]
        return torch.from_numpy(x).to(device=device, dtype=torch.float32), torch.from_numpy(mask).to(device)

    def compare_offsets(self):
        path = HERE.parent / "10-aldo-kaggle/out/large/official_val.npz"
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["revision"]) != REV or archive["ids"].tolist() != [r["id"] for r in self.rows]:
                raise ValueError("Wrong validation archive")
            offsets, indices = archive["offsets"], archive["index"]
        if len(self.order) != len(indices):
            raise ValueError("Different number of windows")
        for j, idx in enumerate(self.order):
            f = self.feats[idx]
            expected = np.array([pair or (-1, -1) for pair in f["offsets"]])
            if indices[j] != f["ex"] or not np.array_equal(offsets[j, :len(expected)], expected):
                raise ValueError("Tokenization differs from the Kaggle reference")
        print("Matched all validation window offsets", len(indices), flush=True)


@torch.no_grad()
def infer(top, split, args, dest):
    top.eval()
    starts, ends = [None]*len(split.feats), [None]*len(split.feats)
    for pos in range(0, len(split.order), args.microbatch):
        ids = split.order[pos:pos+args.microbatch]
        x, mask = split.batch(ids, args.device)
        scores = top(x, mask).float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite inference logits")
        for i, pair in zip(ids, scores, strict=True):
            n = split.lengths[i]
            starts[i], ends[i] = pair[:n, 0], pair[:n, 1]
    pred = postprocess(split.rows, split.feats, starts, ends)
    write_preds(pred, split.rows, dest)
    return pred


def save(state, path):
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    os.replace(temp, path)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    ap.add_argument("--microbatch", type=int, choices=[2, 4, 8, 16], default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--predict", help="Inference only from a saved state, e.g. average or epoch3",
                    choices=["average"] + [f"epoch{i}" for i in range(1, EPOCHS+1)])
    ap.add_argument("--split", choices=["official_val", "test"], default="official_val")
    args = ap.parse_args()
    if args.split == "test" and (args.smoke or not args.predict):
        ap.error("Test data is only for inference with a fixed saved model")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    dest = OUT / "smoke" if args.smoke else OUT
    limit = 32 if args.smoke else None
    epochs, first = (2, 1) if args.smoke else (EPOCHS, AVG_START)
    tok = tokenizer()
    val = Cached(dest, args.split, tok, limit)
    if not limit and args.split == "official_val":
        val.compare_offsets()
    top = splitter(load())[1]
    gc.collect()
    if args.predict:
        top.load_state_dict(torch.load(dest / f"{args.predict}.pt", map_location="cpu", weights_only=True))
        top.to(args.device)
        infer(top, val, args, dest / f"preds_{args.predict}_{args.split}.jsonl")
        return
    train = Cached(dest, "train", tok, limit)
    if {r["id"] for r in train.rows} & {r["id"] for r in val.rows}:
        raise ValueError("Question IDs overlap")
    if {r["context"] for r in train.rows} & {r["context"] for r in val.rows}:
        raise ValueError("Passages overlap")
    cfg = dict(seed=SEED, epochs=epochs, average_from=first, lr=1.5e-5, batch=BATCH,
               microbatch=args.microbatch, device=args.device, revision=REV, top_blocks=BACK,
               parameters=sum(p.numel() for p in top.parameters()), train=train.info, validation=val.info)
    path = dest / "config.json"
    if path.exists() and json.loads(path.read_text()) != cfg and not args.smoke:
        raise ValueError("Protocol changed")
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    checkpoint = dest / "resume.pt"
    if checkpoint.exists() and not args.resume and not args.smoke:
        raise ValueError("Run already started. Use --resume")
    top.to(args.device)
    groups = [dict(params=[p for n, p in top.named_parameters() if n.endswith(("bias", "LayerNorm.weight")) == b],
                   weight_decay=0. if b else 0.01) for b in (True, False)]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], foreach=False)
    steps = math.ceil(len(train.feats)/BATCH)
    total = steps * epochs
    warmup = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/warmup, (total-i)/(total-warmup)))
    begin = 1
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        top.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["schedule"])
        begin = state["epoch"] + 1
        del state
    print("Training", cfg["parameters"], "parameters", steps, "steps/epoch", flush=True)
    started = time.monotonic()
    for epoch in range(begin, epochs+1):
        top.train()
        torch.manual_seed(SEED+epoch)
        rng = np.random.default_rng(SEED+epoch)
        order = rng.permutation(len(train.feats))
        order = order[np.argsort(train.lengths[order], kind="stable")]
        chunks = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
        random.Random(SEED+epoch).shuffle(chunks)
        losses = []
        for step, indices in enumerate(chunks, 1):
            opt.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=args.device)
            for j in range(0, len(indices), args.microbatch):
                ids = indices[j:j+args.microbatch]
                x, mask = train.batch(ids, args.device)
                y = torch.from_numpy(train.labels[ids]).to(args.device)
                logits = top(x, mask).masked_fill(~mask.unsqueeze(-1), -1e4)
                loss = F.cross_entropy(logits, y, reduction="sum") / (2 * len(indices))
                loss.backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(top.parameters(), 1.)
            if not torch.isfinite(norm).item():
                raise ValueError("Nonfinite gradient")
            opt.step()
            sched.step()
            losses.append(loss_sum.item())
            if step == 1 or step % 50 == 0 or step == steps:
                print("Epoch", epoch, "step", step, "loss", round(np.mean(losses), 4),
                      "elapsed", round(time.monotonic()-started), flush=True)
        sync(args.device)
        weights = {k: v.detach().cpu() for k, v in top.state_dict().items()}
        save(weights, dest / f"epoch{epoch}.pt")
        infer(top, val, args, dest / f"preds_epoch{epoch}.jsonl")
        save(dict(epoch=epoch, weights=weights, optimizer=opt.state_dict(), schedule=sched.state_dict()), checkpoint)
        del weights
    del opt, sched
    mean = torch.load(dest / f"epoch{first}.pt", map_location="cpu", weights_only=True)
    for epoch in range(first+1, epochs+1):
        state = torch.load(dest / f"epoch{epoch}.pt", map_location="cpu", weights_only=True)
        for k in mean:
            mean[k].lerp_(state[k], 1.0 / (epoch-first+1))
        del state
    save(mean, dest / "average.pt")
    top.load_state_dict(mean)
    infer(top, val, args, dest / "preds_average.jsonl")
    print("Complete", args.device, "elapsed", round(time.monotonic()-started), flush=True)


if __name__ == "__main__":
    main()
