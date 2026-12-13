"""Matched BiDAF variants, with raw dev candidates preserved for threshold selection."""
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path("experiments/03-nn-bidaf").resolve()))
from bidaf import batches, build_model, collate, featurize, load_jsonl, loss_fn, Vocab, write_preds
from mrc.evaluate import evaluate


def run_variant(folder, variant, vocab, train, dev, val, device, epochs=8):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(seed=42, emb=100, hidden=64, dropout=0.2, rnn="lstm", no_char=False,
               no_attention=False, max_ctx=400, retain_span=True, epochs=epochs, batch_size=32,
               lr=0.002, clip=5.0, typography=variant == "style", self_attention=variant == "attention")
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    model = build_model(cfg, vocab).to(device)
    cfg["n_params"] = sum(p.numel() for p in model.parameters())
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for fb in batches(train, cfg["batch_size"], rng):
            batch = {k: v.to(device) for k, v in collate(fb).items()}
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(*model(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(fb)
        temp = folder / "current.jsonl"
        write_preds(model, *dev, temp)
        metrics = evaluate("data/processed/dev.jsonl", temp, na_threshold=0.5)
        history.append(dict(epoch=epoch, loss=total / len(train), dev_f1=metrics["f1"]))
        print(variant, history[-1], flush=True)
        if metrics["f1"] > best:
            best, best_epoch = metrics["f1"], epoch
            temp.replace(folder / "preds_dev.jsonl")
            torch.save(dict(config=cfg, vocab=vocab.state(), model=model.state_dict()), folder / "model.pt")
        temp.unlink(missing_ok=True)
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True)["model"])
    metrics = evaluate("data/processed/dev.jsonl", folder / "preds_dev.jsonl", na_threshold=0.5, search=True)
    metrics["best_epoch"] = best_epoch
    if model.style is not None:
        metrics["null_weights"] = model.style.detach().cpu().tolist()
    (folder / "metrics_dev.json").write_text(json.dumps(metrics, indent=2))
    (folder / "history.json").write_text(json.dumps(history, indent=2))
    write_preds(model, *val, folder / "preds_official_val.jsonl")


def run_bidaf(output, device="cuda", epochs=8, limit=None):
    train = load_jsonl("data/processed/train.jsonl")[:limit]
    vocab = Vocab.build(train)
    features = [featurize(row, vocab) for row in train]
    features = [f for f in features if not f.lost]
    print("train", len(features), "lost", len(train) - len(features), flush=True)

    def split(name):
        rows = load_jsonl(f"data/processed/{name}.jsonl")
        return [featurize(row, vocab) for row in rows], rows

    dev, val = split("dev"), split("official_val")
    for variant in ("base", "style", "attention"):
        run_variant(output / variant, variant, vocab, features, dev, val, device, epochs)


if __name__ == "__main__":
    run_bidaf(out / "bidaf")
