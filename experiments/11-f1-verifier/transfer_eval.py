"""Evaluate the same multilingual reader before and after Indonesian adaptation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT / "experiments/global"), str(HERE.parent / "04-plm-indobert")]
from mrc.evaluate import load_jsonl
from mrc.make_submission import decide, load_preds
import scoring_script as course
from verify_f1 import paired

MODEL = "deepset/xlm-roberta-base-squad2"
REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
DATA = ROOT / "data/processed"


def zero_shot(out, device, test=False):
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    from plm_qa import predict, write_preds
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL, revision=REVISION,
                                                         use_safetensors=True).to(device)
    cfg = argparse.Namespace(max_len=384, doc_stride=128, eval_batch_size=12, fp16=False,
                             n_best=20, max_answer_len=30)
    if test:
        rows = load_jsonl(ROOT.parent / "test.jsonl")
        preds = predict(model, tok, rows, cfg, torch.device(device))
        raw = ROOT / "experiments/global/submissions/official_test/aldo/raw"
        raw.mkdir(exist_ok=True, parents=True)
        write_preds(preds, rows, raw / "zero.jsonl")
        return
    for split in ["dev", "official_val"]:
        rows = load_jsonl(DATA / f"{split}.jsonl")
        preds = predict(model, tok, rows, cfg, torch.device(device))
        write_preds(preds, rows, out / f"preds_{split}.jsonl")
        print("Wrote", split, len(preds), flush=True)


def select_threshold(dev, predictions):
    # At each distinct null margin, turn on every tied candidate together.
    gold = course.read_reference(DATA / "dev.jsonl")
    if set(gold) != set(predictions):
        raise ValueError("Dev IDs differ")
    changes = {}
    total = 0.0
    for r in dev:
        i = r["id"]
        p = predictions[i]
        aliases = gold[i] or [""]
        blank = max(course.pair_scores("", g)[1] for g in aliases)
        span = max(course.pair_scores(p["pred"], g)[1] for g in aliases)
        total += blank
        changes.setdefault(p["na_prob"], []).append(span - blank)
    highest, threshold = total, min(changes) - 1
    for margin in sorted(changes):
        total += sum(changes[margin])
        if total > highest + 1e-10:
            highest, threshold = total, margin
    return threshold


def evaluate(out, mode):
    dev = load_jsonl(DATA / "dev.jsonl")
    threshold = select_threshold(dev, load_preds(out / "preds_dev.jsonl"))
    result = dict(model=MODEL, revision=REVISION, mode=mode, threshold=threshold)
    if mode != "zero":
        cfg = json.loads((out / "config.json").read_text())
        if cfg["n_train_examples"] != 6435 or cfg["dev_file"] != "data/processed/dev.jsonl":
            raise ValueError("Unexpected training protocol")
        result.update(model=cfg["model_name"], revision=cfg["revision"], config=cfg,
                      dev_selection=json.loads((out / "metrics_dev.json").read_text()))
    for split in ("dev", "official_val"):
        source = DATA / f"{split}.jsonl"
        rows = load_jsonl(source)
        preds = load_preds(out / f"preds_{split}.jsonl")
        gold = course.read_reference(source)
        if set(preds) != set(gold):
            raise ValueError(f"ID mismatch in {split}")
        chosen = dict(decide(rows, preds, threshold, literal=True))
        result[split] = course.score_rows(gold, chosen)
        if split == "official_val":
            reference = load_preds(HERE / "out/preds_official_val.jsonl")
            if set(reference) != set(gold):
                raise ValueError("Run verify_f1.py official_val before transfer evaluation")
            result["vs_indobert_f1"] = paired(rows, chosen, {i: p["pred"] for i, p in reference.items()})
    print(json.dumps(result, indent=2))
    (HERE / f"metrics_{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["zero", "transfer", "mmbert", "adapt"])
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--predict-zero", action="store_true")
    modes.add_argument("--predict-zero-test", action="store_true")
    a = parser.parse_args()
    folder = HERE / "out/zero" if a.mode == "zero" else HERE.parent / "10-aldo-kaggle/out" / a.mode
    if a.predict_zero or a.predict_zero_test:
        if a.mode != "zero":
            parser.error("The transfer predictions come from the Kaggle run")
        zero_shot(folder, a.device, test=a.predict_zero_test)
    if not a.predict_zero_test:
        evaluate(folder, a.mode)
