"""Match the archived XLM-R windows before decoding or averaging raw logits."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
E18 = HERE.parent / "18-xlmr-seeds"
sys.path.insert(0, str(E18))
from compare_seeds import (SEEDS, MODELS, DATA, align, check_decode, load_jsonl, load_preds,
                           postprocess, write_preds)


def checked_config(folder):
    c = json.loads((folder / "config.json").read_text())
    expected = dict(seed=42, model_name=MODELS["large"][0], revision=MODELS["large"][1],
                    n_train_examples=8042, n_train_windows=8223, epochs=10, average_from=4,
                    boundary_weight=0.5, lr=1.5e-5, batch_size=8, grad_accum=2, max_len=384,
                    doc_stride=128, max_answer_len=30, trainable_params=558842882)
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("Wrong experiment 24 protocol")


def decode(version, smoke=False):
    folder = OUT / version / "seed42"
    if not smoke:
        checked_config(folder)
    rows = load_jsonl(DATA / "official_val.jsonl")
    archives = {k:E18 / "out" / k / "archive" for k in SEEDS}
    archives["risk"] = archives["seed42"] if smoke else folder / "archive"
    feats, scores = align(rows, {k:p / "official_val.npz" for k,p in archives.items()})
    scores["three"] = np.mean([scores[k] for k in SEEDS], axis=0)
    scores["four"] = np.mean([scores[k] for k in (*SEEDS,"risk")], axis=0)
    target = OUT / ("smoke" if smoke else "decoded")
    target.mkdir(exist_ok=True)
    for k in ("seed42","risk","three","four"):
        z = scores[k]
        pred = postprocess(rows, feats, z[:,:,0], z[:,:,1])
        if k in archives:
            saved = load_preds(archives[k] / "preds_official_val.jsonl")
            print(k, "ties", check_decode(rows, feats, z, pred, saved))
        for r in rows:
            p = pred[r["id"]]
            if p["pred"] not in r["context"] or not np.isfinite([p["na_prob"],p["score"]]).all():
                raise ValueError("Invalid reader span")
        write_preds(pred, rows, target / f"{k}.jsonl")
        if k in ("seed42","three"):
            old = E18 / "out" / (("mean" if k == "three" else k) + "_official_val_raw.jsonl")
            if load_preds(old) != load_preds(target / f"{k}.jsonl"):
                raise ValueError("Reader baseline mismatch")
    if smoke and (target/"seed42.jsonl").read_bytes() != (target/"risk.jsonl").read_bytes():
        raise ValueError("Identity control changed")
    print("Aligned",len(feats),"windows on",len(rows),"validation questions")


if __name__=="__main__":
    decode(sys.argv[1], smoke=sys.argv[1]=="smoke")
