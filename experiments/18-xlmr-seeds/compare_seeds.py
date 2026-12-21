"""Compare fixed seed averages against logit averaging and an F1 verifier."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "16-cached-xlmr"))
from assess import groups_for, statistics, DATA, load_jsonl, load_preds, course
from evaluate import select
from extract import MODELS, ROOT, postprocess, write_preds
from fusion import build, rewards, fit, choose, answers

SEEDS = ("seed42", "seed13", "seed87")
BASE = HERE.parent / "14-xlmr-full/out/full/squad"


def align(rows, files):
    """Reject mismatched window order, offsets, token masks or incomplete archives."""
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")
    scores = {}
    for name, path in files.items():
        with np.load(path, allow_pickle=False) as archive:
            offsets, index, z = (archive[k] for k in ("offsets", "index", "logits"))
            if archive["ids"].tolist() != ids or archive["revision"].item() != MODELS["large"][1]:
                raise ValueError(f"Different revision or example order in {path}")
            if z.shape != (len(index), 384, 2) or offsets.shape != z.shape or (
                    set(index) != set(range(len(rows)))):
                raise ValueError(f"Invalid windows in {path}")
            mask = np.isfinite(z)
            if (np.isnan(z).any() or np.isposinf(z).any() or not mask[:, 0].all()
                    or not np.array_equal(mask[:, :, 0], mask[:, :, 1])
                    or (mask[:, 1:] & ~mask[:, :-1]).any() or ((offsets >= 0) & ~mask).any()):
                raise ValueError(f"Invalid logits in {path}")
            if not scores:
                ref = offsets, index, mask
            elif not all(np.array_equal(x, y) for x, y in zip(ref, (offsets, index, mask))):
                raise ValueError(f"Window alignment failure for {name}")
            scores[name] = z
    feats = [{"ex": int(i), "offsets": [(int(a), int(b)) if a >= 0 else None for a, b in off]}
             for i, off in zip(ref[1], ref[0])]
    return feats, scores


def check_decode(rows, feats, z, pred, original):
    # Different NumPy versions can order equal start/end logits differently.
    # Accept a different proposal only if the archived one also attains the maximum.
    if set(pred) != set(original):
        raise ValueError("Missing decoded IDs")
    ties = 0
    for ex, row in enumerate(rows):
        a, b = pred[row["id"]], original[row["id"]]
        if a["score"] != b["score"] or a["na_prob"] != b["na_prob"]:
            raise ValueError("Changed span score or null margin")
        start, t = b["start_char"], b["pred"]
        if (start, t) == (a["start_char"], a["pred"]):
            continue
        if not t or start < 0 or row["context"][start:start+len(t)] != t:
            raise ValueError("Archived span not grounded")
        tied = False
        for n, f in enumerate(feats):
            if f["ex"] != ex:
                continue
            offsets = f["offsets"]
            for j, pair in enumerate(offsets):
                if pair is None or pair[0] != start:
                    continue
                for k in range(j, min(j+30, len(offsets))):
                    if (offsets[k] and offsets[k][1] == start + len(t) and
                            float(z[n, j, 0] + z[n, k, 1]) == a["score"]):
                        tied = True
        if not tied:
            raise ValueError("Unexplained change in decoded answer")
        ties += 1
    return ties


def prepare(rows, split, keys):
    archives = {k: OUT / k / "archive" for k in keys}
    feats, scores = align(rows, {k: v / f"{split}.npz" for k, v in archives.items()})
    if len(keys) > 1:
        scores["mean"] = np.mean(list(scores.values()), axis=0)
    paths, views = {}, {}
    for key, z in scores.items():
        pred = postprocess(rows, feats, z[:, :, 0], z[:, :, 1])
        if key in archives:
            original = load_preds(archives[key] / f"preds_{split}.jsonl")
            ties = check_decode(rows, feats, z, pred, original)
            print(key, split, "equivalent ties", ties)
        texts, margins, raw = [], [], []
        for r in rows:
            p = pred[r["id"]]
            t, a = p["pred"], p["start_char"]
            if t and (a < 0 or r["context"][a:a+len(t)] != t):
                raise ValueError("Ungrounded prediction")
            texts.append(t if course.normalize_answer(t) else "")
            margins.append(p["na_prob"])
            raw.append(p["score"])
        if not np.isfinite([margins, raw]).all():
            raise ValueError("Nonfinite scores")
        views[key] = texts, np.asarray(margins), np.asarray(raw)
        paths[key] = OUT / f"{key}_{split}_raw.jsonl"
        write_preds(pred, rows, paths[key])
    return paths, views


def verify_data(rows, views):
    features = {k: (t, np.clip(m, -40, 40), np.clip(s, -40, 40))
                for k, (t, m, s) in views.items() if k in SEEDS}
    return build(rows, features, list(features))


def write_file(rows, pred, name):
    if len(pred) != len(rows) or any(pred[r["id"]] not in r["context"] for r in rows):
        raise ValueError("Invalid export")
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(dict(id=r["id"], pred=pred[r["id"]]), ensure_ascii=False) + "\n")


def evaluate(rows, keys):
    gold = course.read_reference(DATA / "official_val.jsonl")
    folds = list(GroupKFold(5).split(rows, groups=groups_for(rows)))
    paths, views = prepare(rows, "official_val", keys)
    results, preds = {}, {}
    for k in keys:
        directory = BASE if k == "seed42" else OUT / k
        cfg = json.loads((directory / "config.json").read_text())
        if (cfg["seed"], cfg["epochs"], cfg["average_from"], cfg["n_train_examples"],
                cfg["model_name"], cfg["revision"]) != (int(k[4:]), 10, 4, 8042, *MODELS["large"]):
            raise ValueError("Training protocol changed")
        paths[k+"_original"] = directory / "preds_average.jsonl"
    for k, path in paths.items():
        preds[k], results[k] = select(rows, gold, {k: path}, folds)
        if k.endswith("_original"):
            other = preds[k.removesuffix("_original")]
            results[k]["changed_oof"] = sum(preds[k][i] != other[i] for i in gold)
    if len(keys) > 1:
        spans, x = verify_data(rows, views)
        y = rewards(rows, spans)
        for name, start in (("verifier", 0), ("without_style", 2)):
            idx = np.zeros(len(rows), dtype=int)
            f = x[:, :, start:]
            for tr, hold in folds:
                idx[hold] = choose(fit(f[tr], y[tr], 0.1), f[hold], spans[hold])
            preds[name] = answers(rows, spans, idx)
            results[name] = dict(C=0.1, style=start == 0)
    for k, p in preds.items():
        stat = statistics(rows, gold, p, preds["seed42"])
        stat["vs_seed42"] = stat.pop("vs_13")
        results[k].update(stat)
        print(k, stat["released"], stat["vs_seed42"])
        write_file(rows, p, k+"_oof")
    name = "metrics.json" if len(keys) > 1 else "recheck.json"
    (HERE / name).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def export(rows, name):
    metrics = json.loads((HERE / ("recheck.json" if name == "seed42" else "metrics.json")).read_text())
    test = load_jsonl(ROOT.parent / "test.jsonl")
    if len(test) != 1935:
        raise ValueError("Unexpected test split")
    keys = [name] if name in SEEDS else SEEDS
    _, views = prepare(test, "test", keys)
    if name in ("verifier", "without_style"):
        _, val = prepare(rows, "official_val", keys)
        p, x = verify_data(rows, val)
        spans, z = verify_data(test, views)
        start = 0 if metrics[name]["style"] else 2
        model = fit(x[:, :, start:], rewards(rows, p), metrics[name]["C"])
        pred = answers(test, spans, choose(model, z[:, :, start:], spans))
    else:
        threshold = metrics[name]["refit"]["threshold"]
        t, m, _ = views[name]
        pred = {r["id"]: text if score <= threshold else ""
                for r, text, score in zip(test, t, m, strict=True)}
    write_file(test, pred, name+"_test")
    print(name, len(pred), "blank", sum(t == "" for t in pred.values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--recheck", action="store_true")
    mode.add_argument("--export", choices=[*SEEDS, "mean", "verifier", "without_style"])
    args = ap.parse_args()
    rows = load_jsonl(DATA / "official_val.jsonl")
    if args.export:
        export(rows, args.export)
    else:
        evaluate(rows, SEEDS[:1] if args.recheck else SEEDS)
