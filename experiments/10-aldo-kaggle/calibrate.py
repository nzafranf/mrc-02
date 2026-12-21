"""Compare abstention with the encoder margin alone and with question typography added."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.evaluate import load_jsonl
from mrc.make_submission import load_preds


def features(rows, path):
    raw = load_preds(path)
    if set(raw) != {r["id"] for r in rows} or len(rows) != len(raw):
        raise ValueError("Predictions and input IDs differ")
    matrix, spans = [], []
    for r in rows:
        p = raw[r["id"]]
        q = r["question"].strip()
        if p["pred"] not in r["context"]:
            raise ValueError("Span outside context")
        spans.append(p["pred"])
        matrix.append([p["na_prob"], q.endswith(" ?"), q[:1].islower()])
    return np.asarray(matrix, dtype=float), spans


def run(a):
    dev = load_jsonl(ROOT / "data/processed/dev.jsonl")
    x, _ = features(dev, a.run / "preds_dev.jsonl")
    rows = load_jsonl(a.split)
    if {r["id"] for r in dev}.intersection(r["id"] for r in rows):
        raise ValueError("Evaluation overlaps calibration data")
    z, spans = features(rows, a.pred)
    result = {}
    for name, width in [("margin", 1), ("typography", 3)]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(x[:, :width], [r["is_impossible"] for r in dev])
        probs = clf.predict_proba(z[:, :width])[:, 1]
        answers = {r["id"]: "" if prob > 0.5 else span for r, prob, span in zip(rows, probs, spans)}
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            with (a.out / f"{name}.jsonl").open("w") as handle:
                for i, answer in answers.items():
                    handle.write(json.dumps(dict(id=i, pred=answer), ensure_ascii=False) + "\n")
            continue
        from score import GOLD, VAL, compare, scorer
        if a.split.resolve() != VAL or set(answers) != set(GOLD):
            raise ValueError("Only official validation may be scored")
        res = dict(validation=scorer.score_rows(GOLD, answers), coefficients=clf[1].coef_[0].tolist(),
                   intercept=clf[1].intercept_[0], mean=clf[0].mean_.tolist(), scale=clf[0].scale_.tolist(),
                   empty=sum(not s for s in answers.values()))
        if name == "margin":
            baseline = answers
        else:
            res["vs_margin"] = compare(baseline, answers)
        result[name] = res
        print(name, res["validation"], res.get("vs_margin"))
    if result:
        dest = HERE / "runs" / a.encoder
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=["xlmr", "indobert"])
    parser.add_argument("--split", type=Path, default=ROOT / "data/processed/official_val.jsonl")
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--out", type=Path, help="Predict only. No scoring or access to validation labels.")
    args = parser.parse_args()
    args.run = (HERE / "out/xlmr" if args.encoder == "xlmr" else
                ROOT / "experiments/04-plm-indobert/kaggle/out/aldo-existing/runs/plm_indobert_full/seed13")
    args.pred = args.pred or args.run / "preds_official_val.jsonl"
    run(args)
