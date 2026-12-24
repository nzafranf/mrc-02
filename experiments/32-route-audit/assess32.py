"""Reconcile private held-out predictions with the local course scorer after a run."""

import argparse
import json
from hashlib import sha256

import numpy as np
import train32 as worker
from stage32 import HERE, OUT, N, course, edges, scored, targets

FIELDS = ("exact_match", "token_f1", "score")
PAIRS = (
    ("single_task", "baseline"),
    ("multi_stage", "single_task"),
    ("multi_stage", "baseline"),
    ("multi_task", "multi_stage"),
    ("multi_task", "baseline"),
    ("joint_free", "single_task"),
    ("stage_margin", "baseline"),
    ("joint_margin", "stage_margin"),
    ("joint_margin", "baseline"),
)


def load(folder):
    path = HERE / "build/data/choices32.npz"
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((OUT / (digest + ".json")).read_text())
    with np.load(path, allow_pickle=False) as package:
        data = {
            k: package[k]
            for k in ("fold", "report", "ptr", "anchor", "anchor_report", "target")
        }
    stored = json.loads((folder / "metrics32.json").read_text())
    assert stored["input_sha256"] == digest and stored["seeds"] == list(worker.SEEDS)
    assert stored["epochs"] == worker.EPOCHS
    parts = []
    for seed in worker.SEEDS:
        with np.load(folder / f"seed{seed}/scores32.npz", allow_pickle=False) as src:
            parts.append(src["scores"])
    pred = np.stack(parts, axis=1)
    assert pred.shape == (2, 3, 2, data["ptr"][-1]) and np.isfinite(pred).all()
    mask = np.repeat(data["report"], np.diff(data["ptr"]))
    assert (
        (pred <= 1).all() and (pred[0] >= 0).all() and (pred[1, :, :, mask] >= 0).all()
    )
    assert (pred[1, :, :, ~mask] == -1).all()
    assert stored["metrics"] == worker.metrics(data, pred)
    return data, manifest, pred, stored


def decode(records, split, data, ids, indices, run):
    result = {}
    for j, idx in zip(ids, indices, strict=True):
        a, b = data["ptr"][j : j + 2]
        m = records[j]
        r = split[j]
        assert r["id"] == m["id"] and a <= idx < b and b - a == len(m["options"])
        old = m["report" if run else "old"]
        pick = m["options"][idx - a]
        if N(pick) == N(old):
            pick = old
        assert pick in r["context"]
        result[r["id"]] = pick
    return result


def assess(folder):
    data, records, pred, stored = load(folder)
    split = edges.rows(edges.VAL)
    assert targets(split) == course.read_reference(edges.VAL)
    summary = {}
    for run, key in enumerate(("oof", "report")):
        ids, choices = worker.policies(data, pred, run)
        sample = [split[j] for j in ids]
        methods = {
            k: decode(records, split, data, ids, index, run)
            for k, index in choices.items()
        }
        metrics = stored["metrics"][key]["mean"]
        for arm, values in methods.items():
            s = course.score_rows(targets(sample), values)
            assert all(round(100 * s[name], 4) == metrics[arm][name] for name in FIELDS)
            if arm in ("multi_stage", "multi_task", "stage_margin", "joint_margin"):
                assert all(
                    bool(N(v)) == bool(N(methods["baseline"][i]))
                    for i, v in values.items()
                )
            print(key, arm, *(metrics[arm][n] for n in FIELDS), flush=True)
            with (folder / f"{arm}_{key}.jsonl").open("w") as f:
                for j in ids:
                    i = split[j]["id"]
                    row = {"id": i, "pred": values[i]}
                    if not run:
                        row["fold"] = int(data["fold"][j])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paired = {}
        for arm, ref in PAIRS:
            v = scored(sample, methods[ref], methods[arm])
            v["delta"] = {m: round(v[m] - metrics[ref][m], 4) for m in FIELDS}
            paired[arm + "_vs_" + ref] = v
        summary[key] = paired
    accepted = True
    for other in ("baseline", "multi_stage"):
        name = "multi_task_vs_" + other
        primary = summary["oof"][name]
        accepted &= (
            min(primary["delta"].values()) > 0 and primary["score_delta_ci95"][0] > 0
        )
        accepted &= min(summary["report"][name]["delta"].values()) >= 0
    summary["joint_passed"] = bool(accepted)
    (folder / "paired32.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("Joint gate passed", accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    assess(OUT / f"v{args.version}")
