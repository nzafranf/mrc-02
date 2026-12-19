"""19: evaluate the span refiner against 17's trim S (PREREG.md) and build the test file. CPU only, no API calls.

  python experiments/19-span-refiner/run.py evaluate [--n-boot 10000]
  python experiments/19-span-refiner/run.py test-file
Inputs: refiner predictions pulled from Kaggle into kaggle/out/ (preds_<split>_refine.jsonl, top 20 spans in the
marked passage), the marked inputs in kaggle/data/ (region offsets), Gemma answers from 12, 17's S.
"""
import argparse
import glob
import json
import math
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


T17 = load_module(EXP / "17-answer-trim-student-convention/run.py", "\nap = argparse", "run17")
B, Q = T17.B, T17.Q
ROOT, WORK = B.ROOT, HERE / "work"
SEL17 = json.load(open(EXP / "17-answer-trim-student-convention/work/selected.json"))
THETAS = [0.0, 0.3, 0.5, 0.7, 0.9]


def refiner(split):
    """{id: (span text, probability)} for the best top-20 span inside the marked region."""
    f = glob.glob(str(HERE / f"kaggle/out/**/preds_{split}_refine.jsonl"), recursive=True)
    assert len(f) == 1, f"refiner predictions for {split}: {f}"
    region = {r["id"]: r["region"] for r in B.jl(HERE / f"kaggle/data/{split}_refine.jsonl")}
    out = {}
    for p in B.jl(f[0]):
        s0, e0 = region[p["id"]]
        logits = [p["null"]] + [c["score"] for c in p["nbest"]]
        mx = max(logits)
        z = sum(math.exp(x - mx) for x in logits)
        inside = [c for c in p["nbest"] if c["start"] >= s0 and c["end"] <= e0 and c["text"].strip(" «»")]
        if inside:
            c = max(inside, key=lambda c: c["score"])
            out[p["id"]] = (c["text"].strip(" «»"), math.exp(c["score"] - mx) / z)
    return out


def rows_for(split, seg):
    rows = T17.rows_for(split, seg)
    ref = refiner(split)
    for r in rows:
        r["S"] = T17.system(r["ans"], r["e"], r["qt"], SEL17["tau"], SEL17["rules"])
        r["c_fires"] = T17.contain(r["ans"], r["e"], SEL17["tau"]) != r["ans"]
        r["ref"] = ref.get(r["id"])
    return rows


def R(r, theta, rules=()):
    if r["ref"] is None or r["ref"][1] < theta:
        return r["S"]
    a = r["ref"][0]
    for rn in rules:
        a = T17.rule(a, rn, r["qt"])
    return a


def cmd_evaluate(a):
    seg = B.segmenter()
    tune = rows_for("val_tune", seg)
    base_t = T17.evals(tune, lambda r: r["S"])
    th_sc = {t: np.mean([v[2] for v in T17.evals(tune, lambda r, t=t: R(r, t)).values()]) for t in THETAS}
    theta = max(THETAS, key=lambda t: (th_sc[t], t))
    rng = np.random.default_rng(0)
    L = ["# 19 results (written by run.py evaluate)", "",
         f"Population: questions with a non-empty Gemma answer. Score / EM / F1. {a.n_boot} passage-clustered resamples.",
         "", f"val_tune: S {100 * np.mean([v[2] for v in base_t.values()]):.2f}; R(θ): " +
         ", ".join(f"{t}: {100 * v:.2f}" for t, v in th_sc.items()) + f" → **θ = {theta}**", ""]
    res = {}
    for split in ("val_report", "shift_dev_tune", "shift_dev_report"):
        rows = rows_for(split, seg)
        S, Rs = T17.evals(rows, lambda r: r["S"]), T17.evals(rows, lambda r: R(r, theta))
        raw = T17.evals(rows, lambda r: r["ans"])
        Rr = T17.evals(rows, lambda r: R(r, theta, SEL17["rules"]))
        parts = {"all": rows, "idk": [r for r in rows if r["seg"] == "idk"], "new": [r for r in rows if r["seg"] == "new"],
                 "C does not fire": [r for r in rows if not r["c_fires"]]}
        L += [f"## {split}", "", "| part | n | raw Gemma | S (#4) | R(θ) | R − S [95% CI] | p | changed | wins / losses | R(θ)+rules |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name, pr in parts.items():
            if not pr:
                continue
            d = T17.boot(pr, Rs, S, a.n_boot, rng)
            ch, w, l, _ = T17.wl(pr, Rs, S)
            f3 = lambda s: "{:.2f} / {:.2f} / {:.2f}".format(*T17.mean3(pr, s))
            L.append(f"| {name} | {len(pr)} | {f3(raw)} | {f3(S)} | {f3(Rs)} | {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] | "
                     f"{d[3]:.4f} | {ch} | {w} / {l} | {T17.mean3(pr, Rr)[0]:.2f} |")
            res[(split, name)] = d
        if split == "val_report":
            ex = [(r["ans"], S[r["id"]][3], Rs[r["id"]][3], r["g"]["answers"][0]["text"] if r["g"].get("answers") else "")
                  for r in rows if Rs[r["id"]][3] != S[r["id"]][3]][:15]
            L += ["", "Examples (raw → S → R | gold):", ""] + [f"- {x!r} → {y!r} → **{z!r}** | {g!r}" for x, y, z, g in ex]
        L.append("")
    g1, g2, g3 = res[("val_report", "idk")], res[("val_report", "new")], res[("val_report", "C does not fire")]
    submit = bool(g1[1] > 0 and g2[0] >= 0 and g3[0] > 0)
    L += ["## Expectations (PREREG.md)", "",
          f"- G1 (R beats S on val_report IDK-MRC, CI above 0): {'held' if g1[1] > 0 else 'failed'} "
          f"({g1[0]:+.2f} [{g1[1]:.2f}, {g1[2]:.2f}], p {g1[3]:.4f}).",
          f"- G2 (val_report new segment, point estimate ≥ 0): {'held' if g2[0] >= 0 else 'failed'} "
          f"({g2[0]:+.2f} [{g2[1]:.2f}, {g2[2]:.2f}]).",
          f"- G3 (where C does not fire, point estimate > 0): {'held' if g3[0] > 0 else 'failed'} "
          f"({g3[0]:+.2f} [{g3[1]:.2f}, {g3[2]:.2f}]).",
          f"- Submission rule: {'build #5 = #4 with R on new-segment Gemma answers' if submit else 'no submission'}.", ""]
    WORK.mkdir(exist_ok=True)
    json.dump({"submit": submit, "theta": theta}, open(WORK / "selected.json", "w"), indent=1)
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def cmd_test_file(a):
    sel = json.load(open(WORK / "selected.json"))
    if not sel["submit"]:
        raise SystemExit("the submission rule did not pass (work/selected.json)")
    seg = B.segmenter()
    gold = B.jl(ROOT / "data/processed/official_test.jsonl")
    llm = {r["id"]: r["answer"] for r in B.jl(EXP / "12-llm-router-new-segment/work/llm_official_test.jsonl")}
    base = {r["id"]: r["pred"] for r in B.jl(EXP / "18-idk-route-trimmed-llm/runs/A/preds_official_test.jsonl")}
    ref, e = refiner("official_test"), B.ens("official_test")
    out = HERE / "runs/R"
    out.mkdir(parents=True, exist_ok=True)
    changed = 0
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            p = base[g["id"]]
            raw = llm.get(g["id"])
            if seg(g["context"]) == "new" and raw:
                qt = Q.qtype(g["question"])
                assert p == T17.system(raw, e[g["id"]], qt, SEL17["tau"], SEL17["rules"]), g["id"]
                rf = ref.get(g["id"])
                if rf and rf[1] >= sel["theta"] and rf[0] != p:
                    p, changed = rf[0], changed + 1
            f.write(json.dumps({"id": g["id"], "pred": p}, ensure_ascii=False) + "\n")
    print(f"wrote {out}; changed vs #4 {changed}; bound 100*sqrt(k)/1935 = {100 * math.sqrt(changed) / 1935:.2f}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
sub.add_parser("test-file")
a = ap.parse_args()
{"evaluate": cmd_evaluate, "test-file": cmd_test_file}[a.cmd](a)
