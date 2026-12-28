"""36: component ablations of the submitted 18_route system on the released test gold (Addendum 2).

  python experiments/36-test-analysis-route18/ablate.py [--n-boot 10000]
Rebuilds 18_route from its saved parts (per-seed reader predictions, Gemma outputs for both segments, the 17 trim
rules, the 18 chooser fit on val_tune), asserts the rebuild equals the submitted file, then changes one part at a time.
No API calls and no training on test: every variant uses a configuration that existed before the leaderboard closed,
and anything fit (thresholds, chooser) is fit on validation splits exactly as in the original stages. The gold is used
only to score. The oracle row uses the gold and is an upper bound, not a system. Writes analysis/ablations.md.
"""
import argparse
import csv
import json
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "data/raw"))
from scoring_script import pair_scores  # noqa: E402


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


T18 = load_module(EXP / "18-idk-route-trimmed-llm/run.py", "\nap = argparse", "run18")
T17, B = T18.T17, T18.B
SEL17 = T18.SEL17
SEL18 = json.load(open(EXP / "18-idk-route-trimmed-llm/work/selected.json"))
jl = B.jl


def score(pred, aliases):
    s = [pair_scores(pred, a) for a in (aliases or [""])]
    return (max(x[0] for x in s) + max(x[1] for x in s)) / 2, max(x[0] for x in s), max(x[1] for x in s)


@lru_cache(None)
def thresholds(seeds, per_segment=True):
    t = {}
    for name, split in (("idk", "val_tune"), ("new", "shift_dev_tune" if per_segment else "val_tune")):
        t[name] = B.best_threshold(jl(ROOT / f"data/processed/{split}.jsonl"),
                                   B.ensemble([B.load(split, k) for k in seeds]))[0]
    return t


SEG = B.segmenter()


@lru_cache(None)
def test_ens(seeds):
    return B.ensemble([B.load("official_test", k) for k in seeds], keep=20)


def pipeline(seeds=(13, 42, 87), per_segment=True, new_mode="gemma", idk_mode="chooser", ground=True,
             fallback=True, tau=SEL17["tau"], rules=tuple(SEL17["rules"]), gold_by=None, reader_only=False):
    """Answers for every test question. new_mode: gemma|reader. idk_mode: chooser|reader|gemma|oracle."""
    seeds = tuple(seeds)
    seg = SEG
    thr = thresholds(seeds, per_segment)
    e = test_ens(seeds)
    test = jl(ROOT / "data/processed/official_test.jsonl")
    L12 = {r["id"]: r for r in jl(EXP / "12-llm-router-new-segment/work/llm_official_test.jsonl")}
    L18 = {r["id"]: r for r in jl(EXP / "18-idk-route-trimmed-llm/work/llm_official_test_idk.jsonl")}

    def gem(rec):
        if rec is None:
            return None
        if ground:
            return rec["answer"]
        return None if rec.get("raw") is None else " ".join(rec["raw"].split())

    def trim(a, i, qt):
        return T17.system(a, e[i], qt, tau, list(rules)) if a else a

    pick = {}
    if idk_mode == "chooser" and not reader_only:
        # the 18 chooser, refit on val_tune with this configuration's reader, exactly as stage 18 does
        old_ens = B.ens
        B.ens = lambda split: B.ensemble([B.load(split, k) for k in seeds], keep=20)
        try:
            tune = T18.build("val_tune", seg, thr, B.llm_answers("val_tune"))
            rows = T18.build("official_test", seg, thr, {i: gem(L18.get(i)) for i in L18})
            pick = T18.choose_A(rows, T18.fit_A(tune))
        finally:
            B.ens = old_ens
    out = {}
    for x in test:
        i, sg, qt = x["id"], seg(x["context"]), T18.Q.qtype(x["question"])
        r = B.r0(e[i], sg, thr)
        if reader_only:
            out[i] = r
            continue
        if sg == "new":
            g = gem(L12.get(i)) if new_mode == "gemma" else None
            out[i] = trim(g, i, qt) if g is not None else (r if fallback or new_mode == "reader" else "")
        else:
            a = gem(L18.get(i))
            g = trim(r if a is None else a, i, qt)
            if idk_mode == "reader":
                out[i] = r
            elif idk_mode == "gemma":
                out[i] = g
            elif idk_mode == "oracle":
                al = gold_by[i]
                out[i] = g if score(g, al)[0] > score(r, al)[0] else r
            else:
                out[i] = g if pick[i] else r
    return out


def boot(ctx, a, b, n_boot, rng):
    grp = {}
    for c, x, y in zip(ctx, a, b):
        grp.setdefault(c, []).append(100 * (x - y))
    sums = np.array([sum(v) for v in grp.values()]); sizes = np.array([len(v) for v in grp.values()])
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return sums.sum() / sizes.sum(), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    gold = jl(ROOT / "data/test/test_gold.jsonl")
    gold_by = {g["id"]: [x["text"] for x in g["answers"]] for g in gold}
    seg = B.segmenter()
    sg = {g["id"]: seg(g["context"]) for g in gold}
    ctx = [g["context"] for g in gold]

    full = pipeline()
    with open(EXP / "global/submissions/official_test/18_route/submission.csv", encoding="utf-8-sig", newline="") as f:
        sub = {r["id"]: r["answer"] for r in csv.DictReader(f)}
    bad = [i for i in full if " ".join(full[i].split()) != sub[i]]
    assert not bad, f"rebuild differs from the submitted 18_route on {len(bad)} questions"
    print("rebuild of 18_route equals the submitted file")

    V = [("full", "18_route as submitted", full)]
    add = lambda k, d, **kw: V.append((k, d, pipeline(**kw)))  # noqa: E731
    add("A1", "Pembaca: seed 13 saja (pipeline penuh, ambang dan pemilih di-fit ulang di val)", seeds=(13,))
    add("A2", "Pembaca: seed 42 saja", seeds=(42,))
    add("A3", "Pembaca: seed 87 saja", seeds=(87,))
    add("A4", "Satu ambang (val_tune) untuk kedua segmen", per_segment=False)
    add("B1", "Tanpa Gemma di passage mahasiswa (pembaca)", new_mode="reader")
    add("B2", "Tanpa grounding: jawaban mentah Gemma", ground=False)
    add("B3", "Tanpa fallback pembaca bila grounding gagal (jawab kosong)", fallback=False)
    add("C1", "IDK-MRC: selalu pembaca (tanpa pemilih)", idk_mode="reader")
    add("C2", "IDK-MRC: selalu Gemma (tanpa pemilih)", idk_mode="gemma")
    add("C3", "IDK-MRC: pemilih oracle (batas atas, memakai gold)", idk_mode="oracle", gold_by=gold_by)
    add("D1", "Tanpa trim sama sekali", tau=None, rules=())
    add("D2", "Trim tanpa containment (tau)", tau=None)
    for rl in SEL17["rules"]:
        add(f"D-{rl}", f"Trim tanpa aturan '{rl}'", rules=tuple(x for x in SEL17["rules"] if x != rl))
    add("D3", "Trim + aturan 'list' (ditolak di val)", rules=tuple(SEL17["rules"]) + ("list",))
    for s in (13, 42, 87):
        V.append((f"R{s}", f"Pembaca saja, seed {s}, ambang per segmen", pipeline(seeds=(s,), reader_only=True)))
    V.append(("R3", "Pembaca saja, ensemble 3 seed, ambang per segmen (= 11_ens_seg)", pipeline(reader_only=True)))
    V.append(("R3g", "Pembaca saja, ensemble 3 seed, satu ambang", pipeline(reader_only=True, per_segment=False)))

    rng = np.random.default_rng(0)
    S = {k: [score(p[g["id"]], gold_by[g["id"]]) for g in gold] for k, _, p in V}
    base = [s[0] for s in S["full"]]
    L = ["# 36 ablations: components of 18_route on the test gold (written by ablate.py)", "",
         f"{len(gold)} questions; Δ = variant − 18_route in points, 95% CI from {a.n_boot} passage-clustered "
         "paired resamples. Configurations fit on validation exactly as in the original stages; gold used only to "
         "score (C3 is an oracle bound).", "",
         "| id | variant | EM | F1 | score | IDK-MRC | mahasiswa | Δ [95% CI] | changed |", "|---|---|---|---|---|---|---|---|---|"]
    for k, d, p in V:
        s = S[k]
        tot = [x[0] for x in s]
        idk = np.mean([x[0] for x, g in zip(s, gold) if sg[g["id"]] == "idk"])
        new = np.mean([x[0] for x, g in zip(s, gold) if sg[g["id"]] == "new"])
        ch = sum(" ".join(p[g["id"]].split()) != " ".join(full[g["id"]].split()) for g in gold)
        if k == "full":
            dd = "–"
        else:
            m, lo, hi = boot(ctx, tot, base, a.n_boot, rng)
            dd = f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        L.append(f"| {k} | {d} | {100 * np.mean([x[1] for x in s]):.2f} | {100 * np.mean([x[2] for x in s]):.2f} | "
                 f"{100 * np.mean(tot):.2f} | {100 * idk:.2f} | {100 * new:.2f} | {dd} | {ch} |")
    (HERE / "analysis/ablations.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/ablations.md")


if __name__ == "__main__":
    main()
