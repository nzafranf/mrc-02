"""15 step 3: which span features matter, and how significant are the adjustments (exploratory, tune halves only).

  python experiments/15-analysis-span-typology/features.py [--n-boot 1000]
Needs work/tags_val_tune.jsonl and work/tags_shift_dev_tune.jsonl (tag.py). Writes analysis/features.md.

A. Candidate features on the reader's top 20 (val_tune, IDK-MRC questions), from the reader, the NER tags, the POS
   tags and the surface. A conditional logit (softmax over each question's candidates) estimates each feature's
   effect on "this candidate is the exact gold span"; 95% CIs and p from a passage-clustered bootstrap.
B. Practical effect: 5-fold passage-grouped cross-validation of the reranker on val_tune; it only re-picks the span
   when the reader answers (abstentions unchanged). Paired passage-clustered bootstrap against the reader.
C. Typology: reader vs Gemma by question type on the same IDK-MRC questions, with bootstrap CIs.
D. Router (12) answers on new-segment questions: POS of the first and last token, correct vs too-long answers, and
   the effect of trimming a leading function word, with a bootstrap CI.
"""
import argparse
import hashlib
import json
import math
import re
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
R13 = HERE.parent / "13-llm-idk-route-boundary" / "run.py"
M = types.ModuleType("run13")
M.__file__ = str(R13)
exec(compile(R13.read_text(encoding="utf-8").split("\nap = argparse")[0], str(R13), "exec"), M.__dict__)
ROOT = M.ROOT
E15 = types.ModuleType("errors15")
E15.__file__ = str(HERE / "errors.py")
exec(compile((HERE / "errors.py").read_text(encoding="utf-8").split("\ndef main")[0], "errors.py", "exec"), E15.__dict__)
qtype, scores = E15.qtype, E15.scores

EXPECT = {"who": {"PER", "ORG", "NOR"}, "where": {"LOC", "GPE", "FAC", "REG"}, "when": {"DAT", "TIM"},
          "num": {"CRD", "QTY", "MON", "PRC", "ORD"}}
FUNC = {"PPO", "CCN", "CSN", "ART", "PRR", "PAR", "NEG"}
FEATS = ["logp", "rank1", "loglen", "ent_exact", "ent_cut", "type_match", "first_func", "last_func", "inner_punct",
         "clause_end", "q_overlap"]
GROUPS = {"reader": ["logp", "rank1"], "surface": ["loglen", "inner_punct", "clause_end", "q_overlap"],
          "NER": ["ent_exact", "ent_cut", "type_match"], "POS": ["first_func", "last_func"]}


def key(c):
    return hashlib.md5(c.encode("utf-8")).hexdigest()


def tags(split):
    return {r["key"]: r for r in M.jl(HERE / f"work/tags_{split}.jsonl")}


def words_in(pos, s, e):
    return [w for w in pos if w[0] >= s and w[1] <= e and w[1] > w[0]]


def cand_feats(c, ctx, tg, qt, qwords, rank):
    s, e = c["start"], c["end"]
    ents = tg["ents"]
    exact = any(abs(a - s) <= 1 and abs(b - e) <= 1 for a, b, _ in ents)
    cut = any((a < s < b) or (a < e < b) for a, b, _ in ents)
    inside = [lab for a, b, lab in ents if a >= s - 1 and b <= e + 1]
    tmatch = qt in EXPECT and any(lab in EXPECT[qt] for lab in inside)
    ws = words_in(tg["pos"], s, e)
    alnum = [w for w in ws if any(ch.isalnum() for ch in ctx[w[0]:w[1]])]
    first = alnum[0][2] if alnum else ""
    last = alnum[-1][2] if alnum else ""
    text = ctx[s:e]
    nxt = ctx[e:].lstrip()[:1]
    toks = [t.lower() for t in re.findall(r"\w+", text)]
    return {"logp": math.log(max(c["p"], 1e-9)), "rank1": float(rank == 0), "loglen": math.log(1 + len(toks)),
            "ent_exact": float(exact), "ent_cut": float(cut), "type_match": float(tmatch),
            "first_func": float(first in FUNC), "last_func": float(last in FUNC),
            "inner_punct": float(bool(re.search(r"[,;.]\s", text.rstrip(".,;")))),
            "clause_end": float(nxt == "" or nxt in ",.;:)"),
            "q_overlap": sum(t in qwords for t in toks) / max(len(toks), 1)}


def dataset(gold, e, tg, thr, seg):
    qs = []
    for g in gold:
        if seg(g["context"]) != "idk":
            continue
        ctx = g["context"]
        qw = set(re.findall(r"\w+", g["question"].lower()))
        qt = qtype(g["question"])
        cands = e[g["id"]]["cands"]
        X = np.array([[cand_feats(c, ctx, tg[key(ctx)], qt, qw, k)[f] for f in FEATS] for k, c in enumerate(cands)])
        y = np.array([scores(c["text"], g)[0] for c in cands])
        sc = np.array([(lambda a: (a[0] + a[1]) / 2)(scores(c["text"], g)) for c in cands])
        r0 = M.r0(e[g["id"]], "idk", thr)
        qs.append({"id": g["id"], "ctx": key(ctx), "qtype": qt, "X": X, "y": y, "cand_score": sc,
                   "abstain": r0 == "", "r0_score": (lambda a: (a[0] + a[1]) / 2)(scores(r0, g)), "g": g})
    return qs


def fit(qs, cols, l2=1e-2):
    idx = [FEATS.index(c) for c in cols]
    data = [(q["X"][:, idx], q["y"]) for q in qs if q["y"].any()]

    def nll(b):
        tot, grad = 0.0, np.zeros(len(b))
        for X, y in data:
            z = X @ b
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            pp = p[y > 0].sum()
            tot -= math.log(max(pp, 1e-12))
            w = np.where(y > 0, p, 0) / max(pp, 1e-12)
            grad -= X.T @ (w - p)
        return tot + l2 * b @ b, grad + 2 * l2 * b
    return minimize(nll, np.zeros(len(idx)), jac=True, method="L-BFGS-B").x


def cluster_boot(qs, n_boot, rng):
    groups = defaultdict(list)
    for q in qs:
        groups[q["ctx"]].append(q)
    keys = list(groups)
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        yield [q for k in pick for q in groups[keys[k]]]


def paired_ci(qs, a, b, n_boot, rng):
    """a, b: {id: score in [0,1]}; passage-clustered bootstrap of the mean difference (points)."""
    groups = defaultdict(list)
    for q in qs:
        groups[q["ctx"]].append(100 * (a[q["id"]] - b[q["id"]]))
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    d = sums.sum() / sizes.sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d, lo, hi, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n_boot)


def cv_rerank(qs, cols, rng_seed=0, k=5):
    ctxs = sorted({q["ctx"] for q in qs})
    rng = np.random.default_rng(rng_seed)
    rng.shuffle(ctxs)
    fold = {c: i % k for i, c in enumerate(ctxs)}
    out, idx = {}, [FEATS.index(c) for c in cols]
    for f in range(k):
        b = fit([q for q in qs if fold[q["ctx"]] != f], cols)
        for q in qs:
            if fold[q["ctx"]] == f:
                out[q["id"]] = q["r0_score"] if q["abstain"] else q["cand_score"][int(np.argmax(q["X"][:, idx] @ b))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    seg, thr = M.segmenter(), M.thresholds()
    gold = M.jl(ROOT / "data/processed/val_tune.jsonl")
    e = M.ens("val_tune")
    tg = tags("val_tune")
    qs = dataset(gold, e, tg, thr, seg)
    lab = Counter(l for t in tg.values() for _, _, l in t["ents"])
    pos_lab = Counter(w[2] for t in tg.values() for w in t["pos"])
    L = ["# 15 step 3: span features and significance (exploratory, val_tune / shift_dev_tune only)", "",
         f"NER labels seen: {dict(lab.most_common())}", "", f"POS tags seen: {dict(pos_lab.most_common())}", "",
         f"Function-word POS set: {sorted(FUNC)}. Expected entity types: { {k: sorted(v) for k, v in EXPECT.items()} }.", ""]

    # A. conditional logit with clustered bootstrap
    trainable = [q for q in qs if q["y"].any()]
    b_full = fit(qs, FEATS)
    boots = np.array([fit(s, FEATS) for s in cluster_boot(qs, a.n_boot, rng)])
    pos_rate = {f: (np.mean([x for q in trainable for x in q["X"][q["y"] > 0, FEATS.index(f)]]),
                    np.mean([x for q in trainable for x in q["X"][q["y"] == 0, FEATS.index(f)]])) for f in FEATS}
    L += ["## A. Which candidate features predict the exact gold span (conditional logit, reader top 20)", "",
          f"{len(trainable)} answerable IDK-MRC questions with an exact gold span in the top 20 "
          f"({sum(len(q['y']) for q in trainable)} candidates). Coefficients are per unit (binary features: 0/1); "
          f"odds ratio = exp(coef), all other features held fixed. CI and p from {a.n_boot} passage resamples.", "",
          "| feature | group | mean on gold spans | mean on other candidates | coef | odds ratio | 95% CI (coef) | p |",
          "|---|---|---|---|---|---|---|---|"]
    grp_of = {f: g for g, fs in GROUPS.items() for f in fs}
    for j, f in enumerate(FEATS):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        p = max(2 * min((boots[:, j] <= 0).mean(), (boots[:, j] >= 0).mean()), 1 / a.n_boot)
        L.append(f"| {f} | {grp_of[f]} | {pos_rate[f][0]:.3f} | {pos_rate[f][1]:.3f} | {b_full[j]:+.2f} | "
                 f"{math.exp(b_full[j]):.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.3f} |")

    # B. practical effect by cross-validation
    reader = {q["id"]: q["r0_score"] for q in qs}
    L += ["", "## B. Reranking effect (5-fold passage-grouped CV on val_tune IDK-MRC questions)", "",
          "The reranker re-picks the span among the top 20 only where the reader answers; abstentions are unchanged. "
          f"Reader alone: {100 * np.mean(list(reader.values())):.2f}. Paired against the reader, 10000 passage resamples.", "",
          "| features | CV score | diff vs reader | 95% CI | p | answers changed |", "|---|---|---|---|---|---|"]
    variants = {"reader only (logp, rank1)": GROUPS["reader"],
                "+ surface": GROUPS["reader"] + GROUPS["surface"],
                "+ NER": GROUPS["reader"] + GROUPS["NER"],
                "+ POS": GROUPS["reader"] + GROUPS["POS"],
                "all": FEATS}
    rng2 = np.random.default_rng(1)
    for name, cols in variants.items():
        cv = cv_rerank(qs, cols)
        d, lo, hi, p = paired_ci(qs, cv, reader, 10000, rng2)
        ch = sum(1 for q in qs if abs(cv[q["id"]] - reader[q["id"]]) > 1e-9)
        L.append(f"| {name} | {100 * np.mean(list(cv.values())):.2f} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] | {p:.4f} | {ch} |")

    # C. typology: reader vs Gemma by question type
    l12 = {r["id"]: r for r in M.jl(M.R12 / "work/llm_val_tune.jsonl")}
    llm = {}
    for q in qs:
        ans = l12[q["id"]]["answer"]
        ans = M.r0(e[q["id"]], "idk", thr) if ans is None else ans
        llm[q["id"]] = (lambda s: (s[0] + s[1]) / 2)(scores(ans, q["g"]))
    L += ["", "## C. Typology: Gemma minus reader by question type (val_tune IDK-MRC questions)", "",
          "Positive = Gemma better. Same questions; 10000 passage resamples. With 8 types, about 0.4 types are expected "
          "to reach p < 0.05 by chance.", "", "| qtype | n | reader | Gemma | diff | 95% CI | p |", "|---|---|---|---|---|---|---|"]
    for t in ["what", "who", "when", "where", "num", "why", "how", "other"]:
        sub = [q for q in qs if q["qtype"] == t]
        if len(sub) < 10:
            continue
        d, lo, hi, p = paired_ci(sub, llm, reader, 10000, rng2)
        L.append(f"| {t} | {len(sub)} | {100 * np.mean([reader[q['id']] for q in sub]):.1f} | "
                 f"{100 * np.mean([llm[q['id']] for q in sub]):.1f} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] | {p:.4f} |")

    # D. router answers on new questions: POS at the edges, and trimming a leading function word
    rows = [json.loads(l) for l in open(HERE / "work/cases_router_new.jsonl", encoding="utf-8")]
    gold_all = {g["id"]: g for s in ("val_tune", "shift_dev_tune") for g in M.jl(ROOT / f"data/processed/{s}.jsonl")}
    tg_all = {**tg, **tags("shift_dev_tune")}
    edge = defaultdict(Counter)
    trimmed, base, dq = {}, {}, []
    for r in rows:
        g = gold_all[r["id"]]
        base[r["id"]] = r["score"]
        trimmed[r["id"]] = r["score"]
        dq.append({"id": r["id"], "ctx": key(g["context"])})
        if not r["pred"]:
            continue
        ctx = g["context"]
        s = ctx.find(r["pred"])
        if s < 0:
            continue
        ws = [w for w in words_in(tg_all[key(ctx)]["pos"], s, s + len(r["pred"])) if any(ch.isalnum() for ch in ctx[w[0]:w[1]])]
        if not ws:
            continue
        kind = "correct" if r["cat"] == "correct" else ("too long" if r["cat"] == "boundary: too long" else None)
        if kind:
            edge[(kind, "first")][ws[0][2]] += 1
            edge[(kind, "last")][ws[-1][2]] += 1
        if ws[0][2] in FUNC and len(ws) > 1:
            t = ctx[ws[1][0]:s + len(r["pred"])]
            trimmed[r["id"]] = (lambda x: (x[0] + x[1]) / 2)(scores(t, g))
    L += ["", "## D. Router answers on new-segment questions (shift_dev_tune + val_tune new)", "",
          "POS tag of the first and last word of the answer (top 6 each):", "",
          "| answers | edge | tags |", "|---|---|---|"]
    for (kind, side), c in sorted(edge.items()):
        n = sum(c.values())
        L.append(f"| {kind} ({n}) | {side} | " + ", ".join(f"{t} {100 * v / n:.0f}%" for t, v in c.most_common(6)) + " |")
    d, lo, hi, p = paired_ci(dq, trimmed, base, 10000, rng2)
    ch = sum(1 for k in base if abs(trimmed[k] - base[k]) > 1e-9 or trimmed[k] != base[k])
    nch = sum(1 for r in rows if r["pred"] and trimmed[r["id"]] != base[r["id"]])
    L += ["", f"Trimming a leading function word (POS in the set above): {nch} answers change score; "
          f"{d:+.2f} points [{lo:.2f}, {hi:.2f}], p {p:.4f}.", ""]

    out = HERE / "analysis/features.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
