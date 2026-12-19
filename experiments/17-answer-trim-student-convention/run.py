"""17: trim Gemma's answers to the gold span convention (PREREG.md). CPU only, no API calls.

  python experiments/17-answer-trim-student-convention/run.py evaluate [--n-boot 10000]
  python experiments/17-answer-trim-student-convention/run.py test-file
Inputs: Gemma answers from 12 (12/work/llm_<split>.jsonl), reader top-20 from 09/10 via 13's loaders, #2 test file.
`evaluate` writes analysis/results.md and work/selected.json; `test-file` writes runs/S/preds_official_test.jsonl
(gitignored).
"""
import argparse
import json
import math
import re
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


B = load_module(EXP / "13-llm-idk-route-boundary/run.py", "\nap = argparse", "run13")
Q = load_module(EXP / "15-analysis-span-typology/errors.py", "\ndef main", "errors15")
ROOT, WORK, norm, pair_scores = B.ROOT, HERE / "work", B.normalize_answer, B.pair_scores
TAUS = [None, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
RULES = ["cite", "paren", "lead", "list"]
LEAD = {"sekitar", "kira-kira", "alm.", "almarhum", "almarhumah", "sejenis", "pada", "di", "oleh", "sebagai"}


# ----------------------------------------------------------------------------- operations
def contain(ans, e, tau):
    if tau is None or not ans:
        return ans
    A = norm(ans).split()
    best = None
    for c in e["cands"]:
        C = norm(c["text"]).split()
        if not C or len(C) >= len(A):
            continue
        if any(A[i:i + len(C)] == C for i in range(len(A) - len(C) + 1)) and (best is None or c["p"] > best["p"]):
            best = c
    return best["text"] if best and best["p"] >= tau else ans


def rule(ans, name, qt):
    if not ans:
        return ans
    out = ans
    if name == "cite":
        out = re.sub(r"\s*\[\s*\d+\s*\]", "", ans)
    elif name == "paren":
        out = re.sub(r"\s*\([^()]*\)\s*$", "", ans)
    elif name == "lead":
        t = ans.split()
        while len(t) > 1:
            w = t[0].lower()
            if w in LEAD or (w == "tahun" and re.search(r"\d", t[1])):
                t = t[1:]
            elif w == "kurang" and t[1].lower() == "lebih" and len(t) > 2:
                t = t[2:]
            else:
                break
        out = " ".join(t)
    elif name == "list" and qt in ("who", "where", "num"):
        out = re.split(r"[,;]", ans, maxsplit=1)[0]
    out = out.strip()
    return out if norm(out) else ans


def system(ans, e, qt, tau, rules):
    a = contain(ans, e, tau)
    for r in rules:
        a = rule(a, r, qt)
    return a


# ----------------------------------------------------------------------------- data
def rows_for(split, seg):
    """Questions with a non-empty Gemma answer: {id, ctx, seg, qt, ans, e, g}."""
    gold = B.jl(ROOT / f"data/processed/{split}.jsonl")
    llm = B.llm_answers(split)
    e = B.ens(split)
    return [{"id": g["id"], "ctx": g["context"], "seg": seg(g["context"]), "qt": Q.qtype(g["question"]),
             "ans": llm[g["id"]], "e": e[g["id"]], "g": g}
            for g in gold if llm.get(g["id"])]


def sc(pred, g):
    al = [a["text"] for a in g.get("answers", [])] or [""]
    s = [pair_scores(pred, a) for a in al]
    return max(x[0] for x in s), max(x[1] for x in s)


def evals(rows, fn):
    out = {}
    for r in rows:
        p = fn(r)
        em, f1 = sc(p, r["g"])
        out[r["id"]] = (em, f1, (em + f1) / 2, p)
    return out


def boot(rows, a, b, n_boot, rng):
    grp = defaultdict(list)
    for r in rows:
        grp[r["ctx"]].append(100 * (a[r["id"]][2] - b[r["id"]][2]))
    sums = np.array([sum(v) for v in grp.values()])
    sizes = np.array([len(v) for v in grp.values()])
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return sums.sum() / sizes.sum(), lo, hi, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n_boot)


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wl(rows, a, b):
    w = sum(a[r["id"]][2] > b[r["id"]][2] for r in rows)
    l = sum(a[r["id"]][2] < b[r["id"]][2] for r in rows)
    ch = sum(a[r["id"]][3] != b[r["id"]][3] for r in rows)
    return ch, w, l, sign_p(w, l)


def mean3(rows, s):
    return tuple(100 * np.mean([s[r["id"]][k] for r in rows]) for k in (2, 0, 1)) if rows else (float("nan"),) * 3


# ----------------------------------------------------------------------------- commands
def cmd_evaluate(a):
    seg = B.segmenter()
    tune = rows_for("val_tune", seg)
    base_t = evals(tune, lambda r: r["ans"])
    tau_scores = {t: np.mean([v[2] for v in evals(tune, lambda r, t=t: contain(r["ans"], r["e"], t)).values()])
                  for t in TAUS}
    tau = max(TAUS, key=lambda t: (tau_scores[t], t is None))
    kept, rule_log = [], []
    after_c = evals(tune, lambda r: contain(r["ans"], r["e"], tau))
    for rn in RULES:
        s = evals(tune, lambda r, rn=rn: rule(after_c[r["id"]][3], rn, r["qt"]))
        ch, w, l, p = wl(tune, s, after_c)
        d = 100 * np.mean([s[r["id"]][2] - after_c[r["id"]][2] for r in tune])
        keep = w > l and d > 0
        rule_log.append((rn, ch, w, l, d, keep))
        if keep:
            kept.append(rn)

    rng = np.random.default_rng(0)
    L = ["# 17 results (written by run.py evaluate)", "",
         f"Population: questions with a non-empty Gemma answer. Score / EM / F1. {a.n_boot} passage-clustered resamples.",
         "", "## Selection on val_tune", "",
         "τ (containment snap): " + ", ".join(f"{t}: {100 * v:.2f}" for t, v in tau_scores.items()) + f" → **{tau}**",
         "", "| rule (after C) | changed | wins | losses | mean change | kept |", "|---|---|---|---|---|---|"]
    L += [f"| {rn} | {ch} | {w} | {l} | {d:+.2f} | {'yes' if k else 'no'} |" for rn, ch, w, l, d, k in rule_log]
    L += ["", f"S = C({tau}) + [{', '.join(kept)}]", ""]

    def S(r):
        return system(r["ans"], r["e"], r["qt"], tau, kept)

    res = {}
    for split in ("val_report", "shift_dev_tune", "shift_dev_report"):
        rows = rows_for(split, seg)
        base, s = evals(rows, lambda r: r["ans"]), evals(rows, S)
        parts = {"all": rows, "idk": [r for r in rows if r["seg"] == "idk"], "new": [r for r in rows if r["seg"] == "new"]}
        L += [f"## {split}", "", "| part | n | baseline | S | diff [95% CI] | p | changed | wins / losses |",
              "|---|---|---|---|---|---|---|---|"]
        for name, pr in parts.items():
            if not pr:
                continue
            d = boot(pr, s, base, a.n_boot, rng)
            ch, w, l, _ = wl(pr, s, base)
            b3, s3 = mean3(pr, base), mean3(pr, s)
            L.append(f"| {name} | {len(pr)} | {b3[0]:.2f} / {b3[1]:.2f} / {b3[2]:.2f} | {s3[0]:.2f} / {s3[1]:.2f} / "
                     f"{s3[2]:.2f} | {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] | {d[3]:.4f} | {ch} | {w} / {l} |")
            res[(split, name)] = (d, b3, s3)
        if split == "val_report":
            L += ["", "Convention profile on val_report (each operation alone on the untrimmed answer; exact sign test):",
                  "", "| operation | part | changed | wins | losses | sign p | mean change |", "|---|---|---|---|---|---|---|"]
            ops = [("C(%s)" % tau, lambda r: contain(r["ans"], r["e"], tau))] + \
                  [(rn, lambda r, rn=rn: rule(r["ans"], rn, r["qt"])) for rn in RULES] + \
                  [("rules only (kept)", lambda r: system(r["ans"], r["e"], r["qt"], None, kept))]
            for on, fn in ops:
                so = evals(rows, fn)
                for name in ("idk", "new"):
                    pr = parts[name]
                    ch, w, l, p = wl(pr, so, base)
                    md = 100 * np.mean([so[r["id"]][2] - base[r["id"]][2] for r in pr])
                    L.append(f"| {on} | {name} | {ch} | {w} | {l} | {p:.4f} | {md:+.2f} |")
            lead = Counter(r["ans"].split()[0].lower() for r in rows
                           if rule(r["ans"], "lead", r["qt"]) != r["ans"])
            L += ["", f"lead words removed on val_report: {dict(lead.most_common())}"]
        L.append("")

    e1 = res[("val_report", "idk")][0]
    e2 = res[("val_report", "new")][0]
    d_all = res[("val_report", "all")]
    dem, df1 = d_all[2][1] - d_all[1][1], d_all[2][2] - d_all[1][2]
    submit = bool(e1[1] > 0 and e2[0] >= 0)
    L += ["## Expectations (PREREG.md)", "",
          f"- E1 (S beats baseline on val_report IDK-MRC segment, CI above 0): {'held' if e1[1] > 0 else 'failed'} "
          f"({e1[0]:+.2f} [{e1[1]:.2f}, {e1[2]:.2f}], p {e1[3]:.4f}).",
          f"- E2 (val_report new segment, point estimate ≥ 0): {'held' if e2[0] >= 0 else 'failed'} "
          f"({e2[0]:+.2f} [{e2[1]:.2f}, {e2[2]:.2f}]).",
          f"- E3 (EM gain larger than F1 loss on all of P): {'held' if dem > -df1 else 'failed'} "
          f"(EM {dem:+.2f}, F1 {df1:+.2f}).",
          f"- Submission rule (E1 and E2): {'build #2 + S on new-segment Gemma answers' if submit else 'no submission'}.",
          ""]
    WORK.mkdir(exist_ok=True)
    json.dump({"submit": submit, "tau": tau, "rules": kept}, open(WORK / "selected.json", "w"), indent=1)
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
    base = {r["id"]: r for r in B.jl(EXP / "12-llm-router-new-segment/runs/R_all_tNone/preds_official_test.jsonl")}
    e = B.ens("official_test")
    out = HERE / "runs/S"
    out.mkdir(parents=True, exist_ok=True)
    changed, ops = 0, Counter()
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            p = base[g["id"]]["pred"]
            if seg(g["context"]) == "new" and p and llm.get(g["id"]) == p:
                q = system(p, e[g["id"]], Q.qtype(g["question"]), sel["tau"], sel["rules"])
                if q != p:
                    changed += 1
                    ops["C" if contain(p, e[g["id"]], sel["tau"]) != p else "rules"] += 1
                p = q
            f.write(json.dumps({"id": g["id"], "pred": p}, ensure_ascii=False) + "\n")
    print(f"wrote {out}; changed {changed} answers {dict(ops)}; noise bound 100*sqrt(k)/1935 = "
          f"{100 * math.sqrt(changed) / 1935:.2f}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
sub.add_parser("test-file")
a = ap.parse_args()
{"evaluate": cmd_evaluate, "test-file": cmd_test_file}[a.cmd](a)
