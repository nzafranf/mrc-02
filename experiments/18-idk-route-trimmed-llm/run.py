"""18: route IDK-MRC-segment questions between the reader and 17-trimmed Gemma (PREREG.md).

  python experiments/18-idk-route-trimmed-llm/run.py evaluate [--n-boot 10000]   # val only, no API
  python experiments/18-idk-route-trimmed-llm/run.py call --workers 4            # 424 test IDK-MRC passages
  python experiments/18-idk-route-trimmed-llm/run.py test-file                   # #3 + routing -> runs/<sys>/
Gemma answers on val come from 12/work/llm_val_*.jsonl. Test calls use 12's prompt, top-5 reader candidates and
grounding, one call per passage. Key: GEMINI_API_KEY from the environment only.
"""
import argparse
import json
import math
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


T17 = load_module(EXP / "17-answer-trim-student-convention/run.py", "\nap = argparse", "run17")
R12 = load_module(EXP / "12-llm-router-new-segment/router.py", "\nap = argparse", "router12")
B, Q = T17.B, T17.Q
ROOT, WORK = B.ROOT, HERE / "work"
SEL17 = json.load(open(EXP / "17-answer-trim-student-convention/work/selected.json"))
TYPES = ["what", "who", "when", "where", "num", "why", "how", "other"]


def trim(ans, e, qt):
    return T17.system(ans, e, qt, SEL17["tau"], SEL17["rules"]) if ans else ans


def build(split, seg, thr, llm):
    """IDK-MRC-segment rows with reader answer r, trimmed Gemma answer g, scores (if gold) and features."""
    e = B.ens(split)
    rows = []
    for x in B.jl(ROOT / f"data/processed/{split}.jsonl"):
        if seg(x["context"]) != "idk":
            continue
        i, qt = x["id"], Q.qtype(x["question"])
        r = B.r0(e[i], "idk", thr)
        a = llm.get(i)
        g = trim(r if a is None else a, e[i], qt)
        row = {"id": i, "ctx": x["context"], "qt": qt, "r": r, "g": g, "pb": e[i]["p_best"], "pn": e[i]["p_null"],
               "same": B.normalize_answer(r) == B.normalize_answer(g)}
        if "answers" in x:
            row["sr"], row["sg"] = (sum(T17.sc(r, x)) / 2, sum(T17.sc(g, x)) / 2)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- systems
def fit_T(rows):
    return sorted(t for t in TYPES if sum(r["qt"] == t for r in rows) >= 20
                  and np.mean([r["sg"] - r["sr"] for r in rows if r["qt"] == t]) > 0)


def choose_T(rows, types_):
    return {r["id"]: r["qt"] in types_ for r in rows}


def choose_K(rows, _=None):
    return {r["id"]: (not r["same"]) and 0.3 <= r["pb"] < 0.9 for r in rows}


def feats(r, common):
    qt = r["qt"] if r["qt"] in common else "other"
    oh = [float(qt == t) for t in common + ["other"]]
    return oh + [r["pb"], r["pn"], float(r["r"] == ""), float(r["g"] == ""), math.log1p(len(r["r"].split())),
                 math.log1p(len(r["g"].split())), B.pair_scores(r["r"], r["g"])[1]]


def fit_A(rows):
    common = [t for t in TYPES if t != "other" and sum(r["qt"] == t for r in rows) >= 20]
    d = [r for r in rows if not r["same"]]
    X = np.array([feats(r, common) for r in d])
    y = np.array([r["sg"] > r["sr"] for r in d], dtype=int)
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, y)
    return m, common


def choose_A(rows, model):
    m, common = model
    out = {r["id"]: False for r in rows}
    d = [r for r in rows if not r["same"]]
    if d:
        p = m.predict_proba(np.array([feats(r, common) for r in d]))[:, 1]
        out.update({r["id"]: bool(pi > 0.5) for r, pi in zip(d, p)})
    return out


SYSTEMS = {"K": (lambda rows: None, choose_K), "T": (fit_T, choose_T), "A": (fit_A, choose_A)}


def scores(rows, pick):
    return {r["id"]: (r["sg"] if pick[r["id"]] else r["sr"]) for r in rows}


def boot(rows, a, b, n_boot, rng):
    grp = {}
    for r in rows:
        grp.setdefault(r["ctx"], []).append(100 * (a[r["id"]] - b[r["id"]]))
    sums = np.array([sum(v) for v in grp.values()])
    sizes = np.array([len(v) for v in grp.values()])
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return sums.sum() / sizes.sum(), lo, hi, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n_boot)


# ----------------------------------------------------------------------------- commands
def cmd_evaluate(a):
    seg, thr = B.segmenter(), B.thresholds()
    tune = build("val_tune", seg, thr, B.llm_answers("val_tune"))
    rep = build("val_report", seg, thr, B.llm_answers("val_report"))
    types_all = fit_T(tune)
    assert types_all == ["what", "when", "who"], f"T types on val_tune: {types_all} (PREREG expects what, when, who)"

    ctxs = sorted({r["ctx"] for r in tune})
    fold = dict(zip(ctxs, np.random.default_rng(0).permutation(len(ctxs)) % 5))
    cv = {}
    for name, (fit, choose) in SYSTEMS.items():
        tot = []
        for k in range(5):
            tr = [r for r in tune if fold[r["ctx"]] != k]
            te = [r for r in tune if fold[r["ctx"]] == k]
            pick = choose(te, fit(tr))
            tot += [r["sg"] if pick[r["id"]] else r["sr"] for r in te]
        cv[name] = 100 * np.mean(tot)
    order = ["K", "T", "A"]
    primary = max(order, key=lambda n: (round(cv[n], 6), -order.index(n)))

    fitted = {n: f(tune) for n, (f, _) in SYSTEMS.items()}
    rng = np.random.default_rng(0)
    I0 = {r["id"]: r["sr"] for r in rep}
    res = {n: boot(rep, scores(rep, SYSTEMS[n][1](rep, fitted[n])), I0, a.n_boot, rng) for n in order}
    nchg = {n: sum(SYSTEMS[n][1](rep, fitted[n]).values()) for n in order}
    when = [r for r in rep if r["qt"] == "when"]
    f2 = boot(when, {r["id"]: r["sg"] for r in when}, {r["id"]: r["sr"] for r in when}, a.n_boot, rng)

    L = ["# 18 results (written by run.py evaluate)", "",
         f"IDK-MRC-segment questions. Paired contrasts, {a.n_boot} passage-clustered resamples.", "",
         "## Selection on val_tune (5-fold grouped CV)", "",
         "| system | CV score |", "|---|---|"] + [f"| {n} | {cv[n]:.2f} |" for n in order] + [
         f"| I0 (reader) | {100 * np.mean([r['sr'] for r in tune]):.2f} |", "",
         f"Primary: **{primary}**. T types (all of val_tune): {', '.join(types_all)}.", "",
         "## val_report (962 questions)", "",
         "| system | score | diff vs I0 [95% CI] | p | questions given g |", "|---|---|---|---|---|",
         f"| I0 (reader) | {100 * np.mean(list(I0.values())):.2f} | | | 0 |"]
    for n in order:
        d = res[n]
        L.append(f"| {n}{' (primary)' if n == primary else ''} | {100 * np.mean(list(I0.values())) + d[0]:.2f} | "
                 f"{d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] | {d[3]:.4f} | {nchg[n]} |")
    L += [f"| g everywhere | {100 * np.mean([r['sg'] for r in rep]):.2f} | | | {len(rep)} |",
          f"| oracle max(r, g) | {100 * np.mean([max(r['sr'], r['sg']) for r in rep]):.2f} | | | |", "",
          "## g − r by question type on val_report", "",
          "| qtype | n | reader | Gemma + S | diff [95% CI] |", "|---|---|---|---|---|"]
    for t in TYPES:
        rt = [r for r in rep if r["qt"] == t]
        if not rt:
            continue
        d = boot(rt, {r["id"]: r["sg"] for r in rt}, {r["id"]: r["sr"] for r in rt}, a.n_boot, rng)
        L.append(f"| {t} | {len(rt)} | {100 * np.mean([r['sr'] for r in rt]):.1f} | "
                 f"{100 * np.mean([r['sg'] for r in rt]):.1f} | {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] |")
    m, common = fitted["A"]
    names = [f"type={t}" for t in common + ["other"]] + ["p_best", "p_null", "r empty", "g empty", "log len r",
                                                         "log len g", "F1(r, g)"]
    L += ["", "A coefficients (fit on all of val_tune): " +
          ", ".join(f"{nm} {c:+.2f}" for nm, c in zip(names, m.coef_[0])), "",
          "## Expectations (PREREG.md)", "",
          f"- F1 (primary {primary} beats I0, CI above 0): {'held' if res[primary][1] > 0 else 'failed'} "
          f"({res[primary][0]:+.2f} [{res[primary][1]:.2f}, {res[primary][2]:.2f}], p {res[primary][3]:.4f}).",
          f"- F2 (g not worse than r on 'when', point estimate ≥ 0): {'held' if f2[0] >= 0 else 'failed'} "
          f"({f2[0]:+.2f} [{f2[1]:.2f}, {f2[2]:.2f}], n {len(when)}).",
          f"- F3 (T, K, A all above 0): {'held' if all(res[n][0] > 0 for n in order) else 'failed'} "
          f"({', '.join(f'{n} {res[n][0]:+.2f}' for n in order)}).",
          f"- Submission rule (F1): {'call Gemma on the test IDK-MRC passages and build #4' if res[primary][1] > 0 else 'no calls, no submission'}.",
          ""]
    WORK.mkdir(exist_ok=True)
    json.dump({"submit": bool(res[primary][1] > 0), "primary": primary, "types": types_all, "thr": thr},
              open(WORK / "selected.json", "w"), indent=1)
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def test_passages(seg):
    gold = B.jl(ROOT / "data/processed/official_test.jsonl")
    by = {}
    for g in gold:
        if seg(g["context"]) == "idk":
            by.setdefault(g["context"], []).append(g)
    return gold, by


def cmd_call(a):
    sel = json.load(open(WORK / "selected.json"))
    if not sel["submit"]:
        raise SystemExit("the submission rule did not pass (work/selected.json); no test calls")
    seg = B.segmenter()
    _, by = test_passages(seg)
    e = B.ens("official_test")
    client = R12.ApiClient(R12.BACKEND, model=R12.MODEL, rpm=a.rpm, max_tokens=8192, timeout=300,
                           cache_dir=R12.WORK / "cache")
    out = WORK / "llm_official_test_idk.jsonl"
    done = {r["id"] for r in B.jl(out)} if out.exists() else set()
    todo = [(c, qs) for c, qs in by.items() if not all(q["id"] in done for q in qs)]
    print(f"{len(by)} passages, {sum(len(v) for v in by.values())} questions, {len(todo)} to call", flush=True)
    lock = threading.Lock()

    def one(item):
        ctx, qs = item
        qtext = []
        for i, q in enumerate(qs, 1):
            cands = " | ".join(json.dumps(c["text"], ensure_ascii=False) for c in e[q["id"]]["cands"][:R12.N_CANDS])
            qtext.append(f"{i}. {q['question']}\n   Kandidat: {cands} | TIDAK ADA")
        try:
            rec = client.chat([{"role": "user", "content": R12.PROMPT.format(passage=ctx, questions="\n".join(qtext))}])
        except RuntimeError as err:
            if "daily quota" in str(err):
                raise
            print(f"skipped one passage: {err}", flush=True)
            return
        parsed = R12.parse(R12.extract(rec)[0])
        rows = []
        for i, q in enumerate(qs, 1):
            raw = parsed.get(i) if parsed is not None else None
            span, how = R12.ground(raw, ctx) if raw is not None else (None, "unparsed")
            rows.append(json.dumps({"id": q["id"], "raw": raw, "answer": span, "how": how, "key": rec["key"]},
                                   ensure_ascii=False))
        with lock, open(out, "a", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    print(f"done; new calls {client.n_calls}, cached {client.n_cached}")


def cmd_test_file(a):
    sel = json.load(open(WORK / "selected.json"))
    seg = B.segmenter()
    gold, by = test_passages(seg)
    llm = {r["id"]: r["answer"] for r in B.jl(WORK / "llm_official_test_idk.jsonl")}
    need = [q["id"] for qs in by.values() for q in qs]
    missing = [i for i in need if i not in llm]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(need)} IDK-MRC test questions have no Gemma answer; run `call`")
    rows = build("official_test", seg, sel["thr"], llm)
    tune = build("val_tune", seg, sel["thr"], B.llm_answers("val_tune"))
    fit, choose = SYSTEMS[sel["primary"]]
    pick = choose(rows, fit(tune))
    base = {r["id"]: r["pred"] for r in B.jl(EXP / "17-answer-trim-student-convention/runs/S/preds_official_test.jsonl")}
    assert all(base[r["id"]] == r["r"] for r in rows), "#3's IDK-MRC answers should equal the reader's"
    ans = {r["id"]: (r["g"] if pick[r["id"]] else r["r"]) for r in rows}
    out = HERE / f"runs/{sel['primary']}"
    out.mkdir(parents=True, exist_ok=True)
    changed = 0
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            p = ans.get(g["id"], base[g["id"]])
            changed += p != base[g["id"]]
            f.write(json.dumps({"id": g["id"], "pred": p}, ensure_ascii=False) + "\n")
    print(f"wrote {out}; given g {sum(pick.values())}, changed vs #3 {changed}; bound 100*sqrt(k)/1935 = "
          f"{100 * math.sqrt(changed) / 1935:.2f}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
c = sub.add_parser("call")
c.add_argument("--rpm", type=float, default=15)
c.add_argument("--workers", type=int, default=4)
sub.add_parser("test-file")
a = ap.parse_args()
WORK.mkdir(exist_ok=True)
{"evaluate": cmd_evaluate, "call": cmd_call, "test-file": cmd_test_file}[a.cmd](a)
