"""Mistake probe: could a rule-based or classical model, fitted only on pre-gold data, refine Pipeline 1's answer
boundaries? Analysis only; this is not a submission and must never be described as one. CPU only, no neural
training, no API or LLM calls.

  python experiments/36-test-analysis-route18/mistake_probe.py rebuild      # Pipeline 1 on all splits + test check
  python experiments/36-test-analysis-route18/mistake_probe.py fit          # OOF on pre-gold pool, freeze, prereg
  python experiments/36-test-analysis-route18/mistake_probe.py score-test   # once, after the prereg file exists
  python experiments/36-test-analysis-route18/mistake_probe.py importance   # OOF importance + test gain attribution

Rules followed by this script:
1. Test gold (data/test/test_gold.jsonl) is read only by `score-test` and `importance` (test part), and both refuse to
   run unless analysis/mistake_probe_prereg.md and work/mistake_probe_models.joblib exist. Features, candidates,
   hyperparameters and margins are fixed by `fit` from pre-gold data only.
2. Nothing under ../tugas/ is read.
3. Fitting and selection use val_tune, val_report, shift_dev_tune and shift_dev_report only (train.jsonl is not used:
   the span-extraction model was trained on it).
4. The probe only re-chooses the boundary of a non-empty Pipeline 1 answer: it never empties or fills an answer and
   only moves to spans that overlap the current one, so absolute errors are untouched by construction.
Instance-level files (cache, models, examples) go to work/ (gitignored). analysis/mistake_probe.md holds aggregates.
"""
import argparse
import csv
import datetime as dt
import json
import math
import pickle
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
WORK, ANA = HERE / "work", HERE / "analysis"
CACHE = WORK / "mistake_probe_rebuild.pkl"
MODELS = WORK / "mistake_probe_models.joblib"
PREREG = ANA / "mistake_probe_prereg.md"
OOF = WORK / "mistake_probe_oof.pkl"
REPORT = ANA / "mistake_probe.md"
PRE = ["val_tune", "val_report", "shift_dev_tune", "shift_dev_report"]
SPLITS = PRE + ["official_test"]
THETAS = [0.0, 0.05, 0.1, 0.2, 0.3]
CS = [0.01, 0.1, 1.0]
N_BOOT = 10000


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


T18 = load_module(EXP / "18-idk-route-trimmed-llm/run.py", "\nap = argparse", "run18")
T17, B, Q = T18.T17, T18.B, T18.Q
norm, pair_scores = B.normalize_answer, B.pair_scores
SEL12 = json.load(open(EXP / "12-llm-router-new-segment/work/selected.json"))
SEL17 = json.load(open(EXP / "17-answer-trim-student-convention/work/selected.json"))
SEL18 = json.load(open(EXP / "18-idk-route-trimmed-llm/work/selected.json"))


def jl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


# ============================================================================= step 1: rebuild Pipeline 1
def llm_records(split):
    """Gemma records {id: {raw, answer, how}}: 12's files on every split; on test, 18's file for IDK-MRC passages."""
    rec = {r["id"]: r for r in jl(EXP / f"12-llm-router-new-segment/work/llm_{split}.jsonl")}
    return rec


def rebuild():
    """Pipeline 1 (#4 = 18_route) on every split with its frozen selections, plus intermediate pieces."""
    assert SEL12["system"] == "R-all" and SEL17["submit"] and SEL18["primary"] == "A"
    seg = B.segmenter()
    thr = SEL18["thr"]
    assert thr == SEL12["thr"]
    chooser = T18.fit_A(T18.build("val_tune", seg, thr, B.llm_answers("val_tune")))  # as in 18 test-file
    out = {}
    for split in SPLITS:
        data = jl(ROOT / f"data/processed/{split}.jsonl")
        e = B.ens(split)  # keep=20
        llm_new = llm_records(split)
        if split == "official_test":
            llm_idk = {r["id"]: r for r in jl(EXP / "18-idk-route-trimmed-llm/work/llm_official_test_idk.jsonl")}
        else:
            llm_idk = llm_new
        # IDK-MRC passages: experiment 18's build + chooser A
        rows18 = T18.build(split, seg, thr, {i: r["answer"] for i, r in llm_idk.items()})
        pick = T18.choose_A(rows18, chooser)
        r18 = {r["id"]: r for r in rows18}
        for x in data:
            i, sg, qt = x["id"], seg(x["context"]), Q.qtype(x["question"])
            ei = e[i]
            rec = {"id": i, "split": split, "ctx": x["context"], "q": x["question"], "seg": sg, "qt": qt,
                   "e": {"cands": ei["cands"], "p_best": ei["p_best"], "p_null": ei["p_null"], "pred": ei["pred"]}}
            if sg == "idk":
                r = r18[i]
                L = llm_idk.get(i)
                rec.update(r0=r["r"], g_raw=None if L is None else L["raw"], g_match=None if L is None else L["answer"],
                           g_trim=r["g"], final=r["g"] if pick[i] else r["r"],
                           source="trimmed Gemma (chooser)" if pick[i] else "span-extraction model")
            else:
                r0 = B.r0(ei, "new", thr)
                L = llm_new.get(i)
                use = L is not None and L["answer"] is not None  # 12 R-all
                p = L["answer"] if use else r0
                if p and use:  # 17 trim on Gemma answers of student passages
                    p = T17.system(p, ei, qt, SEL17["tau"], SEL17["rules"])
                g_trim = (T17.system(L["answer"], ei, qt, SEL17["tau"], SEL17["rules"])
                          if use and L["answer"] else (L["answer"] if use else None))
                rec.update(r0=r0, g_raw=None if L is None else L["raw"], g_match=None if L is None else L["answer"],
                           g_trim=g_trim, final=p, source="trimmed Gemma" if use else "span-extraction model")
            rec["final"] = (rec["final"] or "").strip()
            if split != "official_test":
                rec["golds"] = [a["text"] for a in x.get("answers", [])]
                rec["imp"] = not rec["golds"]
            out[i] = rec
    return out


def qscore(pred, golds):
    """(em, f1, score) of one question; unanswerable = gold ""."""
    al = golds or [""]
    s = [pair_scores(pred, a) for a in al]
    em, f1 = max(x[0] for x in s), max(x[1] for x in s)
    return em, f1, (em + f1) / 2


def cmd_rebuild(a):
    data = rebuild()
    with open(EXP / "global/submissions/official_test/18_route/submission.csv", encoding="utf-8-sig") as f:
        sub = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
    test = [r for r in data.values() if r["split"] == "official_test"]
    match = sum(sub[r["id"]] == r["final"] for r in test)
    mism = [r for r in test if sub[r["id"]] != r["final"]]
    print(f"rebuild check: {match}/{len(test)} test answers equal 18_route/submission.csv")
    for r in mism[:20]:
        print("  mismatch", r["id"], r["seg"], r["source"])
    per = {}
    for split in PRE:
        rs = [r for r in data.values() if r["split"] == split]
        for part in ("all", "idk", "new"):
            pr = [r for r in rs if part == "all" or r["seg"] == part]
            if pr:
                s = np.array([qscore(r["final"], r["golds"]) for r in pr])
                per[(split, part)] = (len(pr), *(100 * s.mean(0)))
                print(f"{split:17s} {part:4s} n={len(pr):4d} EM {per[(split, part)][1]:.2f} "
                      f"F1 {per[(split, part)][2]:.2f} score {per[(split, part)][3]:.2f}")
    WORK.mkdir(exist_ok=True)
    pickle.dump({"data": data, "match": match, "n_test": len(test), "per_split": per,
                 "mismatch": [(r["id"], r["seg"], r["source"]) for r in mism]}, open(CACHE, "wb"))
    print("wrote", CACHE.relative_to(ROOT))
    if match != len(test):
        raise SystemExit("GATE: rebuild does not reproduce the submission; stop before any test scoring")



# ============================================================================= step 2: candidate edits
GENS = ["keep", "trim-left", "trim-right", "extend-left", "extend-right", "reader-candidate", "gemma-raw",
        "gemma-trimmed"]
SENT_END = re.compile(r"[.?!](?=\s|$)|\n")
TOK = re.compile(r"\S+")


def locate(ans, ctx, anchor):
    """Character span of `ans` in `ctx`: exact, then whitespace-flexible, then case-insensitive; among several
    occurrences, the one whose start is closest to `anchor`. None if absent."""
    occ = [(m.start(), m.end()) for m in re.finditer(re.escape(ans), ctx)]
    if not occ:
        pat = r"\s+".join(map(re.escape, ans.split()))
        occ = [(m.start(), m.end()) for m in re.finditer(pat, ctx)] or \
              [(m.start(), m.end()) for m in re.finditer(pat, ctx, re.I)]
    return min(occ, key=lambda o: (abs(o[0] - anchor), o[0])) if occ else None


def clean(ctx, s, e):
    while s < e and ctx[s] in " \t\n,;:":
        s += 1
    while e > s and ctx[e - 1] in " \t\n,;:.!?":
        e -= 1
    return s, e


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def candidates(rec):
    """Candidate spans for a non-empty Pipeline 1 answer; index 0 is keep. Returns (cands, located)."""
    ctx, ans, e = rec["ctx"], rec["final"], rec["e"]
    anchor = e["cands"][0]["start"] if e["cands"] else 0
    if not rec["source"].startswith("span"):  # Gemma-sourced: anchor on Gemma's matched span near the reader's best
        gm = locate(rec["g_match"], ctx, anchor) if rec.get("g_match") else None
        anchor = gm[0] if gm else anchor
    loc = locate(ans, ctx, anchor)
    keep = {"s": loc[0] if loc else -1, "e": loc[1] if loc else -1, "text": ans, "gens": {"keep"}}
    if loc is None:
        return [keep], False
    s0, e0 = loc
    raw = []
    words = [(s0 + m.start(), s0 + m.end()) for m in TOK.finditer(ctx[s0:e0])]
    for k in (1, 2):
        if len(words) > k:
            raw.append(("trim-left", words[k][0], e0))
            raw.append(("trim-right", s0, words[-1 - k][1]))
    toks = [(m.start(), m.end()) for m in TOK.finditer(ctx)]
    prev = [t for t in toks if t[1] <= s0]
    nxt = [t for t in toks if t[0] >= e0]
    ends_sentence = e0 > 0 and ctx[e0 - 1] in ".?!" and (e0 == len(ctx) or ctx[e0].isspace())
    for k in (1, 2):
        if len(prev) >= k:
            ns = prev[-k][0]
            if not SENT_END.search(ctx[ns:s0]):
                raw.append(("extend-left", ns, e0))
        if len(nxt) >= k and not ends_sentence:
            ne = clean(ctx, e0, nxt[k - 1][1])[1]
            if ne > e0 and not SENT_END.search(ctx[e0:ne]):
                raw.append(("extend-right", s0, ne))
    for c in e["cands"]:
        if overlaps((c["start"], c["end"]), loc):
            raw.append(("reader-candidate", c["start"], c["end"]))
    for gen, txt in (("gemma-raw", rec.get("g_match")), ("gemma-trimmed", rec.get("g_trim"))):
        if txt:
            gl = locate(txt, ctx, s0)
            if gl and overlaps(gl, loc):
                raw.append((gen, gl[0], gl[1]))
    by_off = {}
    for gen, s, en in raw:
        s, en = clean(ctx, s, en)
        if en <= s or not overlaps((s, en), loc) or not norm(ctx[s:en]):
            continue
        by_off.setdefault((s, en), set()).add(gen)
    out, by_norm = [keep], {norm(ans): keep}
    for (s, en), gens in sorted(by_off.items()):
        n = norm(ctx[s:en])
        if n in by_norm:
            by_norm[n]["gens"] |= gens
        else:
            c = {"s": s, "e": en, "text": ctx[s:en], "gens": set(gens)}
            by_norm[n] = c
            out.append(c)
    return out, True


# ============================================================================= step 3: features
APPROX = re.compile(r"\b(hampir|sekitar|kira-kira|hanya|kurang lebih|lebih dari|kurang dari)\b")
UNIT = {"kali", "tahun", "bulan", "hari", "jam", "menit", "detik", "minggu", "abad", "orang", "buah", "persen", "%",
        "km", "kilometer", "meter", "m", "cm", "mm", "kg", "kilogram", "gram", "ton", "liter", "rupiah", "rp", "ekor",
        "jiwa", "unit", "hektare", "ha", "mil"}
LEADW = set(T17.LEAD) | {"pada", "di", "ke", "dari", "yang", "oleh", "sebagai"}
FUNC = {"dan", "atau", "serta", "yang", "dengan", "untuk", "dalam", "itu", "ini", "adalah", "ialah", "merupakan",
        "yaitu", "yakni", "karena", "akan", "telah", "sudah", "juga", "tersebut", "para", "sang", "si", "bahwa", "agar",
        "hingga", "sampai", "oleh", "pada", "di", "ke", "dari", "sebagai", "seperti", "antara", "tetapi", "namun",
        "pun", "lah", "nya", "saat", "ketika", "maka", "secara", "bagi", "tentang", "terhadap", "atas"}
NUMW = {"satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh", "sebelas",
        "puluh", "belas", "ratus", "ribu", "juta", "miliar", "triliun", "seratus", "seribu", "setengah"}
CATS = ["approx", "unit", "lead", "func", "num", "cap", "punct"]
CAT_GROUP = {"approx": "approx", "unit": "unit", "lead": "lead", "func": "other_edge", "num": "other_edge",
             "cap": "other_edge", "punct": "other_edge"}
QTYPES = ["what", "who", "when", "where", "num", "why", "how", "other"]


def cw(w):
    return re.sub(r"^[^\w%]+|[^\w%]+$", "", w.lower())


def cat_flags(ws):
    c = [cw(w) for w in ws]
    return {"approx": bool(APPROX.search(" ".join(c))),
            "unit": any(x in UNIT or x.endswith("%") for x in c),
            "lead": any(x in LEADW for x in c),
            "func": any(x in FUNC for x in c),
            "num": any(re.search(r"\d", x) or x in NUMW for x in c),
            "cap": any(re.search(r"[A-Za-z]", w) and next(ch for ch in w if ch.isalpha()).isupper() for w in ws),
            "punct": any(not re.search(r"\w", w) or re.search(r"[()\[\]\"']", w) for w in ws)}


def items(t):
    return 1 + t.count(",") + len(re.findall(r"\b(dan|atau|serta)\b", t.lower()))


def tf1(a, b):
    return pair_scores(a or "", b or "")[1] if (a and b) else 0.0


def slots(ctx, c, k):
    """Words added / removed at each edge of candidate c relative to keep k."""
    out = {"add_l": [], "rem_l": [], "add_r": [], "rem_r": []}
    if k["s"] < 0:
        return out
    if c["s"] < k["s"]:
        out["add_l"] = TOK.findall(ctx[c["s"]:k["s"]])
    elif c["s"] > k["s"]:
        out["rem_l"] = TOK.findall(ctx[k["s"]:min(c["s"], k["e"])])
    if c["e"] > k["e"]:
        out["add_r"] = TOK.findall(ctx[k["e"]:c["e"]])
    elif c["e"] < k["e"]:
        out["rem_r"] = TOK.findall(ctx[max(c["e"], k["s"]):k["e"]])
    return out


def featurize(rec, cands):
    """One ordered feature dict per candidate. Uses no gold."""
    ctx, e, q = rec["ctx"], rec["e"], rec["q"]
    k = cands[0]
    qtoks = set(norm(q).split())
    ql = q.lower()
    p_of = defaultdict(float)
    rank_of = {}
    for r, c in enumerate(e["cands"], 1):
        n = norm(c["text"])
        p_of[n] = max(p_of[n], c["p"])
        rank_of.setdefault(n, r)
    rbest = e["cands"][0]["text"] if e["cands"] else ""
    kn = norm(k["text"])
    kw = k["text"].split()
    rows = []
    for c in cands:
        f = {}
        cn = norm(c["text"])
        cwords = c["text"].split()
        sl = slots(ctx, c, k)
        # length
        f["len_cand"] = len(cn.split())
        f["len_keep"] = len(kn.split())
        f["len_diff"] = f["len_cand"] - f["len_keep"]
        f["len_absdiff"] = abs(f["len_diff"])
        for s in sl:
            f[f"n_{s}"] = len(sl[s])
        # edit type
        for g in GENS:
            f[f"gen_{g}"] = float(g in c["gens"])
        # edge words, and the candidate's / keep's own outer words
        for s in sl:
            fl = cat_flags(sl[s])
            for ct in CATS:
                f[f"{s}_{ct}"] = float(fl[ct])
        for who, ws in (("cand", cwords), ("keep", kw)):
            ff, fl_ = cat_flags(ws[:1]), cat_flags(ws[-1:])
            for ct in ("approx", "lead", "num", "cap"):
                f[f"{who}_first_{ct}"] = float(ff[ct])
            for ct in ("unit", "num", "punct"):
                f[f"{who}_last_{ct}"] = float(fl_[ct])
        # list structure
        f["cand_comma"] = float("," in c["text"])
        f["cand_danatau"] = float(bool(re.search(r"\b(dan|atau|serta)\b", c["text"].lower())))
        f["cand_items"] = items(c["text"])
        f["keep_items"] = items(k["text"])
        f["items_diff"] = f["cand_items"] - f["keep_items"]
        # question
        for t in QTYPES:
            f[f"qt_{t}"] = float(rec["qt"] == t)
        for w in ("berapa", "kapan", "tahun", "kali"):
            f[f"q_{w}"] = float(bool(re.search(rf"\b{w}", ql)))
        ct = cn.split()
        f["qov_frac"] = sum(t in qtoks for t in ct) / len(ct) if ct else 0.0
        f["qov_added"] = sum(norm(w) in qtoks for s in ("add_l", "add_r") for w in sl[s] if norm(w))
        f["qov_removed"] = sum(norm(w) in qtoks for s in ("rem_l", "rem_r") for w in sl[s] if norm(w))
        # reader evidence
        f["p_cand"] = p_of.get(cn, 0.0)
        f["p_keep"] = p_of.get(kn, 0.0)
        f["p_diff"] = f["p_cand"] - f["p_keep"]
        f["p_best"] = e["p_best"]
        f["p_null"] = e["p_null"]
        f["rank_cand"] = float(rank_of.get(cn, 21))
        # agreement
        f["eq_rbest"] = float(cn == norm(rbest))
        f["eq_gmatch"] = float(bool(rec.get("g_match")) and cn == norm(rec["g_match"]))
        f["eq_gtrim"] = float(bool(rec.get("g_trim")) and cn == norm(rec["g_trim"]))
        f["keep_eq_rbest"] = float(kn == norm(rbest))
        f["keep_eq_gmatch"] = float(bool(rec.get("g_match")) and kn == norm(rec["g_match"]))
        f["f1_keep"] = tf1(c["text"], k["text"])
        f["f1_rbest"] = tf1(c["text"], rbest)
        f["f1_graw"] = tf1(c["text"], rec.get("g_raw"))
        f["keep_from_gemma"] = float(not rec["source"].startswith("span"))
        # segment
        f["seg_new"] = float(rec["seg"] == "new")
        rows.append(f)
    return rows


def group_of(name):
    if name.startswith(("len_", "n_add", "n_rem")):
        return "length"
    if name.startswith("gen_"):
        return "edit_type"
    if name.startswith(("add_", "rem_", "cand_first", "cand_last", "keep_first", "keep_last")):
        return CAT_GROUP[name.rsplit("_", 1)[1]]
    if name.startswith(("cand_comma", "cand_danatau", "cand_items", "keep_items", "items_diff")):
        return "list"
    if name.startswith(("qt_", "q_", "qov_")):
        return "question"
    if name.startswith(("p_", "rank_")):
        return "reader"
    if name.startswith(("eq_", "keep_eq", "f1_", "keep_from")):
        return "agreement"
    if name == "seg_new":
        return "segment"
    raise KeyError(name)


GROUPS = ["length", "edit_type", "approx", "unit", "lead", "other_edge", "list", "question", "reader", "agreement",
          "segment"]


def build_set(recs, with_gold):
    """Questions with a non-empty Pipeline 1 answer -> list of {rec, cands, X(list of dicts), sc(per cand)}."""
    qs, n_unloc = [], 0
    for r in recs:
        if not r["final"]:
            continue
        cands, ok = candidates(r)
        n_unloc += not ok
        item = {"id": r["id"], "rec": r, "cands": cands, "F": featurize(r, cands)}
        if with_gold:
            item["sc"] = [qscore(c["text"], r["golds"]) for c in cands]
        qs.append(item)
    return qs, n_unloc


def matrix(qs, names):
    X = np.array([[f[n] for n in names] for q in qs for f in q["F"]], dtype=float)
    qi = np.array([i for i, q in enumerate(qs) for _ in q["F"]])
    return X, qi


# ============================================================================= step 4: probes
PROBES = ["tree", "logreg", "lgbm", "logreg_seg"]
PROBE_DESC = {
    "tree": "rules probe: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)",
    "logreg": "classical probe: StandardScaler + LogisticRegression(C from {0.01, 0.1, 1} by inner 3-fold grouped "
              "CV log loss, max_iter=5000)",
    "lgbm": "classical probe 2: LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, random_state=0, "
            "n_jobs=1, deterministic=True)",
    "logreg_seg": "segment-interaction variant: logreg on [features, features x seg_new], C chosen as for logreg"}
ORDER = {p: i for i, p in enumerate(["tree", "logreg", "logreg_seg", "lgbm"])}  # tie-break: simpler first


def expand(X, names, probe):
    if probe != "logreg_seg":
        return X
    j = names.index("seg_new")
    return np.hstack([X, X * X[:, [j]]])


def make(probe, C=None):
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    if probe == "tree":
        return DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
    if probe == "lgbm":
        return LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, random_state=0, n_jobs=1,
                              deterministic=True, force_row_wise=True, verbose=-1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def gkf(n_splits):
    from sklearn.model_selection import GroupKFold
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=0)


def choose_C(probe, X, y, qi, qgroups, q_idx):
    """Inner grouped 3-fold CV log loss over the given questions."""
    if probe not in ("logreg", "logreg_seg"):
        return None
    from sklearn.metrics import log_loss
    best = None
    for C in CS:
        ll = []
        for tr, te in gkf(3).split(q_idx, groups=qgroups[q_idx]):
            rtr, rte = np.isin(qi, q_idx[tr]), np.isin(qi, q_idx[te])
            m = make(probe, C).fit(X[rtr], y[rtr])
            ll.append(log_loss(y[rte], m.predict_proba(X[rte])[:, 1], labels=[0, 1]))
        v = float(np.mean(ll))
        if best is None or v < best[1] - 1e-12:
            best = (C, v)
    return best[0]


def fit_one(probe, X, y, qi, qgroups, q_idx):
    C = choose_C(probe, X, y, qi, qgroups, q_idx)
    rows = np.isin(qi, q_idx)
    return make(probe, C).fit(X[rows], y[rows]), C


def decide(p, qi, n_q, theta):
    """Per question: index of the chosen candidate (0 = keep). Switch to the best other candidate only if its
    probability exceeds keep's by more than theta; ties keep the earlier candidate."""
    pick = np.zeros(n_q, dtype=int)
    starts = np.searchsorted(qi, np.arange(n_q))
    ends = np.append(starts[1:], len(qi))
    for i in range(n_q):
        pp = p[starts[i]:ends[i]]
        if len(pp) > 1:
            j = 1 + int(np.argmax(pp[1:]))
            if pp[j] > pp[0] + theta:
                pick[i] = j
    return pick


def boot(diff, ctxs, n_boot=N_BOOT):
    """Passage-clustered paired bootstrap of a mean difference (diff already x100). Returns mean, lo, hi."""
    grp = defaultdict(list)
    for d, c in zip(diff, ctxs):
        grp[c].append(d)
    sums = np.array([sum(v) for v in grp.values()])
    sizes = np.array([len(v) for v in grp.values()])
    idx = np.random.default_rng(0).integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)


def summarize(qs, pick):
    """Aggregates of a pick vector over a question set (needs q['sc'])."""
    base = np.array([q["sc"][0] for q in qs])
    new = np.array([q["sc"][j] for q, j in zip(qs, pick)])
    ch = pick != 0
    changed_text = np.array([norm(q["cands"][j]["text"]) != norm(q["cands"][0]["text"]) for q, j in zip(qs, pick)])
    d = boot(100 * (new[:, 2] - base[:, 2]), [q["rec"]["ctx"] for q in qs])
    return {"n": len(qs), "base": 100 * base.mean(0), "new": 100 * new.mean(0), "diff": d,
            "changed": int((ch & changed_text).sum()),
            "em_gain": int(((base[:, 0] == 0) & (new[:, 0] == 1)).sum()),
            "em_loss": int(((base[:, 0] == 1) & (new[:, 0] == 0)).sum()),
            "f1_only": int((ch & (base[:, 0] == new[:, 0]) & (base[:, 1] != new[:, 1])).sum())}


def parts(qs):
    return {"all": list(range(len(qs))),
            "IDK-MRC passages": [i for i, q in enumerate(qs) if q["rec"]["seg"] == "idk"],
            "student passages (new)": [i for i, q in enumerate(qs) if q["rec"]["seg"] == "new"],
            "ShiftDev": [i for i, q in enumerate(qs) if q["rec"]["split"].startswith("shift")]}


def load_cache():
    c = pickle.load(open(CACHE, "rb"))
    if c["match"] != c["n_test"]:
        raise SystemExit("GATE: rebuild did not match the submission")
    return c


def now_wib():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%Y-%m-%d %H:%M WIB")


def fmt_sum(name, s):
    d = s["diff"]
    return (f"| {name} | {s['n']} | {s['base'][2]:.2f} | {s['new'][2]:.2f} | {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] | "
            f"{s['new'][0] - s['base'][0]:+.2f} | {s['new'][1] - s['base'][1]:+.2f} | {s['changed']} | "
            f"{s['em_gain']} | {s['em_loss']} |")


SUM_HEAD = ["| part | n | Pipeline 1 | probe | diff [95% CI] | EM diff | F1 diff | changed | EM gained | EM lost |",
            "|---|---|---|---|---|---|---|---|---|---|"]


def cmd_fit(a):
    import joblib
    if PREREG.exists() or MODELS.exists():
        raise SystemExit("prereg/models already exist; the fit is frozen (delete them only to redo before scoring)")
    cache = load_cache()
    pool_recs = [r for r in cache["data"].values() if r["split"] in PRE and r["final"] and r["golds"]]
    qs, n_unloc = build_set(pool_recs, True)
    names = list(qs[0]["F"][0])
    X0, qi = matrix(qs, names)
    y = np.array([s[0] for q in qs for s in q["sc"]], dtype=int)
    qgroups = np.array([q["rec"]["ctx"] for q in qs])
    allq = np.arange(len(qs))
    folds = list(gkf(5).split(allq, groups=qgroups))
    oof, fold_models, Cs = {}, {}, {}
    for probe in PROBES:
        X = expand(X0, names, probe)
        p = np.zeros(len(y))
        fold_models[probe] = []
        for k, (tr, te) in enumerate(folds):
            m, C = fit_one(probe, X, y, qi, qgroups, allq[tr])
            rte = np.isin(qi, allq[te])
            p[rte] = m.predict_proba(X[rte])[:, 1]
            fold_models[probe].append((m, C, allq[te]))
        oof[probe] = p
        print(probe, "OOF done", flush=True)
    res, theta = {}, {}
    for probe in PROBES:
        tab = {}
        for t in THETAS:
            pick = decide(oof[probe], qi, len(qs), t)
            tab[t] = 100 * np.mean([q["sc"][j][2] for q, j in zip(qs, pick)])
        theta[probe] = max(THETAS, key=lambda t: (round(tab[t], 9), t))  # ties -> larger margin
        pick = decide(oof[probe], qi, len(qs), theta[probe])
        res[probe] = {"theta_scores": tab, "pick": pick,
                      "parts": {pn: summarize([qs[i] for i in ix], pick[ix]) for pn, ix in parts(qs).items() if ix}}
    gain_new = {p: res[p]["parts"]["student passages (new)"]["diff"][0] for p in PROBES}
    primary = max(PROBES, key=lambda p: (round(gain_new[p], 9), -ORDER[p]))
    # refit on the whole pool
    final, finalC = {}, {}
    for probe in PROBES:
        X = expand(X0, names, probe)
        final[probe], finalC[probe] = fit_one(probe, X, y, qi, qgroups, allq)
    oracle = 100 * np.mean([max(s[2] for s in q["sc"]) for q in qs])
    joblib.dump({"names": names, "models": final, "C": finalC, "theta": theta, "primary": primary,
                 "groups": {n: group_of(n) for n in names}}, MODELS)
    pickle.dump({"names": names, "qs": qs, "X0": X0, "qi": qi, "y": y, "folds": folds, "oof": oof,
                 "fold_models": fold_models, "res": res, "theta": theta, "primary": primary, "finalC": finalC,
                 "n_unloc": n_unloc, "oracle": oracle}, open(OOF, "wb"))

    ncand = [len(q["cands"]) for q in qs]
    gen_counts = Counter(g for q in qs for c in q["cands"][1:] for g in c["gens"])
    L = ["# 36 · mistake probe: pre-registration (written by mistake_probe.py fit before any test scoring)", "",
         f"Written {now_wib()}. Analysis only, not a submission. Test gold has not been read by this script.", "",
         "## Population and candidates", "",
         f"- Pool: questions of {', '.join(PRE)} whose Pipeline 1 answer is non-empty and whose gold is answerable: "
         f"{len(qs)} questions, {len(y)} candidates (mean {np.mean(ncand):.2f} per question, median "
         f"{np.median(ncand):.0f}, max {max(ncand)}); {n_unloc} answers could not be located in the passage "
         "(keep only).",
         "- Candidates (overlapping the current answer, substrings of the passage): keep; remove 1 or 2 words left or "
         "right; extend 1 or 2 words left or right without crossing a sentence end ('.', '?', '!' followed by space, "
         "or a newline); Gemma's matched (untrimmed) span and its trimmed form (on IDK-MRC passages without a Gemma "
         "answer, the trimmed span-extraction answer of experiment 18); every span-extraction top-20 candidate whose "
         "character range overlaps the answer. Edges are stripped of spaces and ',;:' (and '.!?' on the right). "
         "Deduplicated by character offsets, then by normalized text (generators merged; normalized duplicates of "
         "keep merge into keep).",
         "- Locating the current answer: exact match, else whitespace-flexible, else case-insensitive; among several "
         "occurrences, the one closest to the span-extraction model's best span (span-extraction answers) or to "
         "Gemma's matched span, itself located closest to the model's best span (Gemma answers).",
         f"- Generator counts over non-keep candidates (multi-labelled): {dict(gen_counts)}.", "",
         "## Features", "",
         f"{len(names)} features in {len(GROUPS)} groups (no gold at prediction time):", ""]
    for g in GROUPS:
        L.append(f"- {g}: {', '.join(n for n in names if group_of(n) == g)}")
    L += ["", "Label: 1 if the candidate is an exact match to any gold answer.", "",
          "## Models and selection", "",
          *[f"- {p}: {PROBE_DESC[p]}" for p in PROBES],
          "- Decision: switch from keep to the highest-scoring other candidate only if its probability exceeds keep's "
          f"by more than θ, θ from {THETAS} by out-of-fold mean question score over all pool questions (ties: larger "
          "θ).",
          "- Out-of-fold: GroupKFold(5, shuffle=True, random_state=0) grouped by passage text; C chosen inside each "
          "training fold (inner GroupKFold(3), same seed). Final models refit on the whole pool with C chosen by the "
          "same inner procedure on the whole pool.",
          "- Primary probe rule (fixed before test): the probe with the highest out-of-fold score gain on the student "
          "(new-segment) part of the pool (ShiftDev plus the student passages of the validation halves); ties go to "
          "the simpler probe (tree, logreg, logreg_seg, lgbm).", "",
          "## Selected values", "",
          "| probe | θ | C (final) | OOF score by θ |", "|---|---|---|---|"]
    for p in PROBES:
        L.append(f"| {p} | {theta[p]} | {finalC[p]} | " +
                 ", ".join(f"{t}: {v:.2f}" for t, v in res[p]["theta_scores"].items()) + " |")
    L += ["", f"**Primary probe: {primary}** (OOF gain on student passages: " +
          ", ".join(f"{p} {gain_new[p]:+.2f}" for p in PROBES) + ").", "",
          "## Out-of-fold results (pool; θ selected on the same OOF scores, so mildly optimistic)", ""]
    for p in PROBES:
        L += [f"### {p} (θ = {theta[p]})", "", *SUM_HEAD,
              *[fmt_sum(pn, s) for pn, s in res[p]["parts"].items()], ""]
    L += [f"Oracle on the pool (best candidate per question by gold): {oracle:.2f}, Pipeline 1 "
          f"{res[primary]['parts']['all']['base'][2]:.2f}.", "",
          "## Test scoring (run once, after this file)", "",
          "```sh", "PYTHONIOENCODING=utf-8 python experiments/36-test-analysis-route18/mistake_probe.py score-test",
          "PYTHONIOENCODING=utf-8 python experiments/36-test-analysis-route18/mistake_probe.py importance", "```", "",
          "score-test applies each frozen probe (models and θ above) to Pipeline 1's non-empty test answers and "
          "scores against test gold with the official scorer; it also reports an oracle over the same candidate "
          "set. importance computes OOF permutation importance per feature group and, for the primary probe, a "
          "drop-one-group refit on the pool with the same C and θ (no re-selection) re-scored on test.", ""]
    PREREG.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# ============================================================================= step 5: test scoring
def require_frozen():
    if not (PREREG.exists() and MODELS.exists() and OOF.exists()):
        raise SystemExit("prereg / frozen models missing: run `fit` first; test gold is not read before that")


def test_set(cache):
    recs = [r for r in cache["data"].values() if r["split"] == "official_test"]
    qs, n_unloc = build_set(recs, False)
    return recs, qs, n_unloc


def load_test_gold():
    return {g["id"]: g for g in jl(ROOT / "data/test/test_gold.jsonl")}


def apply_probe(fz, probe, qs, model=None, drop=None):
    names = fz["names"]
    X0, qi = matrix(qs, names)
    X = X0.copy()
    m = model or fz["models"][probe]
    p = m.predict_proba(expand(X, names, probe))[:, 1]
    return decide(p, qi, len(qs), fz["theta"][probe])


def edit_label(q, j):
    """Edit type and edge-word categories of the chosen candidate relative to keep."""
    c, k = q["cands"][j], q["cands"][0]
    sl = slots(q["rec"]["ctx"], c, k)
    gens = sorted(c["gens"] - {"keep"}, key=GENS.index)
    cats = []
    for s, lab in (("add_l", "added left"), ("rem_l", "removed left"), ("add_r", "added right"),
                   ("rem_r", "removed right")):
        if sl[s]:
            fl = cat_flags(sl[s])
            hit = [ct for ct in ("approx", "unit", "lead", "num", "punct", "func", "cap") if fl[ct]]
            cats.append(f"{lab}: {hit[0] if hit else 'content word'}")
    if items(c["text"]) < items(k["text"]) and sl["rem_r"]:
        cats.append("cut list tail")
    return gens[0] if gens else "keep", cats


def cmd_score_test(a):
    require_frozen()
    import joblib
    sys.path.insert(0, str(HERE))
    fz = joblib.load(MODELS)
    cache = load_cache()
    recs, qs, n_unloc = test_set(cache)
    picks = {p: apply_probe(fz, p, qs) for p in PROBES}   # frozen decisions, made before reading gold
    gold = load_test_gold()                                 # first and only read of test gold
    import error_types as ET
    p1 = {r["id"]: r["final"] for r in recs}
    golds = {i: [x["text"] for x in g["answers"]] for i, g in gold.items()}
    by_id = {q["id"]: q for q in qs}
    for q in qs:
        q["sc"] = [qscore(c["text"], golds[q["id"]]) for c in q["cands"]]

    def answers(pick):
        out = dict(p1)
        for q, j in zip(qs, pick):
            out[q["id"]] = q["cands"][j]["text"] if j else q["cands"][0]["text"]
        return out

    def score_all(ans, ids):
        s = np.array([qscore(ans[i], golds[i]) for i in ids])
        return s

    subsets = {"all": [r["id"] for r in recs], "IDK-MRC passages": [r["id"] for r in recs if r["seg"] == "idk"],
               "student passages": [r["id"] for r in recs if r["seg"] == "new"]}
    ctx = {r["id"]: r["ctx"] for r in recs}
    base_ans = p1
    oracle_pick = np.array([int(np.argmax([s[2] + 1e-9 * (j == 0) for j, s in enumerate(q["sc"])])) for q in qs])
    systems = {**{p: answers(picks[p]) for p in PROBES}, "oracle": answers(oracle_pick)}
    out = {"n_unloc": n_unloc, "n_q": len(qs), "cand_mean": float(np.mean([len(q["cands"]) for q in qs])),
           "primary": fz["primary"], "theta": fz["theta"], "rows": {}, "etypes": {}, "breakdown": {}}
    bs = {s: score_all(base_ans, ids) for s, ids in subsets.items()}
    out["base"] = {s: 100 * v.mean(0) for s, v in bs.items()}
    BLOSS = {"all": 10.44, "IDK-MRC passages": 4.37, "student passages": 6.07}
    for name, ans in systems.items():
        out["rows"][name] = {}
        for s, ids in subsets.items():
            ns = score_all(ans, ids)
            d = boot(100 * (ns[:, 2] - bs[s][:, 2]), [ctx[i] for i in ids])
            em0, em1 = bs[s][:, 0], ns[:, 0]
            chg = [norm(ans[i]) != norm(base_ans[i]) for i in ids]
            gain_lb = 100 * (ns[:, 2] - bs[s][:, 2]).sum() / len(subsets["all"])
            out["rows"][name][s] = {"score": 100 * ns.mean(0), "diff": d, "changed": int(sum(chg)),
                                    "became_exact": int(((em0 == 0) & (em1 == 1)).sum()),
                                    "lost_exact": int(((em0 == 1) & (em1 == 0)).sum()),
                                    "f1_only": int(sum(c and e0 == e1 for c, e0, e1 in zip(chg, em0, em1))),
                                    "gain_lb": gain_lb, "recovered": gain_lb / BLOSS[s]}
        out["etypes"][name] = {s: Counter(ET.etype(ans[i], gold[i]) for i in ids) for s, ids in subsets.items()}
    out["etypes"]["Pipeline 1"] = {s: Counter(ET.etype(base_ans[i], gold[i]) for i in ids)
                                   for s, ids in subsets.items()}
    # where the gain comes from: edit type and edge words of changed answers, per probe
    for p in PROBES + ["oracle"]:
        pk = picks[p] if p != "oracle" else oracle_pick
        by_gen, by_cat = defaultdict(lambda: [0, 0, 0, 0.0]), defaultdict(lambda: [0, 0, 0, 0.0])
        for q, j in zip(qs, pk):
            if not j or norm(q["cands"][j]["text"]) == norm(q["cands"][0]["text"]):
                continue
            gen, cats = edit_label(q, j)
            d = q["sc"][j][2] - q["sc"][0][2]
            fix, brk = int(q["sc"][0][0] == 0 and q["sc"][j][0] == 1), int(q["sc"][0][0] == 1 and q["sc"][j][0] == 0)
            for key, tab in ((gen, by_gen),) + tuple((c_, by_cat) for c_ in cats):
                t = tab[key]
                t[0] += 1
                t[1] += fix
                t[2] += brk
                t[3] += 100 * d / len(subsets["all"])
        out["breakdown"][p] = {"gen": dict(by_gen), "cat": dict(by_cat)}
    # private examples for the primary probe
    pp = fz["primary"]
    fixes, breaks = [], []
    for q, j in zip(qs, picks[pp]):
        if not j:
            continue
        if q["sc"][0][0] == 0 and q["sc"][j][0] == 1:
            fixes.append((q, j))
        elif q["sc"][0][0] == 1 and q["sc"][j][0] == 0:
            breaks.append((q, j))
    E = ["**Private: test questions, gold answers and predictions. Keep in work/ (gitignored); do not commit or "
         f"post.** Primary probe {pp}; analysis only.", ""]
    for lab, xs in (("Fixes (became exact)", fixes), ("Breaks (lost exactness)", breaks)):
        E += [f"## {lab}: {len(xs)} in total, first 5", "", "| segment | question | gold | before | after | edit |",
              "|---|---|---|---|---|---|"]
        for q, j in xs[:5]:
            gen, cats = edit_label(q, j)
            E.append(f"| {q['rec']['seg']} | {q['rec']['q']} | {' ‖ '.join(dict.fromkeys(golds[q['id']]))} | "
                     f"{q['cands'][0]['text']} | {q['cands'][j]['text']} | {gen}; {'; '.join(cats)} |".replace("\n", " "))
        E.append("")
    (WORK / "mistake_probe_examples.md").write_text("\n".join(E), encoding="utf-8")
    pickle.dump(out, open(WORK / "mistake_probe_test.pkl", "wb"))
    for name in systems:
        r = out["rows"][name]
        print(name, {s: (round(v["score"][2], 2), round(v["diff"][0], 2), v["changed"]) for s, v in r.items()})
    print("Pipeline 1", {s: round(v[2], 2) for s, v in out["base"].items()})


# ============================================================================= step 6: importance
def cmd_importance(a):
    require_frozen()
    import joblib
    fz = joblib.load(MODELS)
    o = pickle.load(open(OOF, "rb"))
    names, qs, X0, qi, y = o["names"], o["qs"], o["X0"], o["qi"], o["y"]
    rng = np.random.default_rng(0)
    perm = {}
    for probe in PROBES:
        base_pick = decide(o["oof"][probe], qi, len(qs), o["theta"][probe])
        base = np.mean([q["sc"][j][2] for q, j in zip(qs, base_pick)])
        perm[probe] = {}
        for g in GROUPS:
            cols = [k for k, n in enumerate(names) if group_of(n) == g]
            drops = []
            for _ in range(10):
                p = np.zeros(len(y))
                for m, C, te in o["fold_models"][probe]:
                    rte = np.where(np.isin(qi, te))[0]
                    X = X0[rte].copy()
                    X[:, cols] = X[rng.permutation(len(rte))][:, cols]
                    p[rte] = m.predict_proba(expand(X, names, probe))[:, 1]
                pk = decide(p, qi, len(qs), o["theta"][probe])
                drops.append(100 * (base - np.mean([q["sc"][j][2] for q, j in zip(qs, pk)])))
            perm[probe][g] = (float(np.mean(drops)), float(np.std(drops)))
        print(probe, "permutation done", flush=True)
    lr = fz["models"]["logreg"][-1].coef_[0]
    coefs = sorted(zip(names, lr), key=lambda x: -abs(x[1]))
    lg = fz["models"]["lgbm"].booster_.feature_importance(importance_type="gain")
    gains = sorted(zip(names, lg), key=lambda x: -x[1])
    from sklearn.tree import export_text
    tree_txt = export_text(fz["models"]["tree"], feature_names=names, show_weights=True)
    # test gain attribution for the primary probe: drop one group, refit with the same C and θ, re-score test
    cache = load_cache()
    recs, tq, _ = test_set(cache)
    gold = load_test_gold()
    golds = {i: [x["text"] for x in g["answers"]] for i, g in gold.items()}
    for q in tq:
        q["sc"] = [qscore(c["text"], golds[q["id"]]) for c in q["cands"]]
    pp, C, th = fz["primary"], fz["C"][fz["primary"]], fz["theta"][fz["primary"]]
    Xt0, qit = matrix(tq, names)

    def test_gain(keep_cols):
        Xp = expand(X0[:, keep_cols], [names[k] for k in keep_cols], pp)
        m = make(pp, C).fit(Xp, y)
        p = m.predict_proba(expand(Xt0[:, keep_cols], [names[k] for k in keep_cols], pp))[:, 1]
        pk = decide(p, qit, len(tq), th)
        return 100 * sum(q["sc"][j][2] - q["sc"][0][2] for q, j in zip(tq, pk)) / len(recs)

    allc = list(range(len(names)))
    full = test_gain(allc)
    attr = {}
    for g in GROUPS:
        if g == "segment" and pp == "logreg_seg":
            attr[g] = None  # the interaction needs seg_new
            continue
        attr[g] = test_gain([k for k in allc if group_of(names[k]) != g]) - full
    pickle.dump({"perm": perm, "coefs": coefs, "gains": gains, "tree": tree_txt, "attr": attr, "full": full,
                 "primary": pp}, open(WORK / "mistake_probe_importance.pkl", "wb"))
    print(tree_txt)
    print("perm", perm)
    print("attr", full, attr)


# ============================================================================= report (aggregates only)
def cmd_report(a):
    cache = load_cache()
    o = pickle.load(open(OOF, "rb"))
    t = pickle.load(open(WORK / "mistake_probe_test.pkl", "rb"))
    imp = pickle.load(open(WORK / "mistake_probe_importance.pkl", "rb"))
    pp = o["primary"]
    order = [pp] + [p for p in PROBES if p != pp]
    per = cache["per_split"]
    L = ["# 36 · mistake probe: can a classical model refine Pipeline 1's answer boundaries? "
         "(written by mistake_probe.py report)", "",
         "Analysis only, not a submission. Pre-registration: `mistake_probe_prereg.md`. Score = (EM+F1)/2.", "",
         "## Question", "",
         "Pipeline 1 loses 10.44 points on test to boundary errors (answer overlaps the gold but is not exact). Could "
         "a rule-based or classical model, fitted only on pre-gold data (val_tune, val_report, shift_dev_tune, "
         "shift_dev_report), re-choose the boundary of Pipeline 1's non-empty answers using features tied to the "
         "IDK-MRC vs student annotation differences, how much of the loss would it recover, and which features "
         "carry the gain?", "",
         "## Rebuild check", "",
         f"Pipeline 1 rebuilt from the frozen selections of experiments 11, 12, 17 and 18 reproduces "
         f"{cache['match']}/{cache['n_test']} submitted test answers. Rebuilt pre-gold scores (the experiment 18 "
         "chooser and the experiment 17 selections are in-sample on val_tune):", "",
         "| split | part | n | EM | F1 | score |", "|---|---|---|---|---|---|"]
    for (s, p), v in per.items():
        L.append(f"| {s} | {p} | {v[0]} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} |")
    qs = o["qs"]
    ncand = [len(q["cands"]) for q in qs]
    L += ["", "## Candidate set", "",
          f"Pool: {len(qs)} pre-gold questions with a non-empty Pipeline 1 answer and answerable gold, "
          f"{len(o['y'])} candidates (mean {np.mean(ncand):.2f}, median {np.median(ncand):.0f}). Test: {t['n_q']} "
          f"non-empty answers, mean {t['cand_mean']:.2f} candidates; {t['n_unloc']} test answers and "
          f"{o['n_unloc']} pool answers could not be located in the passage. Generators: keep, remove or add 1 to 2 "
          "words at either edge (no crossing of a sentence end), Gemma's matched and trimmed spans, and overlapping "
          "span-extraction top-20 candidates (details in the pre-registration).", "",
          "## Features", "",
          f"{len(o['names'])} features in {len(GROUPS)} groups: " + ", ".join(
              f"{g} ({sum(group_of(n) == g for n in o['names'])})" for g in GROUPS) +
          ". Edge-word groups flag whether a word added or removed at each edge (and the candidate's and current "
          "answer's outer words) is an approximation word, a unit word, a lead word or preposition, or another "
          "class (function word, number, capitalised word, punctuation).", "",
          "## Out-of-fold results (pre-gold pool)", "",
          "| probe | θ | C | all: diff [95% CI] | IDK-MRC passages | student passages | ShiftDev only |",
          "|---|---|---|---|---|---|---|"]
    for p in order:
        r = o["res"][p]["parts"]
        f = lambda k: f"{r[k]['diff'][0]:+.2f} [{r[k]['diff'][1]:.2f}, {r[k]['diff'][2]:.2f}]"  # noqa: E731
        L.append(f"| {p}{' (primary)' if p == pp else ''} | {o['theta'][p]} | {o['finalC'][p]} | {f('all')} | "
                 f"{f('IDK-MRC passages')} | {f('student passages (new)')} | {f('ShiftDev')} |")
    r = o["res"][pp]["parts"]
    L += ["", f"Primary probe ({pp}) in detail:", "", *SUM_HEAD, *[fmt_sum(k, v) for k, v in r.items()], "",
          f"Pool Pipeline 1 score {r['all']['base'][2]:.2f}; oracle over the candidate set {o['oracle']:.2f}.", "",
          "## Test results", "",
          f"Pipeline 1: all {t['base']['all'][2]:.2f} (EM {t['base']['all'][0]:.2f}, F1 {t['base']['all'][1]:.2f}), "
          f"IDK-MRC passages {t['base']['IDK-MRC passages'][2]:.2f}, student passages "
          f"{t['base']['student passages'][2]:.2f}.", "",
          "| system | subset | score | EM | F1 | diff [95% CI] | changed | became exact | lost exact | F1 only | "
          "share of boundary loss |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in order + ["oracle"]:
        for s, v in t["rows"][p].items():
            d = v["diff"]
            lab = f"{p} (primary)" if p == pp else ("oracle (uses gold, upper bound)" if p == "oracle" else p)
            L.append(f"| {lab} | {s} | {v['score'][2]:.2f} | {v['score'][0]:.2f} | {v['score'][1]:.2f} | "
                     f"{d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}] | {v['changed']} | {v['became_exact']} | "
                     f"{v['lost_exact']} | {v['f1_only']} | {100 * v['recovered']:.2f}% |")
    L += ["", "Share of boundary loss = points gained on the leaderboard scale ÷ the boundary loss (10.44 all, 4.37 "
          "IDK-MRC passages, 6.07 student passages, from `error_impact.md`).", "",
          "### Error types before and after (all 1,935 questions)", "",
          "| error type | Pipeline 1 | " + " | ".join(order) + " | oracle |", "|---|---" + "|---" * (len(order) + 1) + "|"]
    for et, lab in [(x, x) for x in ("exact", "too long (contains gold)", "too short (inside gold)",
                                     "shifted (partial overlap)", "wrong span", "abstained on answerable",
                                     "answered unanswerable")]:
        L.append(f"| {lab} | {t['etypes']['Pipeline 1']['all'][et]} | " +
                 " | ".join(str(t["etypes"][p]["all"][et]) for p in order) + f" | {t['etypes']['oracle']['all'][et]} |")
    L += ["", "The two abstention-type error counts cannot change (empty and non-empty answers are never swapped). "
          "Wrong-span counts can move in both directions: an overlapping candidate may reach the gold from a wrong "
          "span, and a boundary edit may lose all overlap with the gold.", "",
          "## Oracle", "",
          f"Choosing the best candidate per question with gold gives {t['rows']['oracle']['all']['score'][2]:.2f} "
          f"on test ({t['rows']['oracle']['all']['diff'][0]:+.2f}, "
          f"{100 * t['rows']['oracle']['all']['recovered']:.2f}% of the boundary loss).", "",
          "## Feature importance and gain attribution", "",
          "OOF permutation importance (drop in pool score, points, mean ± SD over 10 repeats):", "",
          "| group | " + " | ".join(order) + " |", "|---" + "|---" * len(order) + "|"]
    for g in sorted(GROUPS, key=lambda g: -imp["perm"][pp][g][0]):
        L.append(f"| {g} | " + " | ".join(f"{imp['perm'][p][g][0]:.2f} ± {imp['perm'][p][g][1]:.2f}" for p in order)
                 + " |")
    L += ["", "Logistic regression, largest standardised coefficients (whole pool): " +
          ", ".join(f"{n} {c:+.2f}" for n, c in imp["coefs"][:12]) + ".", "",
          "LightGBM, largest gain importances: " + ", ".join(f"{n} {v:.0f}" for n, v in imp["gains"][:12]) + ".", "",
          f"Test gain attribution for the primary probe ({pp}; refit without one group, same C and θ): full refit "
          f"gain {imp['full']:+.2f} points.", "", "| dropped group | Δ test score |", "|---|---|"]
    for g, v in sorted(imp["attr"].items(), key=lambda x: (x[1] is None, x[1] if x[1] is not None else 0)):
        L.append(f"| {g} | {'n/a' if v is None else f'{v:+.2f}'} |")
    for p in (pp, "oracle"):
        b = t["breakdown"][p]
        L += ["", f"Changed test answers of {p} by edit type and edge words (count, became exact, lost exactness, "
              "score points on the leaderboard scale):", "", "| edit | n | became exact | lost exact | points |",
              "|---|---|---|---|---|"]
        for k, v in sorted(b["gen"].items(), key=lambda x: -x[1][0]):
            L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]:+.2f} |")
        for k, v in sorted(b["cat"].items(), key=lambda x: -x[1][0]):
            L.append(f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]:+.2f} |")
    L += ["", "Rules tree (whole pool; class weights per leaf = [not exact, exact]):", "", "```", imp["tree"], "```",
          "", "## Limitations", "", "TBD", "", "## Conclusion", "", "TBD", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", REPORT.relative_to(ROOT))


CMDS = {"rebuild": cmd_rebuild, "fit": cmd_fit, "score-test": cmd_score_test, "importance": cmd_importance,
        "report": cmd_report}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(CMDS))
    a = ap.parse_args()
    CMDS[a.cmd](a)
