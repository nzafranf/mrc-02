"""Where is the gold among the mistake probe's boundary candidates, and how close are the candidates to it?

Analysis only, not a submission. Reuses the candidate sets of mistake_probe.py (Pipeline 1's non-empty answers,
edits of +/-1-2 words at either edge, overlapping span-extraction top-20 spans, Gemma's matched/trimmed spans) and the
frozen probe models. Test gold is read for analysis only; nothing here selects or changes a model.

For every question with a non-empty Pipeline 1 answer and an answerable gold:
- per candidate: official (EM+F1)/2 against the gold, token-count cosine and character-trigram cosine to the closest
  gold answer (both on the scorer's normalised text);
- "gold present" = some candidate is an exact match after normalisation;
- rank of the first exact candidate under four orderings: the frozen LightGBM probe probability (OOF on the pre-gold
  pool), span-extraction model probability (candidates outside its top-20 rank last), cosine to Pipeline 1's own
  answer, and the generator order (keep first).

  python experiments/36-test-analysis-route18/candidate_rank.py
"""
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mistake_probe as MP  # noqa: E402

OUT = HERE / "analysis" / "candidate_rank.md"
BUCKETS = ["1", "2", "3", "4-5", "6-10", ">10", "absent"]


def ntoks(s):
    return MP.norm(s).split()


def cos_counts(a, b):
    if not a or not b:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    dot = sum(ca[k] * cb[k] for k in ca)
    return dot / math.sqrt(sum(v * v for v in ca.values()) * sum(v * v for v in cb.values()))


def tri(s):
    s = f" {MP.norm(s)} "
    return [s[i:i + 3] for i in range(len(s) - 2)]


def bucket(r):
    if r is None:
        return "absent"
    return {1: "1", 2: "2", 3: "3"}.get(r, "4-5" if r <= 5 else "6-10" if r <= 10 else ">10")


def rank_of(order_scores, exact):
    """1-based rank of the first exact candidate when sorted by score descending (stable: generator order on ties)."""
    idx = sorted(range(len(exact)), key=lambda j: (-order_scores[j], j))
    for r, j in enumerate(idx, 1):
        if exact[j]:
            return r
    return None


def analyse(qs, probs, golds):
    rows = []
    off = 0
    for q in qs:
        n = len(q["cands"])
        p = probs[off:off + n]
        off += n
        g = golds[q["id"]]
        if not g:
            continue
        rec, cands = q["rec"], q["cands"]
        sc = [MP.qscore(c["text"], g)[2] for c in cands]
        exact = [MP.qscore(c["text"], g)[0] == 1 for c in cands]
        gt = [ntoks(x) for x in g]
        gtri = [tri(x) for x in g]
        tc = [max(cos_counts(ntoks(c["text"]), t) for t in gt) for c in cands]
        cc = [max(cos_counts(tri(c["text"]), t) for t in gtri) for c in cands]
        rp = {(x["start"], x["end"]): x["p"] for x in rec["e"]["cands"]}
        reader = []
        for c in cands:
            s, e = MP.clean(rec["ctx"], c["s"], c["e"]) if c["s"] >= 0 else (-1, -1)
            reader.append(max(rp.get((c["s"], c["e"]), -1.0), rp.get((s, e), -1.0)))
        kt = ntoks(cands[0]["text"])
        to_keep = [cos_counts(ntoks(c["text"]), kt) for c in cands]
        gen = [-j for j in range(n)]
        rows.append({
            "id": q["id"], "seg": rec["seg"], "n": n, "exact": exact, "sc": sc, "tc": tc, "cc": cc,
            "rank": {"probe": rank_of(list(p), exact), "reader": rank_of(reader, exact),
                     "cos_to_P1": rank_of(to_keep, exact), "generator (keep first)": rank_of(gen, exact)},
            "best": int(np.argmax(sc))})
    return rows


def tables(rows, title):
    L = [f"### {title}", ""]
    for seg_name, f in (("all", lambda r: True), ("IDK-MRC passages", lambda r: r["seg"] == "idk"),
                        ("student passages", lambda r: r["seg"] != "idk")):
        rs = [r for r in rows if f(r)]
        n = len(rs)
        pres = sum(any(r["exact"]) for r in rs)
        keep_ex = sum(r["exact"][0] for r in rs)
        L += [f"**{seg_name}** (n = {n}; Pipeline 1 already exact {keep_ex} = {100 * keep_ex / n:.1f}%; "
              f"gold among candidates {pres} = {100 * pres / n:.1f}%; mean candidates "
              f"{np.mean([r['n'] for r in rs]):.1f})", "",
              "| ordering | " + " | ".join(f"rank {b}" if b != "absent" else "absent" for b in BUCKETS) +
              " | mean rank (present) |", "|---" * (len(BUCKETS) + 2) + "|"]
        for o in rs[0]["rank"]:
            c = Counter(bucket(r["rank"][o]) for r in rs)
            pr = [r["rank"][o] for r in rs if r["rank"][o]]
            L.append(f"| {o} | " + " | ".join(f"{c[b]} ({100 * c[b] / n:.1f}%)" for b in BUCKETS) +
                     f" | {np.mean(pr):.2f} |")
        L.append("")
    # similarity of the kept answer, the best candidate and the others, wrong Pipeline 1 answers only
    L += ["Cosine to the closest gold answer, questions where Pipeline 1's answer is not exact (mean / median):", "",
          "| subset | n | P1 answer: token | P1 answer: char-3 | best candidate: token | best: char-3 | "
          "other candidates: token | others: char-3 | P1 answer is the closest candidate |", "|---" * 9 + "|"]
    for seg_name, f in (("all", lambda r: True), ("IDK-MRC passages", lambda r: r["seg"] == "idk"),
                        ("student passages", lambda r: r["seg"] != "idk")):
        rs = [r for r in rows if f(r) and not r["exact"][0]]
        if not rs:
            continue
        kt, kc = [r["tc"][0] for r in rs], [r["cc"][0] for r in rs]
        bt, bc = [r["tc"][r["best"]] for r in rs], [r["cc"][r["best"]] for r in rs]
        ot = [x for r in rs for j, x in enumerate(r["tc"]) if j not in (0, r["best"])]
        oc = [x for r in rs for j, x in enumerate(r["cc"]) if j not in (0, r["best"])]
        closest = sum(r["tc"][0] >= max(r["tc"]) - 1e-12 for r in rs)
        fm = lambda v: f"{np.mean(v):.3f} / {np.median(v):.3f}"  # noqa: E731
        L.append(f"| {seg_name} | {len(rs)} | {fm(kt)} | {fm(kc)} | {fm(bt)} | {fm(bc)} | {fm(ot)} | {fm(oc)} | "
                 f"{closest} ({100 * closest / len(rs):.1f}%) |")
    # histogram of P1-answer token cosine, wrong answers, present vs absent
    edges = [0, .2, .4, .6, .8, .9, 1.0001]
    L += ["", "Pipeline 1 answer's token cosine to the gold, non-exact answers, by whether the gold is among the "
          "candidates:", "", "| cosine | " + " | ".join(f"[{edges[i]:.1f}, {min(edges[i + 1], 1):.1f}"
                                                         f"{']' if i == len(edges) - 2 else ')'}"
                                                         for i in range(len(edges) - 1)) + " |",
          "|---" * len(edges) + "|"]
    for lab, f in (("gold present", lambda r: any(r["exact"])), ("gold absent", lambda r: not any(r["exact"]))):
        v = np.array([r["tc"][0] for r in rows if not r["exact"][0] and f(r)])
        h = np.histogram(v, bins=edges)[0]
        L.append(f"| {lab} (n = {len(v)}) | " + " | ".join(str(x) for x in h) + " |")
    L.append("")
    return L


def main():
    import joblib
    fz = joblib.load(MP.MODELS)
    names = fz["names"]
    cache = MP.load_cache()
    # test
    recs, qs, _ = MP.test_set(cache)
    X, _ = MP.matrix(qs, names)
    pt = fz["models"]["lgbm"].predict_proba(X)[:, 1]
    gold = MP.load_test_gold()
    golds = {i: [x["text"] for x in g["answers"]] for i, g in gold.items()}
    test_rows = analyse(qs, pt, golds)
    # pre-gold pool with OOF probabilities
    oof = pickle.load(open(MP.OOF, "rb"))
    pqs = oof["qs"]
    assert sum(len(q["cands"]) for q in pqs) == len(oof["qi"])
    pool_rows = analyse(pqs, oof["oof"]["lgbm"], {q["id"]: q["rec"]["golds"] for q in pqs})

    L = ["# 36 · candidate rank: where is the gold among the boundary candidates? (written by candidate_rank.py)", "",
         "Analysis only, not a submission. Candidates are the mistake probe's (see `mistake_probe.md`); test gold is "
         "read for analysis only. Questions: non-empty Pipeline 1 answer and answerable gold (unanswerable-gold "
         "questions have no gold span to rank).", "",
         "Orderings: **probe** = frozen LightGBM probability that a candidate is exact (test) or its out-of-fold "
         "probability (pool); **reader** = span-extraction model probability, candidates outside its top-20 last; "
         "**cos_to_P1** = token cosine to Pipeline 1's own answer (keep ranks first); **generator** = keep, then "
         "candidates sorted by offset. Rank = position of the first exact candidate. Cosine is over the scorer's "
         "normalised text: token counts and character trigrams, maximum over gold answers.", "",
         "## Test", ""]
    L += tables(test_rows, f"Test ({len(test_rows)} questions)")
    L += ["## Pre-gold pool (val_tune, val_report, ShiftDev)", ""]
    L += tables(pool_rows, f"Pool ({len(pool_rows)} questions)")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
