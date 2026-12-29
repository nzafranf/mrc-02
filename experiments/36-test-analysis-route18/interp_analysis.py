"""Join the Kaggle interpretability outputs (kaggle_interp/run.py) with test gold and the culture-salient lexicon.

Analysis only, not a submission. Test gold is read for analysis only. Inputs in work/interp/ (gitignored):
logits_seed{13,42,87}.pkl.gz, lens_seed13.pkl.gz, ig_seed13.pkl.gz, check.json.

1. Re-decode check against experiment 09's saved predictions.
2. Integrated gradients (seed 13, best window): share of absolute attribution per passage word, culture-salient vs
   other content words; inside vs outside the gold span; and on the question.
3. Logit lens (seed 13): per layer, softmax probability of the gold start and end token within the window, and the
   layer from which the final start/end argmax stays fixed; culture-salient answers vs others.
4. Final-layer gold-boundary probability per seed (robustness of 3 across seeds).

  python experiments/36-test-analysis-route18/interp_analysis.py
"""
import gzip
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import culture_tokens as CT  # noqa: E402
import mistake_probe as MP  # noqa: E402

IN = HERE / "work" / "interp"
OUT = HERE / "analysis" / "interp.md"
N_BOOT = 5000


def load(name):
    with gzip.open(IN / name, "rb") as f:
        return pickle.load(f)


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def wclass(w, lex):
    n = MP.norm(w)
    if not n or not any(ch.isalpha() for ch in n):
        return "other"
    toks = n.split()
    if any(t in lex for t in toks):
        return "culture"
    if all(t in CT.FUNC or len(t) <= 2 for t in toks):
        return "function"
    return "content"


def gold_char_span(ctx, golds):
    """First occurrence of the first gold answer found in the passage (answer_start is not in test_gold here)."""
    for g in golds:
        i = ctx.find(g)
        if i >= 0:
            return i, i + len(g)
    return None


def tok_span(offs, seq, s, e):
    st = en = None
    for t, (o, p) in enumerate(zip(offs, seq)):
        if p != 1 or o[1] <= o[0]:
            continue
        if st is None and o[0] <= s < o[1] or (st is None and o[0] >= s and o[1] <= e):
            st = t
        if o[0] < e <= o[1] or (o[0] >= s and o[1] <= e):
            en = t
    return (st, en) if st is not None and en is not None and en >= st else None


def softmax_ctx(v, seq):
    m = np.array([p == 1 for p in seq[:len(v)]])
    x = np.where(m, v.astype(np.float64), -np.inf)
    x = np.exp(x - x.max())
    return x / x.sum()


def boot_gap(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT)]
    return a.mean() - b.mean(), np.percentile(g, 2.5), np.percentile(g, 97.5)


def main():
    rng = np.random.default_rng(0)
    lex = set(json.load(open(HERE / "work/culture_lexicon.json", encoding="utf-8"))["z"])
    alt, out = CT.alt_lexicon(), OUT
    if alt:  # --tiers T1,T3: curated list instead of the z-based one
        lex, out = alt[0], OUT.with_name(f"interp_{alt[1]}.md")
    rows = {r["id"]: r for r in jl(ROOT / "data/processed/official_test.jsonl")}
    seg = {r["id"]: r["segment"] for r in jl(ROOT / "data/processed/official_test_segments.jsonl")}
    gold = {g["id"]: [a["text"] for a in g["answers"]] for g in jl(ROOT / "data/test/test_gold.jsonl")}
    check = json.load(open(IN / "check.json"))
    ig = load("ig_seed13.pkl.gz")
    lens = load("lens_seed13.pkl.gz")
    logits = {s: load(f"logits_seed{s}.pkl.gz") for s in (13, 42, 87)}
    L = ["# 36 · interpretability of the span-extraction model (written by interp_analysis.py)", "",
         "Analysis only, not a submission. Kaggle kernel `pbm-mrc-36-interp` (inference only, no gold on Kaggle); "
         "test gold and the culture-salient lexicon (`culture_tokens.md`) joined locally.", "",
         "## 1. Re-decode check", "", "| seed | compared | top span identical to experiment 09 |", "|---|---|---|"]
    for s, c in check.items():
        L.append(f"| {s} | {c['compared']} | {c['agree_top_span']} ({100 * c['agree_top_span'] / max(1, c['compared']):.1f}%) |")

    # 2. IG
    per = []  # per question
    for i, d in ig.items():
        r = rows[i]
        g = gold[i]
        gs = gold_char_span(r["context"], g) if g else None
        tot = sum(abs(w[3]) for w in d["words"]) or 1.0
        rec = {"id": i, "seg": seg[i], "share": defaultdict(float), "n": defaultdict(int),
               "q_share": 0.0, "in_gold": defaultdict(list), "cult_ans": bool(g) and any(
                   t in lex for a in g for t in MP.norm(a).split())}
        for p, s0, e0, a, _ in d["words"]:
            text = r["question"] if p == 0 else r["context"]
            if p == 0:
                rec["q_share"] += abs(a) / tot
                continue
            c = wclass(text[s0:e0], lex)
            rec["share"][c] += abs(a) / tot
            rec["n"][c] += 1
            if gs:
                inside = s0 < gs[1] and e0 > gs[0]
                rec["in_gold"][(c, inside)].append(abs(a) / tot)
        per.append(rec)
    L += ["", "## 2. Integrated gradients (seed 13, best window)", "",
          "Attribution of (start logit + end logit) of the model's chosen span to each word, 16-step integrated "
          "gradients from a `<pad>` baseline. Shares are of the absolute attribution in the window; per-word = "
          "share divided by the number of such words, averaged over questions.", "",
          "| segment | n | question share | passage culture-salient: per word | passage other content: per word | "
          "function words: per word | culture / content ratio |", "|---|---|---|---|---|---|---|"]
    for sn, f in (("all", lambda x: True), ("IDK-MRC passages", lambda x: x["seg"] == "idk"),
                  ("student passages", lambda x: x["seg"] != "idk")):
        rs = [x for x in per if f(x)]
        pw = {c: [x["share"][c] / x["n"][c] for x in rs if x["n"][c]] for c in ("culture", "content", "function")}
        L.append(f"| {sn} | {len(rs)} | {np.mean([x['q_share'] for x in rs]):.3f} | {np.mean(pw['culture']):.4f} | "
                 f"{np.mean(pw['content']):.4f} | {np.mean(pw['function']):.4f} | "
                 f"{np.mean(pw['culture']) / np.mean(pw['content']):.2f} |")
    L += ["", "Inside the gold span vs outside (answerable questions whose gold text is found in the passage), "
          "mean per-word share:", "", "| segment | culture inside | content inside | culture outside | content outside |",
          "|---|---|---|---|---|"]
    for sn, f in (("IDK-MRC passages", lambda x: x["seg"] == "idk"), ("student passages", lambda x: x["seg"] != "idk")):
        rs = [x for x in per if f(x)]
        m = lambda k: np.mean([v for x in rs for v in x["in_gold"][k]] or [np.nan])  # noqa: E731
        L.append(f"| {sn} | {m(('culture', True)):.4f} | {m(('content', True)):.4f} | {m(('culture', False)):.4f} | "
                 f"{m(('content', False)):.4f} |")

    # 3. logit lens with gold
    lay = defaultdict(lambda: defaultdict(list))
    commit = defaultdict(list)
    final_p = defaultdict(lambda: defaultdict(list))
    by_len = defaultdict(list)
    for i, d in lens.items():
        g = gold[i]
        if not g:
            continue
        r = rows[i]
        gs = gold_char_span(r["context"], g)
        if not gs:
            continue
        lg = logits[13][i]
        w = d["win"]
        offs, seq = lg["offsets"][w], lg["seq"][w]
        ts = tok_span(offs, seq, *gs)
        if not ts:
            continue
        key = (seg[i], any(t in lex for a in g for t in MP.norm(a).split()))
        ps, pe = [], []
        for layer in range(d["start"].shape[0]):
            ps.append(softmax_ctx(d["start"][layer], seq)[ts[0]])
            pe.append(softmax_ctx(d["end"][layer], seq)[ts[1]])
        lay[key]["s"].append(ps)
        lay[key]["e"].append(pe)
        am = [int(np.argmax(np.where([p == 1 for p in seq[:d["start"].shape[1]]], d["start"][k].astype(np.float32), -1e9)))
              for k in range(d["start"].shape[0])]
        c = len(am) - 1
        while c > 0 and am[c - 1] == am[-1]:
            c -= 1
        commit[key].append(c)
        for s in (13, 42, 87):
            ls = logits[s][i]
            # best window of this seed may differ; use seed 13's window for comparability
            final_p[key][s].append(float(softmax_ctx(ls["start"][w], seq)[ts[0]] * softmax_ctx(ls["end"][w], seq)[ts[1]]))
        n = len(MP.norm(r["context"][gs[0]:gs[1]]).split())
        b = "1" if n == 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"
        by_len[(seg[i], key[1], b)].append(final_p[key][13][-1])
        by_len[(seg[i], key[1], "words")].append(n)
    nl = len(next(iter(lens.values()))["start"])
    show = [0, 4, 8, 12, 16, 18, 20, 22, 23, 24][: nl]
    L += ["", "## 3. Logit lens (seed 13): where the gold boundary emerges", "",
          "Span head applied to every layer's hidden states (layer 0 = embeddings, 24 = final). Mean softmax "
          "probability of the gold start token over the window's passage tokens, answerable questions whose gold "
          "text is found in the passage.", "",
          "| segment | answer has culture word | n | " + " | ".join(f"L{k}" for k in show) + " | commit layer |",
          "|---|---|---|" + "---|" * (len(show) + 1)]
    for key in sorted(lay):
        a = np.array(lay[key]["s"])
        L.append(f"| {'IDK-MRC' if key[0] == 'idk' else 'student'} | {'yes' if key[1] else 'no'} | {len(a)} | " +
                 " | ".join(f"{a[:, k].mean():.3f}" for k in show) + f" | {np.mean(commit[key]):.1f} |")
    L += ["", "Same for the gold end token:", "", "| segment | culture | " + " | ".join(f"L{k}" for k in show) + " |",
          "|---|---|" + "---|" * len(show)]
    for key in sorted(lay):
        a = np.array(lay[key]["e"])
        L.append(f"| {'IDK-MRC' if key[0] == 'idk' else 'student'} | {'yes' if key[1] else 'no'} | " +
                 " | ".join(f"{a[:, k].mean():.3f}" for k in show) + " |")
    L += ["", "Commit layer = first layer from which the start argmax equals the final layer's and stays fixed.", "",
          "## 4. Final-layer probability of the exact gold span, per seed", "",
          "P(start = gold start) × P(end = gold end) within seed 13's best window; gap = culture − other with 95% CI.",
          "", "| segment | seed | culture | other | gap [95% CI] |", "|---|---|---|---|---|"]
    for sg in ("new", "idk"):
        for s in (13, 42, 87):
            a, b = final_p[(sg, True)][s], final_p[(sg, False)][s]
            if a and b:
                d_, lo, hi = boot_gap(a, b, rng)
                L.append(f"| {'student' if sg == 'new' else 'IDK-MRC'} | {s} | {np.mean(a):.3f} | {np.mean(b):.3f} | "
                         f"{d_:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L += ["", "## 5. Length check", "",
          "Answers with a culture-salient word are longer, so section 4 is partly a length effect. Seed 13, exact "
          "gold-span probability by gold length in words:", "",
          "| segment | mean words: culture / other | length | culture: n, p | other: n, p | gap |", "|---|---|---|---|---|---|"]
    for sg in ("new", "idk"):
        mw = f"{np.mean(by_len[(sg, True, 'words')]):.1f} / {np.mean(by_len[(sg, False, 'words')]):.1f}"
        for b in ("1", "2-3", "4-6", "7+"):
            a, o = by_len[(sg, True, b)], by_len[(sg, False, b)]
            if a and o:
                L.append(f"| {'student' if sg == 'new' else 'IDK-MRC'} | {mw} | {b} | {len(a)}, {np.mean(a):.3f} | "
                         f"{len(o)}, {np.mean(o):.3f} | {np.mean(a) - np.mean(o):+.3f} |")
    if alt:
        L[0] += f" · culture = curated tiers {alt[1]} ({len(lex)} words, work/culture_core.json)"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
