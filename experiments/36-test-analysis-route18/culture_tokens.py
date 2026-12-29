"""Culture-salient tokens: which words mark the student (culture-rich) passages, and how do Pipeline 1's parts handle
questions whose answers contain them?

Analysis only, not a submission. No model is trained or selected; test gold is read for analysis only.

1. Lexicon. Unique passages of the student segment (val_tune + val_report + official_test, segment "new"; ShiftDev
   is synthetic and excluded) are compared with unique IDK-MRC passages of train.jsonl by the weighted log-odds ratio
   with an informative Dirichlet prior (Monroe et al., 2008; prior = pooled counts). A word is culture-salient if
   z >= Z_MIN, it occurs in at least MIN_DOCS student passages, and it is not a function word. A TF-IDF ranking
   (student passages as documents, idf over both corpora) is reported for comparison.
2. Encoder view. XLM-R sentencepiece fertility (pieces per word; XLM-R base and large share the tokenizer) of
   culture-salient words vs other content words, frequency-matched by train-corpus count bins.
3. Behaviour on test (student passages; IDK-MRC passages for contrast). Questions with answerable gold are split by
   whether the gold answer contains a culture-salient word. Compared: span-extraction model alone (its best span,
   no threshold), Gemma's passage-matched answer, Pipeline 1's final answer. Score = (EM+F1)/2, paired bootstrap CI of
   the culture minus non-culture gap via a permutation-free unpaired bootstrap.
4. Token-level: of the gold tokens a non-exact answer misses (or adds), what share are culture-salient, compared
   with their share among all gold tokens.

  python experiments/36-test-analysis-route18/culture_tokens.py
  python experiments/36-test-analysis-route18/culture_tokens.py --tiers T1,T3   # curated list, see below

With --tiers, the z-based list is replaced by the hand-curated tiers in work/culture_core.json (built from
analysis/culture_tiers_review.md: seed words kept if in >= 3 student passages and in IDK-MRC passages at most a third
as often; T1 = specific cultural concept, T2 = culture-generic, T3 = region or ethnic name). Output goes to
analysis/culture_tokens_<tiers>.md and work/culture_lexicon.json is left unchanged.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import mistake_probe as MP  # noqa: E402

OUT = HERE / "analysis" / "culture_tokens.md"
WORK = HERE / "work" / "culture_lexicon.json"
CORE = HERE / "work" / "culture_core.json"
Z_MIN, MIN_DOCS, N_BOOT = 3.0, 3, 5000


def alt_lexicon():
    """(set, tag) for --tiers T1,T3 etc., else None."""
    if "--tiers" not in sys.argv:
        return None
    keys = sys.argv[sys.argv.index("--tiers") + 1].split(",")
    d = json.load(open(CORE, encoding="utf-8"))
    return {w for k in keys for w in d[k]}, "_".join(keys)
norm = MP.norm
FUNC = MP.FUNC | MP.LEADW | {
    "di", "ke", "dari", "pada", "yang", "dan", "atau", "ini", "itu", "dengan", "untuk", "dalam", "adalah", "akan",
    "juga", "tidak", "ada", "bisa", "dapat", "oleh", "karena", "sebagai", "lebih", "sangat", "agar", "saat", "ketika",
    "biasanya", "kita", "kami", "mereka", "ia", "dia", "nya", "para", "setiap", "banyak", "sering", "masih", "sudah",
    "telah", "harus", "hanya", "namun", "tetapi", "jika", "maka", "secara", "menjadi", "merupakan", "seperti", "hal",
    "tersebut", "bagi", "antara", "sehingga", "selain", "biasa", "umumnya", "orang", "masyarakat", "satu", "dua",
    "tiga", "salah", "berbagai", "beberapa", "sendiri", "pun", "lagi", "baik", "atas", "bawah", "sampai", "hingga"}


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def words(s):
    return [w for w in norm(s).split() if any(ch.isalpha() for ch in w)]


def log_odds(ca, cb, prior):
    """Monroe et al. weighted log-odds z of corpus a vs b."""
    na, nb, a0 = sum(ca.values()), sum(cb.values()), sum(prior.values())
    z = {}
    for w, aw in prior.items():
        ya, yb = ca.get(w, 0), cb.get(w, 0)
        d = math.log((ya + aw) / (na + a0 - ya - aw)) - math.log((yb + aw) / (nb + a0 - yb - aw))
        z[w] = d / math.sqrt(1 / (ya + aw) + 1 / (yb + aw))
    return z


def boot_gap(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    g = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT)]
    return a.mean() - b.mean(), np.percentile(g, 2.5), np.percentile(g, 97.5)


def main():
    rng = np.random.default_rng(0)
    seg = {r["id"]: r["segment"] for r in jl(ROOT / "data/processed/official_test_segments.jsonl")}
    cache = MP.load_cache()["data"]
    stud_ctx = {r["ctx"] for r in cache.values() if r["seg"] != "idk" and not r["split"].startswith("shift")}
    idk_ctx = {x["context"] for x in jl(ROOT / "data/processed/train.jsonl")}
    ca = Counter(w for c in stud_ctx for w in words(c))
    cb = Counter(w for c in idk_ctx for w in words(c))
    df_a = Counter(w for c in stud_ctx for w in set(words(c)))
    df_b = Counter(w for c in idk_ctx for w in set(words(c)))
    prior = Counter()
    prior.update(ca)
    prior.update(cb)
    prior = {w: v * 0.01 for w, v in prior.items()}  # scaled pooled prior
    z = log_odds(ca, cb, prior)
    lex = {w for w, v in z.items() if v >= Z_MIN and df_a[w] >= MIN_DOCS and w not in FUNC and len(w) > 2}
    N = len(stud_ctx) + len(idk_ctx)
    tfidf = {w: ca[w] / sum(ca.values()) * math.log(N / (df_a[w] + df_b[w])) for w in ca
             if w not in FUNC and len(w) > 2 and df_a[w] >= MIN_DOCS}
    top_z = sorted(lex, key=lambda w: -z[w])
    top_t = sorted(tfidf, key=lambda w: -tfidf[w])[:100]
    alt, out = alt_lexicon(), OUT
    if alt:
        lex, out = alt[0], OUT.with_name(f"culture_tokens_{alt[1]}.md")
        top_z = sorted(lex, key=lambda w: -z.get(w, 0))
    else:
        WORK.write_text(json.dumps({"z": {w: z[w] for w in top_z}}, ensure_ascii=False, indent=0), encoding="utf-8")
    # IDK-salient words (the other direction), for contrast in the fertility table
    idk_sal = {w for w, v in z.items() if v <= -Z_MIN and df_b[w] >= MIN_DOCS and w not in FUNC and len(w) > 2}

    # 2. fertility
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", local_files_only=True)

    def fert(w):
        return len(tok.tokenize(" " + w))
    bins = [0, 1, 5, 20, 100, 10 ** 9]
    content = [w for w in set(ca) | set(cb) if w not in FUNC and len(w) > 2 and w.isalpha()]
    Lf = ["| train-corpus count | culture-salient: n | pieces/word | other content words: n | pieces/word | "
          "IDK-salient: n | pieces/word |", "|---|---|---|---|---|---|---|"]
    for lo, hi in zip(bins, bins[1:]):
        grp = [w for w in content if lo <= cb.get(w, 0) < hi]
        cs = [fert(w) for w in grp if w in lex]
        os_ = [fert(w) for w in grp if w not in lex and w not in idk_sal]
        isal = [fert(w) for w in grp if w in idk_sal]
        f = lambda v: f"{len(v)} | {np.mean(v):.2f}" if v else "0 | -"  # noqa: E731
        Lf.append(f"| [{lo}, {hi if hi < 10 ** 9 else '∞'}) | {f(cs)} | {f(os_)} | {f(isal)} |")

    # 3. behaviour on test
    gold = {g["id"]: [a["text"] for a in g["answers"]] for g in jl(ROOT / "data/test/test_gold.jsonl")}
    recs = [r for r in cache.values() if r["split"] == "official_test"]
    rows = []
    for r in recs:
        g = gold[r["id"]]
        if not g:
            continue
        gw = set(w for a in g for w in words(a))
        qw = set(words(r["q"]))
        top = r["e"]["cands"][0]["text"] if r["e"]["cands"] else ""
        sys_ans = {"span-extraction model (best span)": top, "Gemma (passage-matched)": r.get("g_match") or "",
                   "Pipeline 1 final": r["final"]}
        rows.append({"id": r["id"], "seg": r["seg"], "cult_ans": bool(gw & lex), "cult_q": bool(qw & lex),
                     "s": {k: MP.qscore(v, g) for k, v in sys_ans.items()}, "ans": sys_ans, "g": g,
                     "p_best": r["e"]["p_best"]})
    Lb = []
    for segname, sg in (("student passages", "new"), ("IDK-MRC passages", "idk")):
        rs = [x for x in rows if x["seg"] == sg]
        for key, lab in (("cult_ans", "gold answer contains a culture-salient word"),
                         ("cult_q", "question contains a culture-salient word")):
            yes = [x for x in rs if x[key]]
            no = [x for x in rs if not x[key]]
            Lb += [f"**{segname}, {lab}** (yes n = {len(yes)}, no n = {len(no)})", "",
                   "| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |",
                   "|---|---|---|---|---|---|"]
            for k in rows[0]["s"]:
                a = [100 * x["s"][k][2] for x in yes]
                b = [100 * x["s"][k][2] for x in no]
                d, lo, hi = boot_gap(a, b, rng)
                Lb.append(f"| {k} | {np.mean(a):.2f} | {100 * np.mean([x['s'][k][0] for x in yes]):.1f} | "
                          f"{np.mean(b):.2f} | {100 * np.mean([x['s'][k][0] for x in no]):.1f} | "
                          f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
            pa = [x["p_best"] for x in yes]
            pb = [x["p_best"] for x in no]
            Lb += ["", f"Span-extraction model confidence (p of best span): yes {np.mean(pa):.3f}, no {np.mean(pb):.3f}.",
                   ""]

    # 4. token-level misses / additions on non-exact Pipeline 1 and span-extraction answers
    Lt = ["| answer source | segment | non-exact answerable | culture share of all gold tokens | culture share of "
          "missed gold tokens | culture share of added tokens |", "|---|---|---|---|---|---|"]
    for k in rows[0]["s"]:
        for segname, sg in (("student", "new"), ("IDK-MRC", "idk")):
            rs = [x for x in rows if x["seg"] == sg and x["s"][k][0] < 1 and x["ans"][k]]
            allg = miss = add = Counter()
            allg, miss, add = Counter(), Counter(), Counter()
            for x in rs:
                g = max(x["g"], key=lambda a: MP.qscore(x["ans"][k], [a])[1])
                gw, pw = words(g), words(x["ans"][k])
                for w in gw:
                    allg[w in lex] += 1
                for w in (Counter(gw) - Counter(pw)).elements():
                    miss[w in lex] += 1
                for w in (Counter(pw) - Counter(gw)).elements():
                    add[w in lex] += 1
            sh = lambda c: f"{100 * c[True] / max(1, sum(c.values())):.1f}% (of {sum(c.values())})"  # noqa: E731
            Lt.append(f"| {k} | {segname} | {len(rs)} | {sh(allg)} | {sh(miss)} | {sh(add)} |")

    L = ["# 36 · culture-salient tokens (written by culture_tokens.py)", "",
         "Analysis only, not a submission. Test gold is read for analysis only; no model is trained or selected.", "",
         "## 1. Lexicon", "",
         f"Student passages: {len(stud_ctx)} unique (val + test, ShiftDev excluded), {sum(ca.values())} words. IDK-MRC "
         f"passages (train): {len(idk_ctx)} unique, {sum(cb.values())} words. Weighted log-odds with an informative "
         f"Dirichlet prior (pooled counts × 0.01). Culture-salient: z ≥ {Z_MIN}, in ≥ {MIN_DOCS} student passages, "
         f"not a function word, longer than 2 characters: **{len(lex)} words**. This is a lexical proxy: it marks "
         "what distinguishes the student passages from Wikipedia-style IDK-MRC passages, which is mostly cultural "
         "topic vocabulary but also includes register (procedural, descriptive words).", "",
         "Top 80 by z (z, student count, IDK-MRC count):", "",
         ", ".join(f"{w} ({z[w]:.1f}; {ca[w]}/{cb.get(w, 0)})" for w in top_z[:80]), "",
         "Top 40 by TF-IDF over student passages (for comparison): " + ", ".join(top_t[:40]) +
         f". Overlap of TF-IDF top 100 with the lexicon: {len(set(top_t) & lex)}.", "",
         "## 2. Encoder view: XLM-R sentencepiece fertility", "",
         "Pieces per word, frequency-matched by how often the word occurs in the IDK-MRC training passages "
         "(the span-extraction model's fine-tuning data).", ""] + Lf + [
         "", "## 3. Behaviour on test", "",
         "Answerable-gold questions only. Span-extraction model = its top span without the abstain threshold.", ""] + \
        Lb + ["## 4. Which tokens do non-exact answers miss or add?", "",
              "For non-exact, non-empty answers on answerable questions, against the closest gold answer.", ""] + Lt + [""]
    if alt:
        L[4:5] = [f"## 1. Lexicon: curated tiers {alt[1]} ({len(lex)} words, from work/culture_core.json)", "",
                  "The z-based list described below was replaced by these words; ignore the z threshold line.", ""]
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
