"""15 step 1: error taxonomy, rerank headroom and question-type breakdown (exploratory, tune halves only).

  python experiments/15-analysis-span-typology/errors.py
Reads existing predictions only (09 reader seeds, 10 shift-dev reader, 12 LLM answers); no model, no API call.
Sets: the reader (11 ENS+seg) on val_tune's IDK-MRC questions, and the router (12, R-all) on the new-segment questions
of shift_dev_tune + val_tune. Also scores the LLM on val_tune's IDK-MRC questions, for a by-type comparison.
val_report and shift_dev_report are not read, so they stay clean for confirming anything this suggests.
Writes analysis/errors.md and work/cases_<set>.jsonl (per-question records for steps 2 and 3).
"""
import json
import re
import types
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
R13 = HERE.parent / "13-llm-idk-route-boundary" / "run.py"
M = types.ModuleType("run13")
M.__file__ = str(R13)
exec(compile(R13.read_text(encoding="utf-8").split("\nap = argparse")[0], str(R13), "exec"), M.__dict__)
ROOT, R12 = M.ROOT, M.R12
normalize = M.normalize_answer

QWORDS = [("when", {"kapan", "kapankah", "bila"}), ("who", {"siapa", "siapakah", "siapakan"}),
          ("num", {"berapa", "berapakah"}), ("where", {"mana", "manakah", "dimana", "dimanakah", "kemana"}),
          ("why", {"mengapa", "kenapa"}), ("how", {"bagaimana", "bagaimanakah"}), ("what", {"apa", "apakah"})]


def qtype(q):
    words = re.findall(r"\w+", q.lower())
    ws = set(words)
    for name, s in QWORDS:
        if ws & s:
            return name
    if "tahun" in ws and words and words[0] in ("pada", "di", "tahun"):
        return "when"
    return "other"


def scores(pred, g):
    al = [a["text"] for a in g.get("answers", [])] or [""]
    s = [M.pair_scores(pred, a) for a in al]
    return max(x[0] for x in s), max(x[1] for x in s)


def category(pred, g, em, f1):
    has = bool(g.get("answers"))
    if em == 1:
        return "correct"
    if not has:
        return "NA false answer"
    if not pred:
        return "NA false abstain"
    if f1 == 0:
        return "wrong span"
    p = normalize(pred).split()
    best = max((normalize(a["text"]).split() for a in g["answers"]), key=lambda t: M.pair_scores(" ".join(p), " ".join(t))[1])
    ps, gs = " ".join(p), " ".join(best)
    if gs in ps:
        return "boundary: too long"
    if ps in gs:
        return "boundary: too short"
    return "boundary: shifted"


def edges(pred, g):
    """Extra / missing tokens at the edges relative to the closest gold (for boundary errors)."""
    p = normalize(pred).split()
    gold = max((normalize(a["text"]).split() for a in g["answers"]), key=lambda t: M.pair_scores(" ".join(p), " ".join(t))[1])
    out = []
    ps, gs = " ".join(p), " ".join(gold)
    if gs and gs in ps:
        i = ps.index(gs)
        left, right = ps[:i].split(), ps[i + len(gs):].split()
        out += [("extra-L", w) for w in left[:1]] + [("extra-R", w) for w in right[-1:]]
    elif ps and ps in gs:
        i = gs.index(ps)
        left, right = gs[:i].split(), gs[i + len(ps):].split()
        out += [("missing-L", w) for w in left[:1]] + [("missing-R", w) for w in right[-1:]]
    return out


def build(gold, e, pred_of, seg, extra=None):
    rows = []
    for g in gold:
        i = g["id"]
        pred = pred_of(g)
        em, f1 = scores(pred, g)
        cands = e[i]["cands"]
        cand_em = [scores(c["text"], g)[0] for c in cands]
        cand_f1 = [scores(c["text"], g)[1] for c in cands]
        r = {"id": i, "context_key": hash(g["context"]), "qtype": qtype(g["question"]), "segment": seg(g["context"]),
             "has_ans": bool(g.get("answers")), "pred": pred, "em": em, "f1": f1, "score": (em + f1) / 2,
             "cat": category(pred, g, em, f1), "gold": [a["text"] for a in g.get("answers", [])],
             "gold_rank": next((k + 1 for k, x in enumerate(cand_em) if x == 1), None),
             "oracle20": max([(a + b) / 2 for a, b in zip(cand_em, cand_f1)] + [(lambda s: (s[0] + s[1]) / 2)(scores("", g))]),
             "p_null": e[i]["p_null"], "p_best": e[i]["p_best"]}
        if extra:
            r.update(extra(g))
        rows.append(r)
    return rows


def pct(x, n):
    return f"{100 * x / n:.1f}" if n else "-"


def taxonomy(rows, title):
    n = len(rows)
    lost = defaultdict(float)
    cnt = Counter(r["cat"] for r in rows)
    for r in rows:
        lost[r["cat"]] += 1 - r["score"]
    out = [f"### {title} ({n} questions; score {pct(sum(r['score'] for r in rows), n)}, EM {pct(sum(r['em'] for r in rows), n)}, "
           f"F1 {pct(sum(r['f1'] for r in rows), n)})", "",
           "| category | questions | % of questions | points lost (of 100) | share of all lost points |", "|---|---|---|---|---|"]
    tot = sum(lost.values())
    for c in ["correct", "NA false answer", "NA false abstain", "wrong span", "boundary: too long", "boundary: too short",
              "boundary: shifted"]:
        out.append(f"| {c} | {cnt[c]} | {pct(cnt[c], n)} | {100 * lost[c] / n:.2f} | {pct(lost[c], tot)}% |")
    return out + [""]


def headroom(rows, title):
    ans = [r for r in rows if r["has_ans"]]
    n = len(ans)
    rk = Counter(r["gold_rank"] for r in ans)
    in1 = rk[1]
    in5 = sum(v for k, v in rk.items() if k and k <= 5)
    in20 = sum(v for k, v in rk.items() if k)
    cur = sum(r["score"] for r in rows) / len(rows)
    orc = sum(max(r["oracle20"], r["score"]) for r in rows) / len(rows)
    bnd = [r for r in ans if r["cat"].startswith("boundary")]
    bnd_fix = sum(1 for r in bnd if r["gold_rank"])
    return [f"### {title}", "",
            f"- Answerable questions: {n}. An exact gold span is the reader's top-1 in {pct(in1, n)}%, in its top 5 in "
            f"{pct(in5, n)}%, in its top 20 in {pct(in20, n)}%.",
            f"- Boundary errors with the exact gold span somewhere in the top 20: {bnd_fix} of {len(bnd)} "
            f"({pct(bnd_fix, len(bnd))}%).",
            f"- Score now {100 * cur:.2f}; oracle choice among top 20 + no-answer {100 * orc:.2f} "
            f"(the most any reranker over these candidates could reach).", ""]


def by_type(rows_sets, title):
    """rows_sets: [(label, rows)] over the same questions or different ones; one column group per label."""
    types_ = ["what", "who", "when", "where", "num", "why", "how", "other"]
    head = "| qtype | " + " | ".join(f"{l} n | {l} score / EM / F1" for l, _ in rows_sets) + " |"
    out = [f"### {title}", "", head, "|---|" + "---|---|" * len(rows_sets)]
    for t in types_:
        cells = []
        for _, rows in rows_sets:
            rs = [r for r in rows if r["qtype"] == t]
            n = len(rs)
            cells.append(f"{n} | " + (f"{pct(sum(r['score'] for r in rs), n)} / {pct(sum(r['em'] for r in rs), n)} / "
                                      f"{pct(sum(r['f1'] for r in rs), n)}" if n else "-"))
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    return out + [""]


def edge_table(rows, title, k=12):
    c = Counter()
    for r in rows:
        if r["cat"].startswith("boundary") and r["gold"]:
            g = {"answers": [{"text": t} for t in r["gold"]]}
            c.update(edges(r["pred"], g))
    out = [f"### {title}", "", "| edge | token | count |", "|---|---|---|"]
    out += [f"| {e} | {w} | {n} |" for (e, w), n in c.most_common(k)]
    return out + [""]


def main():
    seg, thr = M.segmenter(), M.thresholds()
    vt = M.jl(ROOT / "data/processed/val_tune.jsonl")
    sd = M.jl(ROOT / "data/processed/shift_dev_tune.jsonl")
    e_vt, e_sd = M.ens("val_tune"), M.ens("shift_dev_tune")
    l_vt = {r["id"]: r for r in M.jl(R12 / "work/llm_val_tune.jsonl")}
    l_sd = {r["id"]: r for r in M.jl(R12 / "work/llm_shift_dev_tune.jsonl")}

    def r0(e):
        return lambda g: M.r0(e[g["id"]], seg(g["context"]), thr)

    def llm(e, L):
        return lambda g: (L[g["id"]]["answer"] if L[g["id"]]["answer"] is not None else M.r0(e[g["id"]], seg(g["context"]), thr))

    idk = [g for g in vt if seg(g["context"]) == "idk"]
    reader_idk = build(idk, e_vt, r0(e_vt), seg)
    llm_idk = build(idk, e_vt, llm(e_vt, l_vt), seg)
    new_vt = [g for g in vt if seg(g["context"]) == "new"]
    router_new = build(sd, e_sd, llm(e_sd, l_sd), seg) + build(new_vt, e_vt, llm(e_vt, l_vt), seg)
    reader_new = build(sd, e_sd, r0(e_sd), seg) + build(new_vt, e_vt, r0(e_vt), seg)

    work = HERE / "work"
    work.mkdir(exist_ok=True)
    for name, rows in (("reader_idk", reader_idk), ("llm_idk", llm_idk), ("router_new", router_new),
                       ("reader_new", reader_new)):
        with open(work / f"cases_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = ["# 15 step 1: error analysis (exploratory; val_tune and shift_dev_tune only)", "",
         "Systems: **reader** = 11 ENS+seg (XLM-R large, 3 seeds); **router** = 12 R-all (Gemma 4 31B grounded, "
         "reader fallback); **LLM** = the same Gemma answers applied to IDK-MRC questions (not a submitted system). "
         "Scores per question are max over gold answers, official normalization. new = shift_dev_tune (103, "
         "Sonnet-written gold) + val_tune new-segment (46, human gold).", "",
         "## 1. Where the points are lost", ""]
    L += taxonomy(reader_idk, "Reader on IDK-MRC questions (val_tune)")
    L += taxonomy(router_new, "Router on new-segment questions")
    L += taxonomy(llm_idk, "LLM on IDK-MRC questions (val_tune), for comparison")
    L += ["## 2. Rerank headroom (reader candidates)", ""]
    L += headroom(reader_idk, "Reader, IDK-MRC questions (val_tune)")
    L += headroom(reader_new, "Reader, new-segment questions")
    L += ["## 3. By question type", ""]
    L += by_type([("reader", reader_idk), ("LLM", llm_idk)], "IDK-MRC questions (val_tune): reader vs LLM, same questions")
    L += by_type([("reader", reader_new), ("router", router_new)], "New-segment questions: reader vs router, same questions")
    L += ["## 4. Boundary errors: first extra / missing edge token", ""]
    L += edge_table(reader_idk, "Reader, IDK-MRC questions")
    L += edge_table(router_new, "Router, new-segment questions")
    out = HERE / "analysis/errors.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


main()
