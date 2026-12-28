"""Instance-level taxonomy of gold-span conventions on the test set, with Pipeline 1's prediction for each.

Analysis only: test gold is used to describe and score, never to fit. The output holds test questions, gold
answers and predictions, so it goes to work/ (gitignored) and must not be committed or posted.

  python experiments/36-test-analysis-route18/convention_instances.py
  -> experiments/36-test-analysis-route18/work/convention_instances.md
"""
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "data/raw"))
from scoring_script import pair_scores, normalize_answer  # noqa: E402

seg_of = {json.loads(l)["id"]: json.loads(l)["segment"]
          for l in open(ROOT / "data/processed/official_test_segments.jsonl", encoding="utf-8")}
with open(ROOT / "experiments/global/submissions/official_test/18_route/submission.csv", encoding="utf-8-sig") as f:
    pred = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
gold = [json.loads(l) for l in open(ROOT / "data/test/test_gold.jsonl", encoding="utf-8")]

LEAD = r"^(tahun|sekitar|kira-kira|kurang lebih|alm\.|sejenis|pada|di|ke|dari|oleh|sebagai|yaitu|adalah)\s"
APPROX = r"\b(sekitar|kira-kira|kurang lebih|hampir|lebih dari|kurang dari)\b"
UNIT = r"^\d[\d.,]*\s+\w+"

# Gold-span properties (first reference). One question can fall in several categories.
CATS = [
    ("G1", "Gold starts with a lead word (tahun, sekitar, di, pada, ke, dari, oleh, sebagai, yaitu, adalah ...)",
     lambda a, r: bool(re.match(LEAD, a, re.I))),
    ("G2", "Gold keeps an approximation word (sekitar, kira-kira, kurang lebih, hampir, lebih dari ...)",
     lambda a, r: bool(re.search(APPROX, a, re.I))),
    ("G3", "Gold includes a parenthesis", lambda a, r: "(" in a or ")" in a),
    ("G4", "Gold is an enumeration (comma or ' dan ' / ' serta ')",
     lambda a, r: ("," in a) or bool(re.search(r"\s(dan|serta)\s", a))),
    ("G5", "Gold is a number with its unit or noun (e.g. '3 kali', '20 persen')", lambda a, r: bool(re.match(UNIT, a))),
    ("G6", "Gold is a bare 4-digit year", lambda a, r: bool(re.fullmatch(r"\d{4}", a.strip()))),
    ("G7", "Gold is long (8+ words)", lambda a, r: len(a.split()) >= 8),
    ("G8", "Gold is one word", lambda a, r: len(a.split()) == 1),
    ("G9", "Question has 2+ distinct gold answers (alternatives)",
     lambda a, r: len({normalize_answer(x["text"]) for x in r["answers"]}) > 1),
]


def score(p, golds):
    s = [pair_scores(p, g) for g in golds]
    return max(x[0] for x in s), max(x[1] for x in s)


def boundary(p, golds):
    """Pipeline 1 error type against the best-matching gold."""
    em, f1 = score(p, golds)
    if em:
        return "exact"
    if not p:
        return "abstained on answerable"
    if f1 == 0:
        return "wrong span"
    np_ = normalize_answer(p)
    best = max(golds, key=lambda g: pair_scores(p, g)[1])
    ng = normalize_answer(best)
    if ng and ng in np_:
        return "too long (contains gold)"
    if np_ and np_ in ng:
        return "too short (inside gold)"
    return "shifted (partial overlap)"


def window(ctx, ans, w=110):
    i = ctx.find(ans)
    if i < 0:
        return ctx[:2 * w].replace("\n", " ") + " ..."
    a, b = max(0, i - w), min(len(ctx), i + len(ans) + w)
    return ("..." if a else "") + ctx[a:i] + "**" + ans + "**" + ctx[i + len(ans):b] + ("..." if b < len(ctx) else "")


def cell(s):
    return s.replace("|", "\\|").replace("\n", " ")


def main():
    rows = [g for g in gold if not g["is_impossible"]]
    subsets = {"IDK-MRC": [g for g in rows if seg_of[g["id"]] == "idk"],
               "student": [g for g in rows if seg_of[g["id"]] == "new"]}
    out = ["# 36 · gold-span conventions on the test set, instance by instance", "",
           "**Private: contains test questions, gold answers and predictions. Keep in work/ (gitignored); "
           "do not commit, post or share outside the team.** Written by `convention_instances.py`.", "",
           "Answerable test questions only. Subsets come from the pre-gold segmenter. Categories describe the "
           "first gold reference and overlap. P1 = Pipeline 1 (submitted 1133063). Error type compares P1 with "
           "the best-matching gold after the official normalization.", ""]

    # 1. category sizes and P1 performance per category
    out += ["## 1. Taxonomy: size of each category and Pipeline 1 score inside it", "",
            "| id | category | IDK-MRC n (%) | student n (%) | P1 EM IDK-MRC | P1 EM student | P1 F1 IDK-MRC | P1 F1 student |",
            "|---|---|---|---|---|---|---|---|"]
    members = {}
    for cid, name, fn in CATS:
        cells = []
        em, f1 = [], []
        for sname, rs in subsets.items():
            m = [r for r in rs if fn(r["answers"][0]["text"], r)]
            members[(cid, sname)] = m
            cells.append(f"{len(m)} ({100 * len(m) / len(rs):.1f}%)")
            sc = [score(pred[r["id"]], [a["text"] for a in r["answers"]]) for r in m]
            em.append(f"{100 * sum(s[0] for s in sc) / len(sc):.1f}" if sc else "-")
            f1.append(f"{100 * sum(s[1] for s in sc) / len(sc):.1f}" if sc else "-")
        out.append(f"| {cid} | {name} | {cells[0]} | {cells[1]} | {em[0]} | {em[1]} | {f1[0]} | {f1[1]} |")
    for sname, rs in subsets.items():
        sc = [score(pred[r["id"]], [a["text"] for a in r["answers"]]) for r in rs]
        out.append(f"| all | all answerable, {sname}: n = {len(rs)}, P1 EM {100 * sum(s[0] for s in sc) / len(rs):.1f}, "
                   f"F1 {100 * sum(s[1] for s in sc) / len(rs):.1f} | | | | | | |")

    # 2. Pipeline 1 boundary errors per subset
    out += ["", "## 2. Pipeline 1 error types on answerable questions", "",
            "| error type | IDK-MRC n (%) | student n (%) |", "|---|---|---|"]
    types = ["exact", "too long (contains gold)", "too short (inside gold)", "shifted (partial overlap)",
             "wrong span", "abstained on answerable"]
    bt = {s: defaultdict(list) for s in subsets}
    for sname, rs in subsets.items():
        for r in rs:
            bt[sname][boundary(pred[r["id"]], [a["text"] for a in r["answers"]])].append(r)
    for t in types:
        out.append(f"| {t} | " + " | ".join(
            f"{len(bt[s][t])} ({100 * len(bt[s][t]) / len(subsets[s]):.1f}%)" for s in subsets) + " |")

    # 2b. what the extra words are when P1 is too long
    out += ["", "### Extra words when Pipeline 1 is too long (first extra token before or after the gold)", "",
            "| subset | top extra leading words | top extra trailing words |", "|---|---|---|"]
    for sname in subsets:
        lead, trail = defaultdict(int), defaultdict(int)
        for r in bt[sname]["too long (contains gold)"]:
            p = normalize_answer(pred[r["id"]])
            g = max((normalize_answer(a["text"]) for a in r["answers"]), key=lambda x: len(x) if x in p else -1)
            i = p.find(g)
            pre, post = p[:i].split(), p[i + len(g):].split()
            if pre:
                lead[pre[0]] += 1
            if post:
                trail[post[-1]] += 1
        top = lambda d: ", ".join(f"{k} ({v})" for k, v in sorted(d.items(), key=lambda x: -x[1])[:15])  # noqa: E731
        out.append(f"| {sname} | {top(lead)} | {top(trail)} |")

    # 3. every instance per category
    out += ["", "## 3. All instances per category", "",
            "Each row: question, all gold answers (alternatives separated by ' ‖ '), P1 prediction, P1 error type, "
            "and the passage around the first gold answer (gold in bold).", ""]
    for cid, name, _ in CATS:
        for sname in subsets:
            m = members[(cid, sname)]
            out += [f"### {cid} · {name} · {sname} ({len(m)})", "",
                    "| # | question | gold | P1 prediction | P1 error type | passage excerpt |", "|---|---|---|---|---|---|"]
            for k, r in enumerate(m, 1):
                golds = [a["text"] for a in r["answers"]]
                out.append(f"| {k} | {cell(r['question'])} | {cell(' ‖ '.join(dict.fromkeys(golds)))} | "
                           f"{cell(pred[r['id']]) or '(blank)'} | {boundary(pred[r['id']], golds)} | "
                           f"{cell(window(r['context'], golds[0]))} |")
            out.append("")

    # 4. every non-exact instance by error type
    out += ["## 4. All Pipeline 1 non-exact answers by error type", ""]
    for t in types[1:]:
        for sname in subsets:
            m = bt[sname][t]
            out += [f"### {t} · {sname} ({len(m)})", "",
                    "| # | question | gold | P1 prediction | passage excerpt |", "|---|---|---|---|---|"]
            for k, r in enumerate(m, 1):
                golds = [a["text"] for a in r["answers"]]
                out.append(f"| {k} | {cell(r['question'])} | {cell(' ‖ '.join(dict.fromkeys(golds)))} | "
                           f"{cell(pred[r['id']]) or '(blank)'} | {cell(window(r['context'], golds[0]))} |")
            out.append("")

    dst = HERE / "work/convention_instances.md"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
