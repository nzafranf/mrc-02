"""Error-type proportions per test subset (IDK-MRC vs student) for the local submissions, over all questions.

Same categories as the report's error table. Errors are also grouped into 'boundary' (partial overlap: too long,
too short, shifted; candidates for a refinement probe) and 'absolute' (wrong span, false abstention, answering an
unanswerable question). Analysis only; writes aggregates to analysis/error_types.md.
"""
import csv
from pathlib import Path
import convention_instances as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUBS = [("11_ens_seg", "#1 span-extraction model only"), ("12_router", "#2 + Gemma on student passages"),
        ("18_route", "#4 Pipeline 1")]
TYPES = [("exact", "Exact (incl. correct abstention)"), ("too long (contains gold)", "Boundary: too long"),
         ("too short (inside gold)", "Boundary: too short"), ("shifted (partial overlap)", "Boundary: shifted"),
         ("wrong span", "Wrong span"), ("abstained on answerable", "Abstained on answerable"),
         ("answered unanswerable", "Answered unanswerable")]
BOUND = {"too long (contains gold)", "too short (inside gold)", "shifted (partial overlap)"}
ABS = {"wrong span", "abstained on answerable", "answered unanswerable"}


def etype(p, g):
    if g["is_impossible"]:
        return "exact" if not p else "answered unanswerable"
    return C.boundary(p, [a["text"] for a in g["answers"]])


def main():
    sub = {"IDK-MRC": [g for g in C.gold if C.seg_of[g["id"]] == "idk"],
           "student": [g for g in C.gold if C.seg_of[g["id"]] == "new"]}
    L = ["# 36 · error types by test subset (written by error_types.py)", "",
         "All test questions (IDK-MRC n = 838, student n = 1,097). Percentages of the subset. Boundary errors "
         "overlap the gold (F1 > 0, not exact); absolute errors do not.", ""]
    for name, label in SUBS:
        with open(ROOT / f"experiments/global/submissions/official_test/{name}/submission.csv", encoding="utf-8-sig") as f:
            pred = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
        c = {s: {t: 0 for t, _ in TYPES} for s in sub}
        for s, gs in sub.items():
            for g in gs:
                c[s][etype(pred[g["id"]], g)] += 1
        L += [f"## {label}", "", "| outcome | IDK-MRC | student |", "|---|---|---|"]
        pct = lambda s, n: f"{100 * n / len(sub[s]):.1f}% ({n})"  # noqa: E731
        for t, lab in TYPES:
            L.append(f"| {lab} | {pct('IDK-MRC', c['IDK-MRC'][t])} | {pct('student', c['student'][t])} |")
        for grp, lab in ((BOUND, "**All boundary errors**"), (ABS, "**All absolute errors**")):
            L.append(f"| {lab} | {pct('IDK-MRC', sum(c['IDK-MRC'][t] for t in grp))} | "
                     f"{pct('student', sum(c['student'][t] for t in grp))} |")
        L.append("")
    (HERE / "analysis/error_types.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # private copy with three examples per subset x error type x submission (test gold: work/ is gitignored)
    import random
    P = ["**Private: contains test questions, gold answers and predictions. Keep in work/ (gitignored); do not "
         "commit or post.** Same tables as analysis/error_types.md, plus three examples (seed 0) per subset and "
         "error type for each submission.", ""] + L
    for name, label in SUBS:
        with open(ROOT / f"experiments/global/submissions/official_test/{name}/submission.csv", encoding="utf-8-sig") as f:
            pred = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
        P += [f"## Examples: {label}", ""]
        for t, lab in TYPES[1:]:
            for s_ in sub:
                gs = [g for g in sub[s_] if etype(pred[g["id"]], g) == t]
                pick = random.Random(0).sample(gs, min(3, len(gs)))
                P += [f"### {lab} · {s_} ({len(gs)} in total)", "",
                      "| question | gold | prediction | passage excerpt |", "|---|---|---|---|"]
                for g in pick:
                    golds = [a["text"] for a in g["answers"]]
                    ex = C.window(g["context"], golds[0]) if golds else g["context"][:220] + " ..."
                    P.append(f"| {C.cell(g['question'])} | {C.cell(' ‖ '.join(dict.fromkeys(golds))) or '(unanswerable)'} | "
                             f"{C.cell(pred[g['id']]) or '(blank)'} | {C.cell(ex)} |")
                P.append("")
    (HERE / "work").mkdir(exist_ok=True)
    (HERE / "work/error_types_examples.md").write_text("\n".join(P) + "\n", encoding="utf-8")
    print("wrote analysis/error_types.md and work/error_types_examples.md")


if __name__ == "__main__":
    main()
