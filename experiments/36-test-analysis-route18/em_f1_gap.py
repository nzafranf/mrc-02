"""Where the EM-F1 gap comes from, per test subset, for every submission we hold locally.

Analysis only (gold used to score). gap = mean(F1) - mean(EM) over all test questions, in points. Each question
contributes (F1 - EM)/N; non-exact answers with partial overlap carry all of it. Contributions are grouped by the
error type of the prediction and by the gold-span category of convention_instances.py.
Writes analysis/em_f1_gap.md (aggregates only).
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import convention_instances as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUBS = ["09_xlmr_large_seed87", "11_ens_seg", "12_router", "13_boundary", "17_trim", "18_route"]
NAME = {"09_xlmr_large_seed87": "reader, 1 seed", "11_ens_seg": "#1 reader ensemble (1108781)",
        "12_router": "#2 + Gemma on student (1108980)", "13_boundary": "13 boundary snap (rejected)",
        "17_trim": "#3 + trim (1132602)", "18_route": "#4 Pipeline 1 (1133063)"}


def load(name):
    with open(ROOT / f"experiments/global/submissions/official_test/{name}/submission.csv", encoding="utf-8-sig") as f:
        return {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}


def main():
    gold = C.gold
    N = len(gold)
    sub_of = lambda g: "IDK-MRC" if C.seg_of[g["id"]] == "idk" else "student"  # noqa: E731
    L = ["# 36 · EM-F1 gap by test subset (written by em_f1_gap.py)", "",
         "Analysis only. Gap = F1 - EM in score points over all 1,935 test questions; a subset's share is its "
         "questions' (F1 - EM) summed and divided by 1,935, so shares add up to the total gap. Within-subset gap "
         "is the same quantity averaged over that subset only.", "",
         "## 1. Total gap and its split by subset", "",
         "| submission | EM | F1 | gap | IDK-MRC share | student share | gap within IDK-MRC | gap within student |",
         "|---|---|---|---|---|---|---|---|"]
    per = {}
    for s in SUBS:
        p = load(s)
        rec = []
        for g in gold:
            golds = [a["text"] for a in g["answers"]] or [""]
            em, f1 = C.score(p[g["id"]], golds)
            et = C.boundary(p[g["id"]], golds) if not g["is_impossible"] else ("exact" if em else "answered unanswerable")
            rec.append((g, sub_of(g), em, f1, et))
        per[s] = rec
        em = 100 * sum(r[2] for r in rec) / N; f1 = 100 * sum(r[3] for r in rec) / N
        sh = {k: 100 * sum(r[3] - r[2] for r in rec if r[1] == k) / N for k in ("IDK-MRC", "student")}
        n = {k: sum(r[1] == k for r in rec) for k in sh}
        w = {k: 100 * sum(r[3] - r[2] for r in rec if r[1] == k) / n[k] for k in sh}
        L.append(f"| {NAME[s]} | {em:.2f} | {f1:.2f} | {f1 - em:.2f} | {sh['IDK-MRC']:.2f} | {sh['student']:.2f} | "
                 f"{w['IDK-MRC']:.2f} | {w['student']:.2f} |")

    for s in ("17_trim", "18_route", "11_ens_seg"):
        rec = per[s]
        L += ["", f"## 2. {NAME[s]}: gap by error type", "",
              "Points of the total gap (out of the 'gap' column above) and count of questions.", "",
              "| error type | IDK-MRC points (n) | student points (n) |", "|---|---|---|"]
        for t in ["too long (contains gold)", "too short (inside gold)", "shifted (partial overlap)", "wrong span"]:
            cells = []
            for k in ("IDK-MRC", "student"):
                rr = [r for r in rec if r[1] == k and r[4] == t]
                cells.append(f"{100 * sum(r[3] - r[2] for r in rr) / N:.2f} ({len(rr)})")
            L.append(f"| {t} | " + " | ".join(cells) + " |")

    rec = per["18_route"]
    L += ["", "## 3. Pipeline 1: gap by gold-span category", "",
          "Categories overlap, so rows do not add up. 'points' = that category's share of the total gap.", "",
          "| id | category | IDK-MRC points (n non-exact / n) | student points (n non-exact / n) |", "|---|---|---|---|"]
    for cid, name, fn in C.CATS:
        cells = []
        for k in ("IDK-MRC", "student"):
            rr = [r for r in rec if r[1] == k and not r[0]["is_impossible"] and fn(r[0]["answers"][0]["text"], r[0])]
            ne = sum(1 for r in rr if not r[2])
            cells.append(f"{100 * sum(r[3] - r[2] for r in rr) / N:.2f} ({ne} / {len(rr)})")
        L.append(f"| {cid} | {name} | " + " | ".join(cells) + " |")

    # alternative golds: how much of the score the extra references give
    L += ["", "## 4. Effect of alternative gold answers (Pipeline 1)", "",
          "Score using only the first gold reference vs all references (the scorer takes the best match).", "",
          "| subset | EM first only | EM all refs | F1 first only | F1 all refs |", "|---|---|---|---|---|"]
    p = load("18_route")
    for k in ("IDK-MRC", "student"):
        gs = [g for g in gold if sub_of(g) == k]
        a = [C.score(p[g["id"]], [g["answers"][0]["text"]] if g["answers"] else [""]) for g in gs]
        b = [C.score(p[g["id"]], [x["text"] for x in g["answers"]] or [""]) for g in gs]
        L.append(f"| {k} | {100*sum(x[0] for x in a)/len(gs):.2f} | {100*sum(x[0] for x in b)/len(gs):.2f} | "
                 f"{100*sum(x[1] for x in a)/len(gs):.2f} | {100*sum(x[1] for x in b)/len(gs):.2f} |")
    (HERE / "analysis/em_f1_gap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/em_f1_gap.md")


if __name__ == "__main__":
    main()
