"""Score impact of each error type on test: points lost = what the score would gain if every question of that
type were answered exactly, everything else unchanged. Score = (EM+F1)/2 per question, averaged.

Reported on the full test (n = 1,935, the leaderboard number) and within each subset. Boundary errors already
earn partial F1, so their loss is smaller than their share. Analysis only; writes analysis/error_impact.md.
"""
import csv
from pathlib import Path
import convention_instances as C
from error_types import SUBS, TYPES, BOUND, ABS, etype

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def qscore(p, g):
    if g["is_impossible"]:
        return (1.0, 1.0) if not p else (0.0, 0.0)
    em, f1 = C.score(p, [a["text"] for a in g["answers"]])
    return float(em), float(f1)


def main():
    seg = {"IDK-MRC": "idk", "student": "new"}
    N = len(C.gold)
    L = ["# 36 · score impact of each error type (written by error_impact.py)", "",
         "Points lost = gain in the score if every question of that type were exact, all else unchanged. "
         "Columns 'of total' are on the leaderboard scale (all 1,935 questions; they add up to 100 − score). "
         "Columns 'within subset' are on that subset's own scale. Score = (EM+F1)/2. EM and F1 losses are shown "
         "for the total.", ""]
    for name, label in SUBS:
        with open(ROOT / f"experiments/global/submissions/official_test/{name}/submission.csv", encoding="utf-8-sig") as f:
            pred = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
        rows = [(g, etype(pred[g["id"]], g), *qscore(pred[g["id"]], g)) for g in C.gold]
        tot_em = 100 * sum(r[2] for r in rows) / N
        tot_f1 = 100 * sum(r[3] for r in rows) / N
        L += [f"## {label}: score {(tot_em + tot_f1) / 2:.2f} (EM {tot_em:.2f}, F1 {tot_f1:.2f})", "",
              "| error type | n | EM lost (total) | F1 lost (total) | score lost (total) | IDK-MRC: of total | "
              "student: of total | IDK-MRC: within subset | student: within subset |", "|---|---|---|---|---|---|---|---|---|"]

        def line(lab, types):
            sel = [r for r in rows if r[1] in types]
            em = 100 * sum(1 - r[2] for r in sel) / N
            f1 = 100 * sum(1 - r[3] for r in sel) / N
            cells = []
            for s in seg.values():
                ss = [r for r in sel if C.seg_of[r[0]["id"]] == s]
                lost = sum(1 - (r[2] + r[3]) / 2 for r in ss)
                cells.append((100 * lost / N, 100 * lost / sum(C.seg_of[g["id"]] == s for g in C.gold)))
            L.append(f"| {lab} | {len(sel)} | {em:.2f} | {f1:.2f} | {(em + f1) / 2:.2f} | {cells[0][0]:.2f} | "
                     f"{cells[1][0]:.2f} | {cells[0][1]:.2f} | {cells[1][1]:.2f} |")

        for t, lab in TYPES[1:]:
            line(lab, {t})
        line("**All boundary**", BOUND)
        line("**All absolute**", ABS)
        line("**All errors**", BOUND | ABS)
        L.append("")
    (HERE / "analysis/error_impact.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/error_impact.md")


if __name__ == "__main__":
    main()
