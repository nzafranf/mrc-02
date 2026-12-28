"""EM-F1 gap of every team's best test submission, from the final leaderboard.

Input: data/external/leaderboard_test.csv (gitignored; transcribed from Naufal's PDF print of the Codabench test
leaderboard, 300 rows, each checked against score = (EM + F1) / 2). Other teams are anonymized by their best rank.
Writes analysis/em_f1_leaderboard.md.
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OURS = "udah bener itu kok"


def main():
    rows = list(csv.DictReader(open(ROOT / "data/external/leaderboard_test.csv", encoding="utf-8")))
    for r in rows:
        for k in ("score", "em", "f1"):
            r[k] = 100 * float(r[k])
        r["gap"] = r["f1"] - r["em"]
    best = {}
    for r in rows:
        if r["team"] not in best or r["score"] > best[r["team"]]["score"]:
            best[r["team"]] = r
    teams = sorted(best.values(), key=lambda r: -r["score"])
    strong = [r for r in rows if r["score"] >= 80]
    L = ["# 36 · EM-F1 gap on the final test leaderboard (written by em_f1_leaderboard.py)", "",
         f"{len(rows)} submissions from {len(best)} teams. Gap = token F1 − EM in points. Other teams anonymized "
         "as T<n>, n = their best rank among teams.", "",
         "## 1. Best submission per team (top 15)", "",
         "| team | score | EM | F1 | gap |", "|---|---|---|---|---|"]
    for k, r in enumerate(teams[:15], 1):
        name = "**ours (Pipeline 3)**" if r["team"] == OURS else f"T{k}"
        L.append(f"| {name} | {r['score']:.2f} | {r['em']:.2f} | {r['f1']:.2f} | {r['gap']:.2f} |")
    g = np.array([r["gap"] for r in strong]); s = np.array([r["score"] for r in strong])
    L += ["", "## 2. Gap vs score", "",
          f"- Submissions scoring ≥ 80 (n = {len(strong)}): gap median {np.median(g):.2f}, range "
          f"{g.min():.2f}–{g.max():.2f}; Pearson r(gap, score) = {np.corrcoef(g, s)[0, 1]:+.2f}.",
          f"- Top-5 teams' best submissions: mean gap {np.mean([r['gap'] for r in teams[:5]]):.2f}.",
          ""]
    L += ["## 3. Our submissions", "", "| ID | score | EM | F1 | gap | overall rank | gap rank among ≥ 80 (1 = smallest) |",
          "|---|---|---|---|---|---|---|"]
    order = sorted(strong, key=lambda r: r["gap"])
    for r in sorted([r for r in rows if r["team"] == OURS], key=lambda r: -r["score"]):
        gr = next((i for i, x in enumerate(order, 1) if x["id"] == r["id"]), None)
        L.append(f"| {r['id']} | {r['score']:.2f} | {r['em']:.2f} | {r['f1']:.2f} | {r['gap']:.2f} | {r['rank']} | "
                 f"{gr if gr else '-'} / {len(strong) if gr else ''} |")
    (HERE / "analysis/em_f1_leaderboard.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/em_f1_leaderboard.md")


if __name__ == "__main__":
    main()
