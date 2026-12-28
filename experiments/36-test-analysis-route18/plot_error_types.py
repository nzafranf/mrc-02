"""Heatmap of error types by test subset and Pipeline 1 stage (aggregates only). Writes the report figure.

  python experiments/36-test-analysis-route18/plot_error_types.py
  -> report/assets/figures/error_types.{pdf,png}
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import error_types as E

ROOT = E.ROOT
OUT = ROOT / "report/assets/figures"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STAGES = [("11_ens_seg", "span-extraction\nmodel"), ("12_router", "+ LLM pada\nbacaan mahasiswa"), ("18_route", "Pipeline 1")]
ROWS = [t for t, _ in E.TYPES[1:]]
LAB = {"too long (contains gold)": "Batas: terlalu panjang", "too short (inside gold)": "Batas: terlalu pendek",
       "shifted (partial overlap)": "Batas: bergeser", "wrong span": "Rentang salah",
       "abstained on answerable": "Abstain pada answerable", "answered unanswerable": "Menjawab unanswerable"}


def main():
    sub = {"IDK-MRC": [g for g in E.C.gold if E.C.seg_of[g["id"]] == "idk"],
           "mahasiswa": [g for g in E.C.gold if E.C.seg_of[g["id"]] == "new"]}
    cols, exact, M = [], [], []
    for s, gs in sub.items():
        for name, lab in STAGES:
            with open(ROOT / f"experiments/global/submissions/official_test/{name}/submission.csv", encoding="utf-8-sig") as f:
                pred = {r["id"]: r["answer"].strip() for r in csv.DictReader(f)}
            c = {t: 0 for t, _ in E.TYPES}
            for g in gs:
                c[E.etype(pred[g["id"]], g)] += 1
            cols.append(lab); exact.append(100 * c["exact"] / len(gs))
            M.append([100 * c[t] / len(gs) for t in ROWS])
    M = list(map(list, zip(*M)))  # rows x cols
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=30, aspect="auto")
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="white" if v >= 15 else "#191919")
    ax.set_xticks(range(len(cols)), [f"{c}\ntepat {e:.1f}%".replace(".", ",") for c, e in zip(cols, exact)], fontsize=7)
    ax.set_yticks(range(len(ROWS)), [LAB[t] for t in ROWS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([x + 0.5 for x in range(len(cols) - 1)], minor=True)
    ax.set_yticks([y + 0.5 for y in range(len(ROWS) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.axvline(2.5, color="#191919", linewidth=1)
    ax.axhline(2.5, color="#666666", linewidth=0.8, linestyle=(0, (2, 2)))
    ax.xaxis.tick_top()
    for k, s in enumerate(sub):
        ax.text(1 + 3 * k, -1.65, f"Bacaan {s} (n = {len(sub[s]):,})".replace(",", "."), ha="center", va="bottom", fontsize=9,
                fontweight="bold", transform=ax.transData)
    ax.text(-0.62, 5.95, "% dari question pada sumber itu; makin gelap = makin banyak kesalahan (skala 0–30%).", fontsize=7,
            color="#666666", va="top")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "error_types.pdf", bbox_inches="tight")
    fig.savefig(OUT / "error_types.png", dpi=200, bbox_inches="tight")
    print("wrote report/assets/figures/error_types.{pdf,png}")


if __name__ == "__main__":
    main()
