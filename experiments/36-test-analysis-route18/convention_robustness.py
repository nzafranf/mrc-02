"""Robustness of the convention taxonomy to alternative gold answers.

For each gold-span category, a question is
  - "all": every distinct gold reference has the property (no alternative escapes it),
  - "mixed": some references have it and some do not (an alternative lets a model avoid it),
and the subset profile is recomputed with the strict "all" definition. Pipeline 1's EM is reported per group.
Analysis only; writes aggregates to analysis/convention_robustness.md.
"""
from pathlib import Path
import convention_instances as C

HERE = Path(__file__).resolve().parent


def main():
    subs = {"IDK-MRC": "idk", "student": "new"}
    L = ["# 36 · convention taxonomy vs alternative gold answers (written by convention_robustness.py)", "",
         "Answerable test questions. 'all' = every distinct gold reference has the property; 'mixed' = at least one "
         "reference has it and another does not. Strict share = 'all' / answerable questions in the subset. "
         "P1 EM = Pipeline 1 exact match (best over all references).", "",
         "| id | category | IDK-MRC all / mixed (strict share) | student all / mixed (strict share) | P1 EM IDK-MRC all / mixed | P1 EM student all / mixed |",
         "|---|---|---|---|---|---|"]
    for cid, name, fn in C.CATS:
        if cid == "G9":
            continue
        cells, ems = [], []
        for sname, s in subs.items():
            rs = [g for g in C.gold if not g["is_impossible"] and C.seg_of[g["id"]] == s]
            al, mx = [], []
            for g in rs:
                golds = list(dict.fromkeys(a["text"] for a in g["answers"]))
                flags = [fn(t, g) for t in golds]
                if all(flags):
                    al.append(g)
                elif any(flags):
                    mx.append(g)
            cells.append(f"{len(al)} / {len(mx)} ({100 * len(al) / len(rs):.1f}%)")
            em = lambda grp: (f"{100 * sum(C.score(C.pred[g['id']], [a['text'] for a in g['answers']])[0] for g in grp) / len(grp):.1f}"  # noqa: E731
                              if grp else "-")
            ems.append(f"{em(al)} / {em(mx)}")
        L.append(f"| {cid} | {name} | {cells[0]} | {cells[1]} | {ems[0]} | {ems[1]} |")
    (HERE / "analysis/convention_robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/convention_robustness.md")


if __name__ == "__main__":
    main()
