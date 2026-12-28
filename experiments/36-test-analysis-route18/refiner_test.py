"""Span refiner (experiment 19) on the test set, analysis only.

19 was rejected on validation (G1 failed) and never submitted. Its test predictions were produced on Kaggle before the
leaderboard closed. Here they are scored against the test gold exactly as 19's pre-registered submission rule would
have used them: Pipeline 1 with R(θ) replacing the trimmed Gemma answer S on student-passage questions, θ = 0.9 as
selected on val_tune. Other θ values are shown as sensitivity only (no selection on test). Writes aggregates to
analysis/refiner_test.md.
"""
import types
from pathlib import Path
import numpy as np
import ablate as A
import convention_instances as C

EXP = A.EXP


def load(path, cut, name):
    m = types.ModuleType(name); m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


R19 = load(EXP / "19-span-refiner/run.py", "\ndef cmd_evaluate", "run19")


def main():
    gold = A.jl(A.ROOT / "data/test/test_gold.jsonl")
    gold_by = {g["id"]: [x["text"] for x in g["answers"]] for g in gold}
    p1 = A.pipeline()
    ref = R19.refiner("official_test")
    L12 = {r["id"]: r for r in A.jl(EXP / "12-llm-router-new-segment/work/llm_official_test.jsonl")}
    seg = {g["id"]: C.seg_of[g["id"]] for g in gold}

    def variant(theta):
        out = dict(p1)
        for i, (txt, prob) in ref.items():
            if seg.get(i) == "new" and L12.get(i) and L12[i].get("answer") and prob >= theta and p1[i]:
                out[i] = txt
        return out

    rng = np.random.default_rng(0)
    L = ["# 36 · span refiner (19) on the test set (written by refiner_test.py)", "",
         "Analysis only: 19 was rejected on validation and never submitted. R(θ) replaces Pipeline 1's trimmed Gemma "
         "answer on student-passage questions, as 19's pre-registered rule specified. θ = 0.9 was chosen on val_tune; "
         "other θ are sensitivity, not selection.", "",
         "| θ | student Δ score vs Pipeline 1 [95% CI] | EM Δ | F1 Δ | changed | better / worse | overall score |",
         "|---|---|---|---|---|---|---|"]
    new = [g for g in gold if seg[g["id"]] == "new"]
    for theta in (0.9, 0.7, 0.5, 0.3, 0.0):
        v = variant(theta)
        a = [A.score(v[g["id"]], gold_by[g["id"]]) for g in new]
        b = [A.score(p1[g["id"]], gold_by[g["id"]]) for g in new]
        m, lo, hi = A.boot([g["context"] for g in new], [x[0] for x in a], [x[0] for x in b], 10000, rng)
        ch = [k for k, g in enumerate(new) if v[g["id"]] != p1[g["id"]]]
        bw = sum(a[k][0] > b[k][0] for k in ch), sum(a[k][0] < b[k][0] for k in ch)
        tot = np.mean([A.score(v[g["id"]], gold_by[g["id"]])[0] for g in gold])
        L.append(f"| {theta} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {100*np.mean([x[1]-y[1] for x, y in zip(a, b)]):+.2f} | "
                 f"{100*np.mean([x[2]-y[2] for x, y in zip(a, b)]):+.2f} | {len(ch)} | {bw[0]} / {bw[1]} | {100*tot:.2f} |")
    # error-type shift at theta 0 (where the refiner acts most), student passages
    v = variant(0.0)
    types_ = ["exact", "too long (contains gold)", "too short (inside gold)", "shifted (partial overlap)", "wrong span",
              "abstained on answerable"]
    cnt = lambda pred: {t: sum(1 for g in new if not g["is_impossible"] and C.boundary(pred[g["id"]], gold_by[g["id"]]) == t) for t in types_}  # noqa: E731
    c1, c2 = cnt(p1), cnt(v)
    L += ["", "## Error types on student-passage answerable questions: Pipeline 1 vs refiner at θ = 0", "",
          "| error type | Pipeline 1 | refiner θ = 0 |", "|---|---|---|"] + [f"| {t} | {c1[t]} | {c2[t]} |" for t in types_]
    # how often the refiner's span covers the gold exactly when Pipeline 1 is too long
    tl = [g for g in new if not g["is_impossible"] and C.boundary(p1[g["id"]], gold_by[g["id"]]) == "too long (contains gold)"]
    fixed = sum(1 for g in tl if A.score(v[g["id"]], gold_by[g["id"]])[1] == 1)
    L += ["", f"Of {len(tl)} student answers where Pipeline 1 is too long, the refiner at θ = 0 makes {fixed} exact."]
    (A.HERE / "analysis/refiner_test.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/refiner_test.md")


if __name__ == "__main__":
    main()
