"""Gold-span convention by passage source, and each trim operation's effect per test subset.

Analysis only: reuses ablate.pipeline (Model 1 rebuilt from its parts, chooser refit on val_tune as in stage 18).
Test gold is used only to score. Writes analysis/convention.md.
"""
import json, re, collections
import numpy as np
import ablate as A

ROOT = A.ROOT
seg_of = {json.loads(l)["id"]: json.loads(l)["segment"] for l in open(ROOT / "data/processed/official_test_segments.jsonl", encoding="utf-8")}

LEAD = r"^(tahun|sekitar|kira-kira|kurang lebih|alm\.|sejenis|pada|di|oleh|sebagai)\s"
FEATS = [
    ("mean words", None),
    ("1 word", lambda a: len(a.split()) == 1),
    ("5+ words", lambda a: len(a.split()) >= 5),
    ("bare 4-digit year", lambda a: bool(re.fullmatch(r"\d{4}", a.strip()))),
    ("starts with a lead word (tahun, sekitar, di, pada, oleh, ...)", lambda a: bool(re.match(LEAD, a, re.I))),
    ("contains sekitar / kira-kira / kurang lebih", lambda a: bool(re.search(r"\b(sekitar|kira-kira|kurang lebih)\b", a, re.I))),
    ("contains a parenthesis", lambda a: "(" in a),
    ("contains a citation [n]", lambda a: bool(re.search(r"\[\d+\]", a))),
    ("list (comma or ' dan ')", lambda a: ("," in a) or (" dan " in a)),
    ("question has 2+ distinct gold answers", "multi"),
]


def profile():
    groups = collections.defaultdict(list)
    for name, p in (("train", "data/raw/train.jsonl"), ("validation", "data/raw/validation.jsonl"), (None, "data/test/test_gold.jsonl")):
        for l in open(ROOT / p, encoding="utf-8"):
            r = json.loads(l)
            if r["is_impossible"]:
                continue
            groups[name or ("test IDK-MRC" if seg_of[r["id"]] == "idk" else "test student")].append(r)
    order = ["train", "validation", "test IDK-MRC", "test student"]
    L = ["| answerable questions | " + " | ".join(f"{k} (n={len(groups[k])})" for k in order) + " |",
         "|---|" + "---|" * len(order)]
    for f, fn in FEATS:
        row = []
        for k in order:
            rs = groups[k]
            if fn is None:
                row.append(f"{np.mean([len(r['answers'][0]['text'].split()) for r in rs]):.2f}")
            elif fn == "multi":
                row.append(f"{100 * np.mean([len({a['text'] for a in r['answers']}) > 1 for r in rs]):.1f}%")
            else:
                row.append(f"{100 * np.mean([fn(r['answers'][0]['text']) for r in rs]):.1f}%")
        L.append(f"| {f} | " + " | ".join(row) + " |")
    return L


def main():
    gold = A.jl(ROOT / "data/test/test_gold.jsonl")
    gold_by = {g["id"]: [x["text"] for x in g["answers"]] for g in gold}
    tau = A.SEL17["tau"]
    V = [
        ("none", "no trim", dict(tau=None, rules=())),
        ("contain", "containment snap only", dict(tau=tau, rules=())),
        ("lead", "lead-word rule only", dict(tau=None, rules=("lead",))),
        ("paren", "parenthesis rule only", dict(tau=None, rules=("paren",))),
        ("cite", "citation rule only", dict(tau=None, rules=("cite",))),
        ("list", "list rule only (rejected on validation)", dict(tau=None, rules=("list",))),
        ("full", "submitted trim (containment + cite, paren, lead)", dict()),
    ]
    P = {k: A.pipeline(**kw) for k, _, kw in V}
    rng = np.random.default_rng(0)
    L = ["# 36 · span convention by passage source (written by convention.py)", "",
         "Analysis only. Test gold used only to score; Model 1 rebuilt by ablate.pipeline, chooser refit on val_tune.", "",
         "## Gold-span profile (first reference of each answerable question)", ""] + profile() + [
         "", "## Each trim operation alone vs no trim, per test subset", "",
         "Δ = variant − no trim, score points on that subset; 95% CI from 10,000 passage-clustered paired resamples.", "",
         "| variant | IDK-MRC Δ [95% CI] | changed | student Δ [95% CI] | changed |", "|---|---|---|---|---|"]
    for k, d, _ in V[1:]:
        cells = []
        for sg in ("idk", "new"):
            gs = [g for g in gold if seg_of[g["id"]] == sg]
            a = [A.score(P[k][g["id"]], gold_by[g["id"]])[0] for g in gs]
            b = [A.score(P["none"][g["id"]], gold_by[g["id"]])[0] for g in gs]
            m, lo, hi = A.boot([g["context"] for g in gs], a, b, 10000, rng)
            ch = sum(P[k][g["id"]] != P["none"][g["id"]] for g in gs)
            cells += [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]", str(ch)]
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    (A.HERE / "analysis/convention.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote analysis/convention.md")


if __name__ == "__main__":
    main()
