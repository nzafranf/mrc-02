"""13: boundary module for LLM answers, and routing of IDK-MRC questions (PREREG.md). CPU only, no API calls.

  python experiments/13-llm-idk-route-boundary/run.py evaluate [--n-boot 10000]
  python experiments/13-llm-idk-route-boundary/run.py test-file --with-idk-routing {no,yes}
Inputs: Gemma answers from 12 (experiments/12-llm-router-new-segment/work/llm_<split>.jsonl; val halves made with
`router.py call --split val_tune val_report`), reader predictions from 09. `evaluate` writes analysis/results.md and
work/selected.json; `test-file` writes runs/<name>/preds_official_test.jsonl (gitignored).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R12 = ROOT / "experiments/12-llm-router-new-segment"
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.ensemble import ensemble  # noqa: E402
from mrc.official_metric import aggregate, best_threshold, normalize_answer, pair_scores, per_example  # noqa: E402
from mrc.test_segments import segmenter  # noqa: E402

SEEDS = [13, 42, 87]
R09 = ROOT / "experiments/09-plm-reader-nbest/runs/xlmr_large"
R10 = ROOT / "experiments/10-data-shift-dev/kaggle/out/runs/xlmr_large"
RS = [0.5, 0.6, 0.7, 0.8]
TS = [round(0.1 * i, 1) for i in range(1, 10)]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load(split, seed):
    d = (R10 if split.startswith("shift_dev") else R09) / f"seed{seed}"
    return {p["id"]: p for p in jl(d / f"preds_{split}.jsonl")}


def ens(split):
    return ensemble([load(split, k) for k in SEEDS], keep=20)


def thresholds():
    t = {}
    for name, split in (("idk", "val_tune"), ("new", "shift_dev_tune")):
        t[name] = best_threshold(jl(ROOT / f"data/processed/{split}.jsonl"),
                                 ensemble([load(split, k) for k in SEEDS]))[0]
    return t


def llm_answers(split):
    """{id: grounded LLM answer, or None when unparsed/ungrounded (the caller falls back to the reader)}."""
    return {r["id"]: r["answer"] for r in jl(R12 / f"work/llm_{split}.jsonl")}


def r0(e, sg, thr):
    return "" if e["na_prob"] > thr[sg] else e["pred"]


def qscore(pred, g):
    al = [a["text"] for a in g.get("answers", [])] or [""]
    s = [pair_scores(pred, a) for a in al]
    return (max(x[0] for x in s) + max(x[1] for x in s)) / 2


# ----------------------------------------------------------------------------- boundary module
def snap(ans, e, r):
    if not ans or r is None:
        return ans
    ok = [c for c in e["cands"] if pair_scores(c["text"], ans)[1] >= r]
    return max(ok, key=lambda c: c["p"])["text"] if ok else ans


def apply_rules(ans, rules):
    if not ans or not rules:
        return ans
    toks = ans.split()
    changed = True
    while changed and toks:
        changed = False
        for edge, w in rules:
            i = 0 if edge == "L" else -1
            if len(toks) > 1 and normalize_answer(toks[i]) == w:
                toks = toks[1:] if edge == "L" else toks[:-1]
                changed = True
    return " ".join(toks)


def boundary(ans, e, mod):
    return apply_rules(snap(ans, e, mod["r"]), mod["rules"])


def mine_rules(gold, e, llm, r):
    """Greedy edge-token rules on val_tune LLM answers (after snapping with r)."""
    base = {g["id"]: snap(llm[g["id"]], e[g["id"]], r) for g in gold if llm.get(g["id"])}
    cnt = Counter()
    for g in gold:
        p = base.get(g["id"])
        if not p or not g.get("answers"):
            continue
        a = max((x["text"] for x in g["answers"]), key=lambda t: pair_scores(p, t)[1])
        em, f1 = pair_scores(p, a)
        if em or not f1:
            continue
        P, G = normalize_answer(p).split(), normalize_answer(a).split()
        for i in range(len(P) - len(G) + 1):
            if P[i:i + len(G)] == G:
                cnt.update(("L", w) for w in P[:i])
                cnt.update(("R", w) for w in P[i + len(G):])
                break
    cands = [k for k, v in cnt.items() if v >= 3]
    rules = []
    gmap = {g["id"]: g for g in gold}
    while True:
        best, best_gain = None, 0.0
        for c in cands:
            if c in rules:
                continue
            gain, net = 0.0, 0
            for i, p in base.items():
                d = qscore(apply_rules(p, rules + [c]), gmap[i]) - qscore(apply_rules(p, rules), gmap[i])
                gain += d
                net += (d > 0) - (d < 0)
            if net >= 2 and gain > best_gain:
                best, best_gain = c, gain
        if best is None:
            return rules, dict(cnt)
        rules.append(best)


# ----------------------------------------------------------------------------- systems
def answers(gold, e, llm, seg, thr, mod, idk_route):
    """idk_route: None (reader only), "all", or a threshold t on p_best. New-segment questions always use the LLM."""
    out = {}
    for g in gold:
        i, sg = g["id"], seg(g["context"])
        a = r0(e[i], sg, thr)
        use = llm.get(i) is not None and (sg == "new" or idk_route == "all" or (
            isinstance(idk_route, float) and e[i]["p_best"] < idk_route))
        if use:
            a = boundary(llm[i], e[i], mod)
        out[i] = {"pred": a}
    return out


def boot(sa, sb, gold, n_boot, rng):
    d = np.array([sa[g["id"]]["score"] - sb[g["id"]]["score"] for g in gold]) * 100
    grp = defaultdict(list)
    for k, g in enumerate(gold):
        grp[g["context"]].append(k)
    sums = np.array([d[ix].sum() for ix in grp.values()])
    sizes = np.array([len(ix) for ix in grp.values()])
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d.mean(), lo, hi


def fm(m):
    return f"{m['score']:.2f} | {m['exact']:.2f} | {m['f1']:.2f}"


def cmd_evaluate(a):
    seg, thr = segmenter(), thresholds()
    G = {s: jl(ROOT / f"data/processed/{s}.jsonl") for s in ("val_tune", "val_report")}
    E = {s: ens(s) for s in G}
    L = {s: llm_answers(s) for s in G}
    for s in G:
        assert len(L[s]) == len(G[s]), f"{s}: {len(L[s])} of {len(G[s])} LLM answers; run router.py call first"

    # Part A: boundary module, scored on the questions where the LLM gave a non-empty answer
    def llm_only(split, mod):
        gold = [g for g in G[split] if L[split][g["id"]]]
        return gold, per_example(gold, {g["id"]: {"pred": boundary(L[split][g["id"]], E[split][g["id"]], mod)}
                                         for g in gold})
    mods = {"B0": {"r": None, "rules": []}}
    mined = {}
    for r in RS:
        mods[f"B-snap({r})"] = {"r": r, "rules": []}
    for r in [None] + RS:
        rules, cnt = mine_rules(G["val_tune"], E["val_tune"], L["val_tune"], r)
        mined[r] = rules
        name = "B-rules" if r is None else f"B-snap({r})+B-rules"
        mods[name] = {"r": r, "rules": rules}
    rowsA, scA = [], {}
    for name, mod in mods.items():
        tu = aggregate(llm_only("val_tune", mod)[1])
        gr, sr = llm_only("val_report", mod)
        scA[name] = (tu, aggregate(sr), sr, gr)
        rowsA.append(f"| {name} | {len(mod['rules'])} | {fm(tu)} | {fm(aggregate(sr))} |")
    selA = max(mods, key=lambda n: scA[n][0]["score"])
    rng = np.random.default_rng(0)
    dA = boot(scA[selA][2], scA["B0"][2], scA["B0"][3], a.n_boot, rng)
    emA = scA[selA][1]["exact"] - scA["B0"][1]["exact"]
    m1 = dA[1] > 0 and emA >= 2

    # Part B: IDK routing with the selected module
    mod = mods[selA]
    idk = {s: [g for g in G[s] if seg(g["context"]) == "idk"] for s in G}
    rowsB, scB = [], {}
    for name, route in [("I0", None), ("I-all", "all")] + [(f"I-unc({t})", t) for t in TS]:
        res = {s: per_example(idk[s], answers(idk[s], E[s], L[s], seg, thr, mod, route)) for s in G}
        scB[name] = (aggregate(res["val_tune"]), aggregate(res["val_report"]), res["val_report"], route)
        rowsB.append(f"| {name} | {fm(scB[name][0])} | {fm(scB[name][1])} | {scB[name][1]['NoAns_acc']:.2f} | "
                     f"{scB[name][1]['HasAns_f1']:.2f} |")
    selB = max((n for n in scB if n != "I0"), key=lambda n: scB[n][0]["score"])
    m2 = scB["I-all"][1]["score"] < scB["I0"][1]["score"]
    dB = boot(scB[selB][2], scB["I0"][2], idk["val_report"], a.n_boot, rng)
    m3 = dB[1] > 0

    # whole val_report for the record: 12 (B0, no idk routing), #3, #4
    def whole(m, route):
        return aggregate(per_example(G["val_report"], answers(G["val_report"], E["val_report"], L["val_report"],
                                                               seg, thr, m, route)))
    w12, w3, w4 = whole(mods["B0"], None), whole(mod, None), whole(mod, scB[selB][3])

    json.dump({"boundary": selA, "r": mod["r"], "rules": mod["rules"], "idk_route": scB[selB][3], "idk_system": selB,
               "m3": bool(m3), "thr": thr}, open(HERE / "work/selected.json", "w"), indent=1)
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join([
        "# 13 results (written by run.py evaluate)", "",
        "Scores are official score | EM | F1. LLM: gemma-4-31b-it, 12 prompt and grounding.", "",
        "## Part A: boundary module on the LLM's non-empty answers", "",
        "| module | rules | val_tune score / EM / F1 | | | val_report score / EM / F1 | | |", "|---|---|---|---|---|---|---|---|",
        *rowsA, "",
        f"Rules mined (edge, token), by snap r: " + "; ".join(f"{r}: {mined[r]}" for r in mined), "",
        f"Selected on val_tune: **{selA}**. val_report vs B0: score {dA[0]:+.2f} [{dA[1]:.2f}, {dA[2]:.2f}], "
        f"EM {emA:+.2f}.", "",
        "## Part B: routing IDK-MRC questions (idk questions only; selected module on LLM answers)", "",
        "| system | val_tune score / EM / F1 | | | val_report score / EM / F1 | | | VR NoAns acc | VR HasAns F1 |",
        "|---|---|---|---|---|---|---|---|---|", *rowsB, "",
        f"Selected on val_tune: **{selB}**. val_report vs I0: {dB[0]:+.2f} [{dB[1]:.2f}, {dB[2]:.2f}].", "",
        "## Whole val_report", "",
        f"| system | score / EM / F1 | | |\n|---|---|---|---|\n| 12 (#2) | {fm(w12)} |\n| #3 (+ boundary) | {fm(w3)} |\n"
        f"| #4 (+ IDK routing) | {fm(w4)} |", "",
        "## Expectations (PREREG.md)", "",
        f"- M1 (module raises LLM answers' score, CI above 0, and EM by at least 2): {'held' if m1 else 'failed'}.",
        f"- M2 (I-all below I0 on idk questions): {'held' if m2 else 'failed'}.",
        f"- M3 (selected IDK routing beats I0, CI above 0): {'held' if m3 else 'failed'}.", ""]), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def cmd_test_file(a):
    seg = segmenter()
    sel = json.load(open(HERE / "work/selected.json"))
    thr, mod = sel["thr"], {"r": sel["r"], "rules": [tuple(x) for x in sel["rules"]]}
    gold = jl(ROOT / "data/processed/official_test.jsonl")
    e, llm = ens("official_test"), llm_answers("official_test")
    route = sel["idk_route"] if a.with_idk_routing == "yes" else None
    if route is not None and not sel["m3"]:
        raise SystemExit("M3 failed: IDK routing is not submitted (PREREG.md)")
    need = [g["id"] for g in gold if seg(g["context"]) == "new" or route == "all" or (
        isinstance(route, float) and e[g["id"]]["p_best"] < route)]
    missing = [i for i in need if i not in llm]
    if missing:
        raise SystemExit(f"{len(missing)} routed test questions lack an LLM answer; call them first")
    ans = answers(gold, e, llm, seg, thr, mod, route)
    name = "boundary" + ("_idk" if route is not None else "")
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps({"id": g["id"], "pred": ans[g["id"]]["pred"]}, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
tf = sub.add_parser("test-file")
tf.add_argument("--with-idk-routing", choices=["no", "yes"], required=True)
a = ap.parse_args()
(HERE / "work").mkdir(exist_ok=True)
{"evaluate": cmd_evaluate, "test-file": cmd_test_file}[a.cmd](a)
