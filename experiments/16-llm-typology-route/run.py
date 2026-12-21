"""16: route IDK-MRC-segment questions to Gemma by question type (PREREG.md).

  python experiments/16-llm-typology-route/run.py evaluate            # val only, no API
  python experiments/16-llm-typology-route/run.py call --workers 4    # test passages with an IDK-MRC "who" question
  python experiments/16-llm-typology-route/run.py test-file           # #2 + T-who -> runs/T_who/preds_official_test.jsonl
Gemma answers on val come from 12/work/llm_val_*.jsonl (12's prompt and grounding, called in 13). Test calls use
12's prompt, candidates and grounding unchanged, with every question of the passage in one call, as on val.
Key: GEMINI_API_KEY from the environment only.
"""
import argparse
import json
import threading
import types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def load_module(path, cut, name):
    m = types.ModuleType(name)
    m.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8").split(cut)[0], str(path), "exec"), m.__dict__)
    return m


R = load_module(EXP / "12-llm-router-new-segment/router.py", "\nap = argparse", "router12")
Q = load_module(EXP / "15-analysis-span-typology/errors.py", "\ndef main", "errors15")
ROOT, WORK = R.ROOT, HERE / "work"
TYPES = ["what", "who", "when", "where", "num", "why", "how", "other"]


def qscore(pred, g):
    em, f1 = Q.scores(pred, g)
    return (em + f1) / 2


def per_question(split, seg, thr):
    gold = [g for g in R.jl(ROOT / f"data/processed/{split}.jsonl") if seg(g["context"]) == "idk"]
    e = R.ens(split)
    llm = {r["id"]: r for r in R.jl(R.WORK / f"llm_{split}.jsonl")}
    rows = []
    for g in gold:
        r0 = R.r0_answer(e[g["id"]], "idk", thr)
        a = llm[g["id"]]["answer"]
        gm = r0 if a is None else a
        rows.append({"id": g["id"], "ctx": g["context"], "qtype": Q.qtype(g["question"]),
                     "reader": qscore(r0, g), "gemma": qscore(gm, g), "em_r": Q.scores(r0, g)[0],
                     "em_g": Q.scores(gm, g)[0], "f1_r": Q.scores(r0, g)[1], "f1_g": Q.scores(gm, g)[1]})
    return rows


def route(rows, types_):
    return {r["id"]: (r["gemma"] if r["qtype"] in types_ else r["reader"]) for r in rows}


def boot(rows, a, b, n_boot, rng):
    grp = defaultdict(list)
    for r in rows:
        grp[r["ctx"]].append(100 * (a[r["id"]] - b[r["id"]]))
    sums = np.array([sum(v) for v in grp.values()])
    sizes = np.array([len(v) for v in grp.values()])
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    bs = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return sums.sum() / sizes.sum(), lo, hi, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n_boot)


def cmd_evaluate(a):
    seg, thr = R.segmenter(), R.thresholds()
    tune, rep = per_question("val_tune", seg, thr), per_question("val_report", seg, thr)
    by = {t: [r for r in tune if r["qtype"] == t] for t in TYPES}
    sel = sorted(t for t, rs in by.items() if len(rs) >= 20 and np.mean([r["gemma"] - r["reader"] for r in rs]) > 0)
    assert sel == ["what", "who"], f"T-sel types on val_tune: {sel} (PREREG expects what, who)"
    rng = np.random.default_rng(0)
    I0 = {r["id"]: r["reader"] for r in rep}
    Tw, Ts = route(rep, {"who"}), route(rep, set(sel))
    who = [r for r in rep if r["qtype"] == "who"]
    y1 = boot(who, Tw, I0, a.n_boot, rng)
    y2 = boot(rep, Tw, I0, a.n_boot, rng)
    y3 = boot(rep, Ts, Tw, a.n_boot, rng)
    ts_i0 = boot(rep, Ts, I0, a.n_boot, rng)

    def agg(rows, s, kind):
        m = {r["id"]: r for r in rows}
        em = np.mean([m[i]["em_g"] if s[i] == m[i]["gemma"] and m[i]["qtype"] in kind else m[i]["em_r"] for i in s])
        f1 = np.mean([m[i]["f1_g"] if s[i] == m[i]["gemma"] and m[i]["qtype"] in kind else m[i]["f1_r"] for i in s])
        return f"{100 * np.mean(list(s.values())):.2f} / {100 * em:.2f} / {100 * f1:.2f}"

    L = ["# 16 results (written by run.py evaluate)", "",
         "IDK-MRC-segment questions only; score / EM / F1; contrasts paired, "
         f"{a.n_boot} passage-clustered resamples.", "",
         "## By question type (Gemma − reader)", "",
         "| qtype | val_tune n | val_tune diff | val_report n | val_report reader | val_report Gemma | val_report diff | 95% CI |",
         "|---|---|---|---|---|---|---|---|"]
    for t in TYPES:
        rt = [r for r in rep if r["qtype"] == t]
        if not rt:
            continue
        dt = 100 * np.mean([r["gemma"] - r["reader"] for r in by[t]]) if by[t] else float("nan")
        d, lo, hi, _ = boot(rt, {r["id"]: r["gemma"] for r in rt}, {r["id"]: r["reader"] for r in rt}, a.n_boot, rng)
        L.append(f"| {t} | {len(by[t])} | {dt:+.2f} | {len(rt)} | {100 * np.mean([r['reader'] for r in rt]):.1f} | "
                 f"{100 * np.mean([r['gemma'] for r in rt]):.1f} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] |")
    L += ["", "## Systems on val_report IDK-MRC questions", "", "| system | score / EM / F1 |", "|---|---|",
          f"| I0 (#2) | {agg(rep, I0, set())} |", f"| T-who | {agg(rep, Tw, {'who'})} |",
          f"| T-sel ({', '.join(sel)}) | {agg(rep, Ts, set(sel))} |", "",
          "## Expectations (PREREG.md)", "",
          f"- Y1 (T-who beats I0 on the {len(who)} 'who' questions, CI above 0): "
          f"{'held' if y1[1] > 0 else 'failed'} ({y1[0]:+.2f} [{y1[1]:.2f}, {y1[2]:.2f}], p {y1[3]:.4f}).",
          f"- Y2 (T-who beats I0 on all {len(rep)} IDK-MRC questions, point estimate above 0): "
          f"{'held' if y2[0] > 0 else 'failed'} ({y2[0]:+.2f} [{y2[1]:.2f}, {y2[2]:.2f}], p {y2[3]:.4f}).",
          f"- Y3 (T-sel not better than T-who): {'held' if not y3[1] > 0 else 'failed'} "
          f"({y3[0]:+.2f} [{y3[1]:.2f}, {y3[2]:.2f}]); T-sel vs I0 {ts_i0[0]:+.2f} [{ts_i0[1]:.2f}, {ts_i0[2]:.2f}].",
          f"- Submission rule (Y1 and Y2 point estimate above 0): {'submit #2 + T-who' if y1[1] > 0 and y2[0] > 0 else 'no submission'}.",
          ""]
    WORK.mkdir(exist_ok=True)
    json.dump({"submit": bool(y1[1] > 0 and y2[0] > 0), "types": ["who"], "thr": thr}, open(WORK / "selected.json", "w"), indent=1)
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def test_passages(seg):
    gold = R.jl(ROOT / "data/processed/official_test.jsonl")
    ctxs = {g["context"] for g in gold if seg(g["context"]) == "idk" and Q.qtype(g["question"]) == "who"}
    by = defaultdict(list)
    for g in gold:
        if g["context"] in ctxs:
            by[g["context"]].append(g)
    return gold, by


def cmd_call(a):
    sel = json.load(open(WORK / "selected.json"))
    if not sel["submit"]:
        raise SystemExit("the submission rule did not pass (work/selected.json); no test calls")
    seg = R.segmenter()
    _, by = test_passages(seg)
    e = R.ens("official_test")
    client = R.ApiClient(R.BACKEND, model=R.MODEL, rpm=a.rpm, max_tokens=8192, timeout=300, cache_dir=R.WORK / "cache")
    out = WORK / "llm_official_test_idk.jsonl"
    done = {r["id"] for r in R.jl(out)} if out.exists() else set()
    todo = [(c, qs) for c, qs in by.items() if not all(q["id"] in done for q in qs)]
    print(f"{len(by)} passages, {sum(len(v) for v in by.values())} questions, {len(todo)} to call", flush=True)
    lock = threading.Lock()

    def one(item):
        ctx, qs = item
        qtext = []
        for i, q in enumerate(qs, 1):
            cands = " | ".join(json.dumps(c["text"], ensure_ascii=False) for c in e[q["id"]]["cands"])
            qtext.append(f"{i}. {q['question']}\n   Kandidat: {cands} | TIDAK ADA")
        try:
            rec = client.chat([{"role": "user", "content": R.PROMPT.format(passage=ctx, questions="\n".join(qtext))}])
        except RuntimeError as err:
            print(f"skipped one passage: {err}", flush=True)
            return
        parsed = R.parse(R.extract(rec)[0])
        rows = []
        for i, q in enumerate(qs, 1):
            raw = parsed.get(i) if parsed is not None else None
            span, how = R.ground(raw, ctx) if raw is not None else (None, "unparsed")
            rows.append(json.dumps({"id": q["id"], "raw": raw, "answer": span, "how": how, "key": rec["key"]},
                                   ensure_ascii=False))
        with lock, open(out, "a", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    print(f"done; new calls {client.n_calls}, cached {client.n_cached}")


def cmd_test_file(a):
    seg = R.segmenter()
    gold, _ = test_passages(seg)
    llm = {r["id"]: r for r in R.jl(WORK / "llm_official_test_idk.jsonl")}
    base = {r["id"]: r for r in R.jl(EXP / "12-llm-router-new-segment/runs/R_all_tNone/preds_official_test.jsonl")}
    need = [g["id"] for g in gold if seg(g["context"]) == "idk" and Q.qtype(g["question"]) == "who"]
    missing = [i for i in need if i not in llm]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(need)} routed questions have no Gemma answer; run `call`")
    out = HERE / "runs/T_who"
    out.mkdir(parents=True, exist_ok=True)
    changed = 0
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            p = base[g["id"]]["pred"]
            if g["id"] in need and llm[g["id"]]["answer"] is not None:
                changed += llm[g["id"]]["answer"] != p
                p = llm[g["id"]]["answer"]
            f.write(json.dumps({"id": g["id"], "pred": p}, ensure_ascii=False) + "\n")
    print(f"wrote {out}; routed {len(need)}, changed vs #2 {changed}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
c = sub.add_parser("call")
c.add_argument("--rpm", type=float, default=15)
c.add_argument("--workers", type=int, default=4)
sub.add_parser("test-file")
a = ap.parse_args()
WORK.mkdir(exist_ok=True)
{"evaluate": cmd_evaluate, "call": cmd_call, "test-file": cmd_test_file}[a.cmd](a)
