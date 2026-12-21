"""14: naive-call baseline and ablation of 12's design, same model (PREREG.md).

  python experiments/14-llm-naive-baseline-ablation/run.py call --workers 6 --rpm 15
  python experiments/14-llm-naive-baseline-ablation/run.py evaluate
`call` runs prompts P-bare and P-copy on shift_dev_tune, shift_dev_report and the new-segment questions of
val_tune / val_report (one request per passage, cached in work/cache/, gitignored; reruns resume). P-12 answers are
read from 12's work/. `evaluate` writes analysis/results.md. Grounding, parsing, reader fallback and the bootstrap are
12's own functions (router.py), loaded unchanged. Key: GEMINI_API_KEY from the environment only.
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
ROUTER = HERE.parent / "12-llm-router-new-segment" / "router.py"
R = types.ModuleType("router12")
R.__file__ = str(ROUTER)
exec(compile(ROUTER.read_text(encoding="utf-8").split("\nap = argparse")[0], str(ROUTER), "exec"), R.__dict__)
ROOT, WORK = R.ROOT, HERE / "work"

FORMAT = """Keluarkan hanya JSON berupa daftar, satu objek per pertanyaan, tanpa teks lain:
[{{"no": 1, "jawaban": "..."}}, ...]"""
PROMPTS = {
    "bare": """Jawablah setiap pertanyaan berdasarkan paragraf berikut. Jika paragraf tidak memuat jawabannya, isi \
jawaban dengan string kosong "".

Paragraf:
{passage}

Pertanyaan:
{questions}

""" + FORMAT,
    "copy": """Bacalah paragraf berikut, lalu jawab setiap pertanyaan HANYA dengan potongan teks yang disalin persis dari \
paragraf: sesingkat mungkin, tetapi lengkap menjawab pertanyaan. Jika paragraf tidak memuat jawabannya, isi \
jawaban dengan string kosong "".

Paragraf:
{passage}

Pertanyaan:
{questions}

""" + FORMAT,
}
SPLITS = ["shift_dev_tune", "shift_dev_report", "val_tune", "val_report"]


def gold_new(split, seg):
    return [g for g in R.jl(ROOT / f"data/processed/{split}.jsonl") if seg(g["context"]) == "new"]


def cmd_call(a):
    client = R.ApiClient(R.BACKEND, model=R.MODEL, rpm=a.rpm, max_tokens=8192, timeout=300, cache_dir=WORK / "cache")
    seg = R.segmenter()
    for split in SPLITS:
        by_ctx = defaultdict(list)
        for g in gold_new(split, seg):
            by_ctx[g["context"]].append(g)
        for pid, prompt in PROMPTS.items():
            out = WORK / f"llm_{pid}_{split}.jsonl"
            done = {r["id"] for r in R.jl(out)} if out.exists() else set()
            todo = [(c, qs) for c, qs in by_ctx.items() if not all(q["id"] in done for q in qs)]
            print(f"{pid} {split}: {len(by_ctx)} passages, {len(todo)} to call", flush=True)
            lock, stop = threading.Lock(), threading.Event()

            def one(item):
                ctx, qs = item
                if stop.is_set():
                    return
                qtext = "\n".join(f"{i}. {q['question']}" for i, q in enumerate(qs, 1))
                try:
                    rec = client.chat([{"role": "user", "content": prompt.format(passage=ctx, questions=qtext)}])
                except RuntimeError as err:
                    if "daily quota" in str(err):
                        stop.set()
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
            if stop.is_set():
                raise SystemExit("daily quota reached; rerun tomorrow")
    print(f"done; new calls {client.n_calls}, cached {client.n_cached}")


def systems(gold, e, thr, rows):
    """{system: {id: {"pred": ...}}} from {prompt: {id: llm row}}."""
    out = defaultdict(dict)
    for g in gold:
        i = g["id"]
        r0 = R.r0_answer(e[i], "new", thr)
        for pid, name in (("bare", "N"), ("copy", "C"), ("p12", "F")):
            L = rows[pid][i]
            out[name + ("-raw" if name == "F" else "")][i] = {"pred": L["raw"] or ""}
            out[name + ("" if name == "F" else "+G")][i] = {"pred": r0 if L["answer"] is None else L["answer"]}
        out["R0 (reader)"][i] = {"pred": r0}
    return out


ORDER = ["R0 (reader)", "N", "N+G", "C", "C+G", "F-raw", "F"]
CONTRASTS = [("D1 whole design", "F", "N"), ("D2 grounding, naive", "N+G", "N"), ("D2 grounding, copy", "C+G", "C"),
             ("D2 grounding, 12", "F", "F-raw"), ("D3 copy instruction", "C+G", "N+G"),
             ("D4 candidates", "F", "C+G")]


def cmd_evaluate(a):
    seg, thr = R.segmenter(), R.thresholds()
    sets = {"shift_dev_report": ["shift_dev_report"], "val_new": ["val_tune", "val_report"],
            "shift_dev_tune": ["shift_dev_tune"]}
    lines = ["# 14 results (written by run.py evaluate)", "",
             f"LLM: {R.MODEL}. Systems and contrasts as in PREREG.md. Score / EM / F1; contrasts are paired, "
             f"{a.n_boot} passage-clustered resamples (CI on the score).", ""]
    verdict = {}
    for set_name, splits in sets.items():
        gold, e, rows = [], {}, {"bare": {}, "copy": {}, "p12": {}}
        for s in splits:
            gold += gold_new(s, seg)
            e.update(R.ens(s))
            for pid in ("bare", "copy"):
                rows[pid].update({r["id"]: r for r in R.jl(WORK / f"llm_{pid}_{s}.jsonl")})
            rows["p12"].update({r["id"]: r for r in R.jl(R.WORK / f"llm_{s}.jsonl")})
        for pid, d in rows.items():
            miss = [g["id"] for g in gold if g["id"] not in d]
            assert not miss, f"{set_name}: {len(miss)} questions missing for {pid}; run `call` first"
        sysd = systems(gold, e, thr, rows)
        sc = {k: R.per_example(gold, v) for k, v in sysd.items()}
        ag = {k: R.aggregate(v) for k, v in sc.items()}
        hows = {pid: sum(rows[pid][g["id"]]["how"] == "exact" for g in gold) for pid in rows}
        nonempty = {pid: sum(bool(rows[pid][g["id"]]["raw"]) for g in gold) for pid in rows}
        lines += [f"## {set_name} ({len(gold)} questions, {len({g['context'] for g in gold})} passages)", "",
                  "| system | score | EM | F1 | unanswered % | exact-substring share of non-empty raw answers |",
                  "|---|---|---|---|---|---|"]
        for k in ORDER:
            pid = {"N": "bare", "C": "copy", "F-raw": "p12"}.get(k)
            ex = f"{100 * hows[pid] / max(nonempty[pid], 1):.0f}% ({hows[pid]}/{nonempty[pid]})" if pid else ""
            m = ag[k]
            lines.append(f"| {k} | {m['score']:.2f} | {m['exact']:.2f} | {m['f1']:.2f} | "
                         f"{m['pred_noans_rate']:.1f} | {ex} |")
        lines += ["", "| contrast | systems | score diff | 95% CI | p | EM diff | F1 diff |", "|---|---|---|---|---|---|---|"]
        rng = np.random.default_rng(0)
        for name, x, y in CONTRASTS:
            d, lo, hi, p = R.boot(sc[x], sc[y], gold, a.n_boot, rng)
            dem, df1 = ag[x]["exact"] - ag[y]["exact"], ag[x]["f1"] - ag[y]["f1"]
            verdict[(set_name, name)] = (d, lo, hi, dem, df1)
            lines.append(f"| {name} | {x} − {y} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] | {p:.4f} | {dem:+.2f} | {df1:+.2f} |")
        lines.append("")
    d1 = verdict[("shift_dev_report", "D1 whole design")]
    d2 = verdict[("shift_dev_report", "D2 grounding, naive")]
    z1 = d1[1] > 0 and d1[3] > d1[4]
    lines += ["## Expectations (PREREG.md, on shift_dev_report)", "",
              f"- Z1 (F beats N, CI above 0, EM gap larger than F1 gap): {'held' if z1 else 'failed'} "
              f"({d1[0]:+.2f} [{d1[1]:.2f}, {d1[2]:.2f}]; EM {d1[3]:+.2f}, F1 {d1[4]:+.2f}).",
              f"- Z2 (grounding adds at least +1 to the naive call): {'held' if d2[0] >= 1 else 'failed'} "
              f"({d2[0]:+.2f}).",
              f"- Z3 (candidates, exploratory): {verdict[('shift_dev_report', 'D4 candidates')][0]:+.2f} "
              f"[{verdict[('shift_dev_report', 'D4 candidates')][1]:.2f}, "
              f"{verdict[('shift_dev_report', 'D4 candidates')][2]:.2f}].", ""]
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
c = sub.add_parser("call")
c.add_argument("--rpm", type=float, default=15)
c.add_argument("--workers", type=int, default=6)
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
a = ap.parse_args()
WORK.mkdir(exist_ok=True)
{"call": cmd_call, "evaluate": cmd_evaluate}[a.cmd](a)
