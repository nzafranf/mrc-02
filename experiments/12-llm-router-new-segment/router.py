"""12: route new-segment questions to an API LLM that answers from the passage, grounded and snapped (PREREG.md).

  python experiments/12-llm-router-new-segment/router.py call --split shift_dev_tune shift_dev_report
  python experiments/12-llm-router-new-segment/router.py evaluate
  python experiments/12-llm-router-new-segment/router.py call --split official_test     # routed questions only
  python experiments/12-llm-router-new-segment/router.py test-file
`call` makes one request per passage (all its routed questions), caches the raw response (with the model's
reasoning) in work/cache/, and writes the parsed, grounded answers to work/llm_<split>.jsonl; reruns resume.
`evaluate` scores R0 / R-all / R-unc(t) / R-cand(t) from those files only (no API), picks the system on
shift_dev_tune and writes analysis/results.md and work/selected.json. `test-file` writes
runs/<system>/preds_official_test.jsonl (gitignored) for mrc.make_submission --as-is.
Key: GEMINI_API_KEY from the environment only.
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/global"))
from mrc.ensemble import ensemble  # noqa: E402
from mrc.llm_api import ApiClient, extract  # noqa: E402
from mrc.official_metric import aggregate, best_threshold, normalize_answer, pair_scores, per_example  # noqa: E402
from mrc.test_segments import segmenter  # noqa: E402

MODEL, BACKEND = "gemma-4-31b-it", "gemini"
SEEDS = [13, 42, 87]
R09 = ROOT / "experiments/09-plm-reader-nbest/runs/xlmr_large"
R10 = ROOT / "experiments/10-data-shift-dev/kaggle/out/runs/xlmr_large"
WORK = HERE / "work"
TS = [round(0.1 * i, 1) for i in range(1, 10)]
N_CANDS = 5

PROMPT = """Bacalah paragraf berikut, lalu jawab setiap pertanyaan HANYA dengan potongan teks yang disalin persis dari \
paragraf: sesingkat mungkin, tetapi lengkap menjawab pertanyaan. Jika paragraf tidak memuat jawabannya, isi \
jawaban dengan string kosong "". Kandidat dari model pembaca hanya petunjuk: boleh dipakai atau tidak, tetapi \
jawaban harus tetap disalin dari paragraf.

Paragraf:
{passage}

Pertanyaan:
{questions}

Keluarkan hanya JSON berupa daftar, satu objek per pertanyaan, tanpa teks lain:
[{{"no": 1, "jawaban": "..."}}, ...]"""


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load(split, seed):
    d = (R10 if split.startswith("shift_dev") else R09) / f"seed{seed}"
    return {p["id"]: p for p in jl(d / f"preds_{split}.jsonl")}


def ens(split):
    return ensemble([load(split, k) for k in SEEDS], keep=N_CANDS)


def thresholds():
    """ENS+seg from 11: idk threshold on val_tune, new threshold on shift_dev_tune."""
    t = {}
    for name, split in (("idk", "val_tune"), ("new", "shift_dev_tune")):
        gold = jl(ROOT / f"data/processed/{split}.jsonl")
        t[name] = best_threshold(gold, ensemble([load(split, k) for k in SEEDS]))[0]
    return t


def r0_answer(e, seg_name, thr):
    return "" if e["na_prob"] > thr[seg_name] else e["pred"]


# ----------------------------------------------------------------------------- grounding
def ground(ans: str, passage: str):
    """(span, how): exact substring (case/space-insensitive), else best-F1 passage span if F1 >= 0.5, else None."""
    ans = " ".join(ans.split())
    if not ans:
        return "", "noans"
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", passage)]
    low = passage.casefold()
    flat = " ".join(passage.split()).casefold()
    if ans.casefold() in flat:
        # recover the original-casing span by token alignment
        n = len(ans.split())
        for i in range(len(toks) - n + 1):
            s = passage[toks[i][0]:toks[i + n - 1][1]]
            if " ".join(s.split()).casefold() == ans.casefold():
                return s, "exact"
        if ans.casefold() in low:
            i = low.index(ans.casefold())
            return passage[i:i + len(ans)], "exact"
    n = len(ans.split())
    best, best_f1 = None, 0.0
    for i in range(len(toks)):
        for j in range(i, min(len(toks), i + n + 5)):
            s = passage[toks[i][0]:toks[j][1]]
            f1 = pair_scores(s, ans)[1]
            if f1 > best_f1 or (f1 == best_f1 and best is not None and len(s) < len(best)):
                best, best_f1 = s, f1
    if best is not None and best_f1 >= 0.5:
        return best.strip(".,;:!?\"'()"), f"snap{best_f1:.2f}"
    return None, "ungrounded"


def parse(text: str):
    text = re.sub(r"<thought>.*?</thought>", "", text, flags=re.S)
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        items = json.loads(m.group(0))
        return {int(x["no"]): str(x.get("jawaban") or "") for x in items}
    except (ValueError, TypeError, KeyError):
        return None


# ----------------------------------------------------------------------------- call
def routed_ids(split, gold, e, seg):
    """shift-dev and val halves: every question (all systems are scored offline). Test: new-segment questions the selected
    system routes (work/selected.json)."""
    if split.startswith(("shift_dev", "val_")):  # labelled splits: every question, systems are scored offline (13)
        return [g["id"] for g in gold]
    sel = json.load(open(WORK / "selected.json"))
    t = sel["t"] if sel["system"] != "R-all" else 2.0
    return [g["id"] for g in gold if seg(g["context"]) == "new" and e[g["id"]]["p_best"] < t]


def cmd_call(a):
    client = ApiClient(BACKEND, model=MODEL, rpm=a.rpm, max_tokens=8192, timeout=300, cache_dir=WORK / "cache")
    seg = segmenter()
    for split in a.split:
        gold = jl(ROOT / f"data/processed/{split}.jsonl")
        e = ens(split)
        ids = set(routed_ids(split, gold, e, seg))
        by_ctx = defaultdict(list)
        for g in gold:
            if g["id"] in ids:
                by_ctx[g["context"]].append(g)
        out_path = WORK / f"llm_{split}.jsonl"
        done = {r["id"] for r in jl(out_path)} if out_path.exists() else set()
        todo = [(c, qs) for c, qs in by_ctx.items() if not all(q["id"] in done for q in qs)]
        print(f"{split}: {len(ids)} routed questions, {len(by_ctx)} passages, {len(todo)} to call", flush=True)
        lock, stop, count = threading.Lock(), threading.Event(), [0]

        def one(item):
            ctx, qs = item
            if stop.is_set():
                return
            qtext = []
            for i, q in enumerate(qs, 1):
                cands = " | ".join(json.dumps(c["text"], ensure_ascii=False) for c in e[q["id"]]["cands"])
                qtext.append(f"{i}. {q['question']}\n   Kandidat: {cands} | TIDAK ADA")
            msgs = [{"role": "user", "content": PROMPT.format(passage=ctx, questions="\n".join(qtext))}]
            try:
                rec = client.chat(msgs)
            except RuntimeError as err:
                if "daily quota" in str(err):  # nothing more can be done today
                    if not stop.is_set():
                        print(f"stopping: {err}", flush=True)
                    stop.set()
                else:  # e.g. persistent 503 on this passage: skip it, a rerun retries it
                    print(f"skipped one passage ({len(qs)} questions): {err}", flush=True)
                return
            text, _ = extract(rec)
            parsed = parse(text)
            rows = []
            for i, q in enumerate(qs, 1):
                raw = parsed.get(i) if parsed is not None else None
                span, how = ground(raw, ctx) if raw is not None else (None, "unparsed")
                rows.append(json.dumps({"id": q["id"], "raw": raw, "answer": span, "how": how, "key": rec["key"]},
                                       ensure_ascii=False))
            with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
                count[0] += 1
                if count[0] % 25 == 0:
                    print(f"  {count[0]}/{len(todo)} passages ({client.n_calls} new calls)", flush=True)

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(one, todo))
        print(f"{split}: done; new calls {client.n_calls}, cached {client.n_cached}", flush=True)


# ----------------------------------------------------------------------------- systems
def system_answers(system, t, gold, e, llm, seg, thr):
    out = {}
    for g in gold:
        i, sg = g["id"], seg(g["context"])
        r0 = r0_answer(e[i], sg, thr)
        ans = r0
        L = llm.get(i)
        use = sg == "new" and L is not None and L["answer"] is not None and (
            system == "R-all" or (system in ("R-unc", "R-cand") and e[i]["p_best"] < t))
        if use:
            ans = L["answer"]
            if system == "R-cand" and ans:
                best = max(e[i]["cands"], key=lambda c: pair_scores(c["text"], ans)[1], default=None)
                ans = best["text"] if best and pair_scores(best["text"], ans)[1] >= 0.5 else r0
        out[i] = {"pred": ans}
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
    return d.mean(), lo, hi, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n_boot)


def cmd_evaluate(a):
    seg, thr = segmenter(), thresholds()
    res, table = {}, []
    data = {}
    for split in ("shift_dev_tune", "shift_dev_report"):
        gold = jl(ROOT / f"data/processed/{split}.jsonl")
        llm = {r["id"]: r for r in jl(WORK / f"llm_{split}.jsonl")}
        assert len(llm) == len(gold), f"{split}: {len(llm)} of {len(gold)} answered; run `call` first"
        data[split] = (gold, ens(split), llm)
        for system, ts in (("R0", [None]), ("R-all", [None]), ("R-unc", TS), ("R-cand", TS)):
            for t in ts:
                sc = per_example(gold, system_answers(system, t, gold, data[split][1], llm, seg, thr))
                res[(system, t, split)] = sc
    for system, ts in (("R0", [None]), ("R-all", [None]), ("R-unc", TS), ("R-cand", TS)):
        for t in ts:
            tu, rp = (aggregate(res[(system, t, s)]) for s in ("shift_dev_tune", "shift_dev_report"))
            table.append((system, t, tu, rp))
    best_t = {s: max((r for r in table if r[0] == s), key=lambda r: r[2]["score"])[1] for s in ("R-unc", "R-cand")}
    best_t.update({"R0": None, "R-all": None})
    sel = max((r for r in table if r[0] != "R0" and r[1] == best_t[r[0]]), key=lambda r: r[2]["score"])
    json.dump({"system": sel[0], "t": sel[1], "tune_score": sel[2]["score"], "thr": thr},
              open(WORK / "selected.json", "w"), indent=1)

    rng = np.random.default_rng(0)
    gold_r = data["shift_dev_report"][0]
    comps = []
    for s in ("R-all", "R-unc", "R-cand"):
        d, lo, hi, p = boot(res[(s, best_t[s], "shift_dev_report")], res[("R0", None, "shift_dev_report")], gold_r,
                            a.n_boot, rng)
        comps.append((s, d, lo, hi, p))
    sel_c = next(c for c in comps if c[0] == sel[0])
    l1 = sel_c[1] >= 3 and sel_c[2] > 0

    # L2 / L3 over both shift-dev halves
    rec, tot, grounded, nonempty, hows = 0, 0, 0, 0, Counter()
    for split, (gold, e, llm) in data.items():
        for g in gold:
            L = llm[g["id"]]
            hows[L["how"].rstrip("0123456789.") if L["how"].startswith("snap") else L["how"]] += 1
            if L["raw"]:
                nonempty += 1
                grounded += L["how"] == "exact" or (L["how"].startswith("snap") and float(L["how"][4:]) >= 0.8)
            if g.get("answers") and r0_answer(e[g["id"]], "new", thr) == "":
                tot += 1
                f1 = max(pair_scores(L["answer"] or "", x["text"])[1] for x in g["answers"])
                rec += f1 >= 0.5
    l2, l3 = tot and rec / tot >= 0.5, nonempty and grounded / nonempty >= 0.95

    def row(r):
        s, t, tu, rp = r
        return (f"| {s} | {'' if t is None else t} | {tu['score']:.2f} | {rp['score']:.2f} | {rp['HasAns_f1']:.2f} | "
                f"{rp['NoAns_acc']:.2f} | {rp['pred_noans_rate']:.1f} |")
    lines = [
        "# 12 results (written by router.py evaluate)", "",
        f"LLM: {MODEL} ({BACKEND}). ENS+seg thresholds: idk {thr['idk']:.3f}, new {thr['new']:.3f}. All shift-dev "
        "questions are new-segment. t = ENS best-span probability below which a question is routed.", "",
        "| system | t | shift_dev_tune | shift_dev_report | SR HasAns F1 | SR NoAns acc | SR pred NA % |",
        "|---|---|---|---|---|---|---|", *[row(r) for r in table if r[0] in ("R0", "R-all")],
        *[row(r) for r in table if r[0] in ("R-unc", "R-cand")], "",
        f"Selected on shift_dev_tune: **{sel[0]}** t={sel[1]} (tune {sel[2]['score']:.2f}).", "",
        f"## Against R0 on shift_dev_report ({a.n_boot} passage resamples; each at its tune-chosen t)", "",
        "| system | mean diff | 95% CI | p |", "|---|---|---|---|",
        *[f"| {s} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] | {p:.4f} |" for s, d, lo, hi, p in comps], "",
        "## Expectations (PREREG.md)", "",
        f"- L1 (selected router beats R0 by at least 3, CI above 0): {'held' if l1 else 'failed'} "
        f"({sel_c[1]:+.2f}, [{sel_c[2]:.2f}, {sel_c[3]:.2f}]).",
        f"- L2 (LLM answers at least half of the answerable questions R0 abstains on, F1 >= 0.5): "
        f"{'held' if l2 else 'failed'} ({rec} of {tot}).",
        f"- L3 (at least 95% of non-empty LLM answers grounded, exact or snap F1 >= 0.8): "
        f"{'held' if l3 else 'failed'} ({grounded} of {nonempty}).",
        f"- Grounding outcomes, both halves: {dict(hows)}.", ""]
    out = HERE / "analysis/results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def cmd_test_file(a):
    seg = segmenter()
    sel = json.load(open(WORK / "selected.json"))
    thr = sel["thr"]
    gold = jl(ROOT / "data/processed/official_test.jsonl")
    e = ens("official_test")
    llm = {r["id"]: r for r in jl(WORK / "llm_official_test.jsonl")}
    need = routed_ids("official_test", gold, e, seg)
    missing = [i for i in need if i not in llm]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(need)} routed test questions have no LLM answer yet; run `call`")
    ans = system_answers(sel["system"], sel["t"], gold, e, llm, seg, thr)
    name = f"{sel['system']}_t{sel['t']}".replace("-", "_")
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "preds_official_test.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps({"id": g["id"], "pred": ans[g["id"]]["pred"], "segment": seg(g["context"])},
                               ensure_ascii=False) + "\n")
    na = Counter((seg(g["context"]), ans[g["id"]]["pred"] == "") for g in gold)
    hows = Counter(llm[i]["how"][:4] for i in need)
    print(f"wrote {out}; routed {len(need)}; grounding {dict(hows)}; unanswered idk "
          f"{100 * na[('idk', True)] / (na[('idk', True)] + na[('idk', False)]):.1f}%, new "
          f"{100 * na[('new', True)] / (na[('new', True)] + na[('new', False)]):.1f}%")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
c = sub.add_parser("call")
c.add_argument("--split", nargs="+", required=True)
c.add_argument("--rpm", type=float, default=12)
c.add_argument("--workers", type=int, default=1, help="parallel requests (the rpm limit still applies)")
ev = sub.add_parser("evaluate")
ev.add_argument("--n-boot", type=int, default=10000)
sub.add_parser("test-file")
a = ap.parse_args()
{"call": cmd_call, "evaluate": cmd_evaluate, "test-file": cmd_test_file}[a.cmd](a)
