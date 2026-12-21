"""19: build the refiner's marked inputs (PREREG.md) into kaggle/data/ (gitignored; uploaded as a private dataset).

  python experiments/19-span-refiner/build_data.py
train_refine.jsonl: raw train answerable questions, 2 examples each, region = gold widened, marked « ... ».
<split>_refine.jsonl: Gemma's non-empty grounded answers marked in their passage, for val_tune (epoch selection),
val_report, shift_dev_tune, shift_dev_report, official_test (no gold). Ids are the question ids.
"""
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "kaggle/data"
L, R = "« ", " »"
COUNTS = [0, 1, 2, 3, 5]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def mark(ctx, s, e, answers, strict=True):
    """Insert the marks around [s, e); return (context, answers with shifted answer_start)."""
    def shift(p):
        return p + (len(L) if p >= s else 0) + (len(R) if p >= e else 0)
    new = ctx[:s] + L + ctx[s:e] + R + ctx[e:]
    ans = [{"text": a["text"], "answer_start": shift(a["answer_start"])} for a in answers]
    if strict:
        for a in ans:
            assert new[a["answer_start"]:a["answer_start"] + len(a["text"])] == a["text"]
    return new, ans


def widen(ctx, s, e, rng):
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", ctx)]
    i = next(k for k, t in enumerate(toks) if t[1] > s)
    j = max(k for k, t in enumerate(toks) if t[0] < e)
    if rng.random() < 0.25:
        return s, e
    if rng.random() < 0.5:
        while True:
            kl, kr = rng.choice(COUNTS), rng.choice(COUNTS)
            if kl or kr:
                break
        i2, j2 = max(0, i - kl), min(len(toks) - 1, j + kr)
    else:
        side = rng.choice(["L", "R", "LR"])
        i2, j2 = i, j
        if "L" in side:
            while i2 > 0 and not re.search(r"[,;.]$", ctx[toks[i2 - 1][0]:toks[i2 - 1][1]]):
                i2 -= 1
        if "R" in side:
            while j2 < len(toks) - 1 and not re.search(r"[,;.]$", ctx[toks[j2][0]:toks[j2][1]]):
                j2 += 1
    if j2 - i2 + 1 > 40:
        i2, j2 = max(i2, i - 20), min(j2, j + 20)
    return min(s, toks[i2][0]), max(e, toks[j2][1])


def train_set():
    rng = random.Random(0)
    rows = []
    for r in jl(ROOT / "data/raw/train.jsonl"):
        if r.get("is_impossible") or not r.get("answers") or not r["answers"][0]["text"]:
            continue
        a = r["answers"][0]
        s, e = a["answer_start"], a["answer_start"] + len(a["text"])
        if r["context"][s:e] != a["text"]:
            continue
        for k in "ab":
            ws, we = widen(r["context"], s, e, rng)
            rows.append({"id": f"{r['id']}_{k}", "question": r["question"], "context": mark(r["context"], ws, we, [a])[0],
                         "answers": [{"text": a["text"], "answer_start": a["answer_start"] + len(L)}],
                         "is_impossible": False})
            assert rows[-1]["context"][rows[-1]["answers"][0]["answer_start"]:].startswith(a["text"])
    return rows


def locate(ctx, ans):
    i = ctx.find(ans)
    if i < 0:
        i = ctx.casefold().find(ans.casefold())
    return (i, i + len(ans)) if i >= 0 else None


def eval_set(split, llm_file):
    llm = {r["id"]: r["answer"] for r in jl(llm_file)}
    rows, miss = [], 0
    for g in jl(ROOT / f"data/processed/{split}.jsonl"):
        a = llm.get(g["id"])
        if not a:
            continue
        sp = locate(g["context"], a)
        if sp is None:
            miss += 1
            continue
        ctx, ans = mark(g["context"], *sp, g.get("answers", []), strict=False)
        rows.append({"id": g["id"], "question": g["question"], "context": ctx, "answers": ans,
                     "is_impossible": not ans, "region": [sp[0] + len(L), sp[1] + len(L)]})
    return rows, miss


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = train_set()
    sets = {"train_refine": (tr, 0)}
    w12 = ROOT / "experiments/12-llm-router-new-segment/work"
    for sp in ("val_tune", "val_report", "shift_dev_tune", "shift_dev_report", "official_test"):
        sets[f"{sp}_refine"] = eval_set(sp, w12 / f"llm_{sp}.jsonl")
    for name, (rows, miss) in sets.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{name}: {len(rows)} rows, {miss} answers not located")
    same = sum(r["context"].split(L)[1].split(R)[0] == r["answers"][0]["text"] for r in tr)
    print(f"train: region == gold in {100 * same / len(tr):.1f}%")


if __name__ == "__main__":
    main()
