"""Decontaminated IDK-MRC as extra training data, and a tune/report split of the official validation set.

  python experiments/global/run.py mrc.prepare_external

1. Downloads public IDK-MRC (Putri and Oh, 2022; huggingface rifkiaputri/idk-mrc) to data/external/idk-mrc/
   (gitignored; this script re-creates it).
2. Writes data/processed/idk_extra.jsonl: every IDK-MRC question (train, valid and test splits) that is NOT
   - in our train already (same passage and question), or
   - leaky: its passage shares any 8-word sequence with a validation or test passage, or its question equals a
     validation or test question.
   Matching uses letters and digits only, because IDK-MRC has broken characters ("Fran�ois") that would defeat
   exact matching. IDK-MRC contains gold for validation and for 853 test questions, so this filter is what keeps test
   gold out of training (brief: no test gold; TA: external data allowed if leakage is handled).
3. Splits data/processed/official_val.jsonl into val_tune.jsonl (selection: epoch, NA threshold, any tuning) and
   val_report.jsonl (reported only, never tuned on), 50/50 by passage group, stratified by answerability, seed 13.
   Ids go to data/splits/val_{tune,report}_ids.txt.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter

from mrc.paths import DATA, PROC, RAW, SPLITS

EXT = DATA / "external/idk-mrc"
SEED, SHINGLE = 13, 8


def key(s: str) -> str:
    """Letters and digits only, casefolded: robust to punctuation, spacing and IDK-MRC's broken characters."""
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(re.findall(r"[^\W_]+", s.replace("�", " ")))


def shingles(s: str, n: int = SHINGLE) -> set[str]:
    w = key(s).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def download() -> None:
    from huggingface_hub import hf_hub_download
    EXT.mkdir(parents=True, exist_ok=True)
    for s in ("train", "valid", "test"):
        if not (EXT / f"{s}.json").exists():
            hf_hub_download("rifkiaputri/idk-mrc", f"{s}.json", repo_type="dataset", local_dir=EXT)


def load_idk() -> list[dict]:
    rows = []
    for s in ("train", "valid", "test"):
        for a, art in enumerate(json.load(open(EXT / f"{s}.json", encoding="utf-8"))):
            for q, qa in enumerate(art["qas"]):
                ans = [{"text": x["text"], "answer_start": x["answer_start"]} for x in qa.get("answers", [])
                       if art["context"][x["answer_start"]:x["answer_start"] + len(x["text"])] == x["text"]]
                imp = bool(qa.get("is_impossible", not qa.get("answers")))
                if not imp and not ans:  # answer offsets do not point at the text: skip rather than guess
                    continue
                rows.append({"id": f"idk_{s}_{a}_{q}", "context": art["context"], "question": qa["question"],
                             "answers": [] if imp else ans, "is_impossible": imp})
    return rows


def split_val() -> None:
    val = jl(PROC / "official_val.jsonl")
    groups: dict[str, list[dict]] = {}
    for r in val:
        groups.setdefault(key(r["context"]), []).append(r)
    rng = random.Random(SEED)
    tune, report = [], []
    for imp in (False, True):  # stratify by the group's majority answerability
        g = [v for v in groups.values() if (sum(r["is_impossible"] for r in v) * 2 > len(v)) == imp]
        rng.shuffle(g)
        for i, v in enumerate(g):
            (tune if i % 2 == 0 else report).extend(v)
    order = {r["id"]: i for i, r in enumerate(val)}
    for name, rows in (("val_tune", tune), ("val_report", report)):
        rows.sort(key=lambda r: order[r["id"]])
        (PROC / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        (SPLITS / f"{name}_ids.txt").write_text("".join(r["id"] + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} questions, {len({key(r['context']) for r in rows})} passages, "
              f"unanswerable {100 * sum(r['is_impossible'] for r in rows) / len(rows):.1f}%")
    assert not {key(r["context"]) for r in tune} & {key(r["context"]) for r in report}, "passage in both halves"


def main() -> None:
    download()
    idk = load_idk()
    ours = jl(RAW / "train.jsonl")
    held = jl(RAW / "validation.jsonl") + jl(RAW / "test.jsonl")
    held_sh = set().union(*(shingles(r["context"]) for r in held))
    held_q = {key(r["question"]) for r in held}
    our_pairs = {(key(r["context"]), key(r["question"])) for r in ours}

    why, keep, seen = Counter(), [], set()
    for r in idk:
        pair = (key(r["context"]), key(r["question"]))
        if pair in our_pairs:
            why["already in our train"] += 1
        elif shingles(r["context"]) & held_sh:
            why["passage overlaps validation/test"] += 1
        elif pair[1] in held_q:
            why["question equals a validation/test question"] += 1
        elif pair in seen:
            why["duplicate inside IDK-MRC"] += 1
        else:
            seen.add(pair)
            keep.append(r)
    (PROC / "idk_extra.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep),
                                          encoding="utf-8")
    print(f"IDK-MRC {len(idk)} usable questions -> kept {len(keep)} "
          f"({100 * sum(r['is_impossible'] for r in keep) / max(1, len(keep)):.1f}% unanswerable); dropped {dict(why)}")
    # final guard, independent of the loop above
    assert not set().union(*(shingles(r["context"]) for r in keep)) & held_sh if keep else True
    split_val()


if __name__ == "__main__":
    main()
