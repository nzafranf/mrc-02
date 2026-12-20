"""Stage and evaluate a separate private second pass. No competition data."""
import hashlib
import json
from pathlib import Path
import sys

from evaluate import course, load_results, metrics, reader, restore, HERE, OUT, baseline, fit, route
from prepare import rows
from stage import stage

V5 = "5c6918b77ef4f62b2c116eaf89e2b3dd2bdb50f8e9ece2f62372a2183b599727"


def prepare_review():
    data, base = restore(), reader()
    first = load_results(HERE / "build/validation", OUT / f"v5/{V5}.jsonl", data)
    seed_dir = HERE.parent / "18-xlmr-seeds/out"
    seeds = [{r["id"]: r["pred"] for r in rows(seed_dir / f"seed{s}_official_val_raw.jsonl")}
             for s in (13, 42, 87)]
    selected = {}
    for name, split in data.items():
        selected[name] = []
        for row in split:
            i = row["id"]
            q = first[name][i][0]
            suggestions = {q}
            if name.startswith("val_"):
                r = base[i]["pred_argmax"]
                if course.normalize_answer(q) == course.normalize_answer(r):
                    continue
                suggestions.update([base[i]["pred"], *(s[i] for s in seeds)])
            # No confidence, source order, model labels or supervision in the prompt.
            spans = sorted(s for s in suggestions if s and s in row["context"])
            selected[name].append(dict(id=i, context=row["context"], question=row["question"],
                                       suggestions=spans))
    return data, selected, first, base


def main(result=None):
    data, selected, first, base = prepare_review()
    if result is None:
        digest = stage(selected, "review")
        payload = (HERE / "build/review/packets.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Wrong review bundle")
        for packet in json.loads(payload):
            if set(packet) != {"questions", "context", "suggestions"}:
                raise ValueError("Unexpected fields")
            for ss in packet["suggestions"]:
                if any(not s or s not in packet["context"] for s in ss):
                    raise ValueError("Ungrounded suggestion")
        return
    update = load_results(HERE / "build/review", Path(result), selected)
    reviewed = {name: {**first[name], **update[name]} for name in data}
    original = fit(data["val_tune"], base, first["val_tune"])
    new = fit(data["val_tune"], base, reviewed["val_tune"])
    scores = {}
    for name, split in data.items():
        v5 = {k: v[0] for k, v in first[name].items()}
        v6 = {k: v[0] if v[1] != "invalid" else v5[k] for k, v in reviewed[name].items()}
        d = scores[name] = dict(reviewed=len(update[name]), invalid=sum(x[1] == "invalid" for x in update[name].values()),
                                review_vs_first=metrics(name, split, v6, v5))
        if name.startswith("shift"):
            d["review_vs_gemma"] = metrics(name, split, v6, baseline(name, split, base))
        if name == "val_report":
            prev = {r["id"]: route(original, r, base[r["id"]], first[name][r["id"]]) for r in split}
            pred = {r["id"]: route(new, r, base[r["id"]], reviewed[name][r["id"]]) for r in split}
            d["new_vs_original_router"] = metrics(name, split, pred, prev)
            d["new_vs_reader"] = metrics(name, split, pred, baseline(name, split, base))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
