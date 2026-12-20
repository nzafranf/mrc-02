"""Offline sanity check of combining already released paraphrase predictions."""
import json
import subprocess

from evaluate import baseline, course, metrics
from prepare import OUT, ROOT, SHA, restore, rows


def agree(candidates):
    # Maximize mean official pairwise similarity. Ties keep the original first.
    return max(candidates, key=lambda a: sum(sum(course.pair_scores(a, b)) for b in candidates))


def replay():
    for name, split in restore().items():
        if not name.startswith("shift_dev"):
            continue
        ref = baseline(name, split, {})
        sources = {"full": ref}
        for mode in ("copy", "bare"):
            fname = f"llm_{mode}_{name}.jsonl"
            src = f"{SHA}:experiments/14-llm-naive-baseline-ablation/work/{fname}"
            (OUT / fname).write_bytes(subprocess.check_output(["git", "show", src], cwd=ROOT))
            sources[mode] = {r["id"]: r["answer"] for r in rows(OUT / fname)}
            if set(sources[mode]) != set(ref):
                raise ValueError("Mismatched prompt IDs")
        candidates = {k: [v[k] for v in sources.values() if v[k] is not None] for k in ref}
        chosen = {k: agree(v) for k, v in candidates.items()}
        print(name, "disagreements", sum(len(set(v)) > 1 for v in candidates.values()))
        for key, p in {**sources, "consensus": chosen}.items():
            if None not in p.values():
                print(key, json.dumps(metrics(name, split, p, ref)))


if __name__ == "__main__":
    replay()
