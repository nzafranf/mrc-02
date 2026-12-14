"""Tag questions by passage source: "idk" (passage is in public IDK-MRC) or "new" (not in it, e.g. student-written).

  python experiments/global/run.py mrc.test_segments
Uses only the passages, never IDK-MRC answers, so no test gold is read. A passage counts as IDK-MRC when its
letters/digits key matches exactly or at least half of its 8-word shingles occur in one IDK-MRC passage.
The script writes data/processed/official_test_segments.jsonl ({id, segment}); `segmenter()` is the same rule for
any split (11 applies it to validation and shift-dev too).
"""
import json
from collections import Counter

from mrc.paths import PROC
from mrc.prepare_external import jl, key, load_idk, shingles


def segmenter():
    """Return segment(context) -> "idk" | "new", with a per-passage cache."""
    idk_keys, index = set(), {}
    for r in load_idk():
        k = key(r["context"])
        if k in idk_keys:
            continue
        idk_keys.add(k)
        for s in shingles(r["context"]):
            index.setdefault(s, set()).add(k)
    cache = {}

    def segment(ctx: str) -> str:
        if ctx not in cache:
            k = key(ctx)
            if k in idk_keys:
                cache[ctx] = "idk"
            else:
                sh = shingles(ctx)
                hits = Counter(x for s in sh for x in index.get(s, ()))
                cache[ctx] = "idk" if sh and hits and hits.most_common(1)[0][1] >= 0.5 * len(sh) else "new"
        return cache[ctx]
    return segment


if __name__ == "__main__":
    seg = segmenter()
    test = jl(PROC / "official_test.jsonl")
    out = [{"id": ex["id"], "segment": seg(ex["context"])} for ex in test]
    with open(PROC / "official_test_segments.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(Counter(r["segment"] for r in out), "passages:", Counter(seg(c) for c in {ex["context"] for ex in test}))
