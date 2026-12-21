"""Stage validation-only choices from existing frozen predictions. No labels sent."""
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
PREV22 = HERE.parent / '22-dense-review'
sys.path.insert(0, str(PREV22))
from assess22 import (EXP21, PREV, DIGEST, ROOT, course, fill, load_results,
                      prepare_review, rows)
from support import readers

OWNER = "aldofhrzy"
MODEL = "pbm-mrc-aldo-evidence23"
DATA = "pbm-mrc-options23"
N = course.normalize_answer


def choices(context, options):
    lookup = {"": ""}
    for t in options:
        if t not in context:
            raise ValueError("Nonliteral option")
        lookup.setdefault(N(t), t)
    return sorted(lookup.values())


def source():
    data, subset, first, base = prepare_review()
    folder = PREV / "build/review"
    sparse = load_results(folder, EXP21 / f"out/v1/{DIGEST}.jsonl", subset)
    dense = load_results(folder, PREV22 / f"out/v1/{DIGEST}.jsonl", subset)
    return data, first, base, sparse, dense, readers()


def packets(inputs):
    data, first, base, sparse, dense, seeds = inputs
    rng = random.Random(42)
    queries, ids = [], []
    for name, split in data.items():
        for r in split:
            i = r["id"]
            q = first[name][i]
            s = sparse[name].get(i, q)
            d = dense[name].get(i, q)
            opts = [a for a, status in [q, s, d] if status != "invalid"]
            if name.startswith("val_"):
                raw = base[i]
                if i not in sparse[name] and abs(raw["na_prob"]) > 5:
                    continue
                opts += [raw["pred_argmax"], raw["pred"], *(seed[i]["pred"] for seed in seeds)]
            spans = choices(r["context"], opts)
            if len(spans) <= 1:
                continue
            rng.shuffle(spans)
            queries.append(dict(context=r["context"], question=r["question"], choices=spans))
            ids.append([name, i])
    if len(ids) != len({i for _, i in ids}) or max(len(q["choices"]) for q in queries)>10:
        raise ValueError("Bad coverage")
    return queries, ids


def digest(p):
    return hashlib.sha256(p).hexdigest()


def stage():
    queries, ids = packets(source())
    payload = json.dumps(queries, ensure_ascii=False).encode()
    h = digest(payload)
    for kind, names in (("kernel", {"kernel-metadata.json", "run.py"}),
                        ("data", {"packets.json", "dataset-metadata.json"})):
        path = HERE / "build" / kind
        path.mkdir(exist_ok=True, parents=True)
        if path.is_symlink() or any(t.name not in names or not t.is_file() or t.is_symlink() for t in path.iterdir()):
            raise ValueError("Unexpected upload path")
    path = HERE / "build/data"
    (path / "packets.json").write_bytes(payload)
    m = dict(id=f"{OWNER}/{DATA}", title=DATA, licenses=[dict(name="other")], isPrivate=True)
    (path / "dataset-metadata.json").write_text(json.dumps(m, indent=2))
    path = HERE / "build/kernel"
    src = (PREV22 / "build/review/run.py").read_text()
    if digest(src.encode()) != "dd2733a17dfb3fcecf28b65d7a3d299f228edf61ca97b29d3df541099d53e7bf":
        raise ValueError("Rebuild experiment 22 first")
    base = src[src.index("EXPECTED_SHA = "):src.index("def request(packet):")].replace(DIGEST, h)
    code = base + (HERE / "judge.py").read_text()
    if code.count(h) != 1:
        raise ValueError("Input digest not set")
    compile(code, "run.py", "exec")
    (path / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{MODEL}", title=MODEL, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[m["id"]], competition_sources=[], kernel_sources=[])
    (path / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    from collections import Counter
    print(len(ids), Counter(name for name, i in ids), Counter(len(q["choices"]) for q in queries))
    print("Payload", h, "worker", digest(code.encode()))


if __name__ == "__main__":
    stage()
