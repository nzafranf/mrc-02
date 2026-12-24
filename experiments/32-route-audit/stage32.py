"""Build numeric validation inputs locally. Text and identifiers stay in the local manifest."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE / "out"
OWNER = "aldofhrzy"
DATA = "pbm-mrc-route32"
JOB = "pbm-mrc-aldo-route32"
# Reuse the course scorer and span code that are available on main.
sys.path.insert(0, str(EXP.parent / "data/raw"))
sys.path.insert(0, str(EXP / "27-em-boundaries"))
import stage27 as edges
from em26 import evaluate

N = edges.N
course = edges.course
FROZEN = OUT / "frozen32.jsonl"
FROZEN_SHA = "8db18af06171551d11eb9bd265efefa95be6a2dbcf233dd2ddee0a33a30095a5"
EXTRA = ("q38", "gemma3_tuned", "xlmr", "mmbert", "transfer", "adapt", "large")


def targets(split):
    return {r["id"]: [a["text"] for a in r["answers"]] for r in split}


def scored(split, old, new):
    ids = [r["id"] for r in split]
    _, groups = np.unique([edges.passage(r) for r in split], return_inverse=True)
    return evaluate(targets(split), ids, old, new, groups)


def folds(split):
    assignments = {
        r["id"]: f for f, (_, held) in enumerate(edges.groups(split, 5)) for r in held
    }
    return np.array([assignments[r["id"]] for r in split], dtype=np.int32)


def frozen_rows(split):
    """Read only frozen validation inputs, without importing private reader code."""
    if not FROZEN.is_file():
        raise FileNotFoundError("Missing private out/frozen32.jsonl (see summary.md)")
    if sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("Frozen reader snapshot differs from experiment 32 v1")
    rows = edges.rows(FROZEN)
    for r, old, f in zip(split, rows, folds(split), strict=True):
        if r["id"] != old["id"] or f != old["fold"]:
            raise ValueError("Wrong question order or passage fold")
        if len(old["q"]) != 116 or set(old["readers"]) != set(EXTRA):
            raise ValueError("Unexpected feature or reader schema")
        texts = [old["old"], old["report"], *old["readers"].values()]
        if any(t is not None and t not in r["context"] for t in texts):
            raise ValueError("Reader answer outside the passage")
    return rows


def folder(kind, names):
    path = HERE / "build" / kind
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or any(
        f.name not in names or not f.is_file() or f.is_symlink() for f in path.iterdir()
    ):
        raise ValueError(f"Unexpected upload files in {kind}")
    return path


def kernel(digest):
    path = folder("kernel", {"kernel-metadata.json", "run.py"})
    code = (HERE / "train32.py").read_text()
    assert code.count("@INPUT_SHA@") == 1
    code = code.replace("@INPUT_SHA@", digest)
    compile(code, "run.py", "exec")
    (path / "run.py").write_text(code)
    config = {
        "id": f"{OWNER}/{JOB}",
        "title": JOB,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{OWNER}/{DATA}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (path / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")


def limits(ctx, start, text):
    """Tight offsets up to surrounding whitespace and punctuation."""
    end = start + len(text)
    if ctx[start:end] != text:
        raise ValueError("Unmatched reference offset")
    while start < end and not N(ctx[start]):
        start += 1
    while start < end and not N(ctx[end - 1]):
        end -= 1
    return start, end


def labels(ctx, options, answers):
    """Official mean, EM, F1 and three auxiliary targets. Blank has no endpoints."""
    keys = [a["text"] for a in answers]
    bounds = [limits(ctx, a["answer_start"], a["text"]) for a in answers]
    result = []
    for text in options:
        pairs = [course.pair_scores(text, a) for a in keys or [""]]
        em, f1 = map(max, zip(*pairs))
        left = right = False
        if text and keys:
            # Credit any occurrence. Normalized exact matches always get both endpoints.
            left = right = bool(em)
            if not em:
                for match in re.finditer("(?=" + re.escape(text) + ")", ctx):
                    a, b = limits(ctx, match.start(), text)
                    left |= any(a == u and a < v for u, v in bounds)
                    right |= any(b == v and b > u for u, v in bounds)
        result.append([(em + f1) / 2, em, f1, int(left), int(right), int(bool(keys))])
    return result


def make_options(ctx, raw, seeds, channels, extras):
    # Expand the original anchors as in 27. Give all later readers equal access
    # to the candidate pool, without multiplying speculative edits per reader.
    old = edges.candidates(raw, seeds, channels)
    spans, initial = edges.variants(ctx, old)
    direct = {N(s): s for s in old if N(s)}
    if len(direct) != initial:
        raise ValueError("Inconsistent candidate count")
    for a in extras:
        if a and N(a):
            direct.setdefault(N(a), a)
    options = {"": ""}
    options.update(direct)
    initial = len(options)
    for start, end in spans:
        text = ctx[start:end]
        options.setdefault(N(text), text)
    if len(options) < 2 or any(t not in ctx for t in options.values()):
        raise ValueError("Invalid candidate pool")
    return list(options.values()), initial


def features(ctx, q, raw, seeds, channels, extras, broad, duel, i, windows):
    # No reference answers, old OOF decisions, fold numbers or IDs in the matrix.
    opts, n_direct = make_options(ctx, raw, seeds, channels, extras)
    tokens = list(edges.TOKEN.finditer(ctx))
    words = set(N(q).split())
    maps = edges.endpoints(ctx, windows)
    keys = [N(t) if t is not None else None for t in extras]
    out = []
    for j, text in enumerate(opts):
        key = N(text)
        start = ctx.index(text) if text else -1
        end = start + len(text) if text else -1
        boundary = (
            edges.edge_features(ctx, tokens, words, start, end) if text else [0] * 212
        )
        assert len(boundary) == 212
        profiles = [m.get(b, np.full(3, -30.0)) for m, b in zip(maps, (start, end))]
        signal = edges.evidence_features(
            text, opts, j < n_direct, profiles, raw, seeds, channels, broad, duel, i
        )
        more = [not text, n_direct, keys.count(key), keys.count(""), keys.count(None)]
        for s, k in zip(extras, keys, strict=True):
            more.extend(
                [
                    k is not None,
                    k == key,
                    course.pair_scores(text, s)[1] if k is not None else 0,
                ]
            )
        out.append(boundary + signal + more)
    return opts, n_direct, out


def locate(opts, old):
    return [N(t) for t in opts].index(N(old))


def prepare():
    OUT.mkdir(exist_ok=True)
    split = edges.rows(edges.VAL)
    records = frozen_rows(split)
    frozen = edges.source()
    _, first, base, sparse, dense, seeds = frozen
    fresh, _ = edges.generated(split, "v1")
    channels = [
        {**m["val_tune"], **m["val_report"]} for m in (first, sparse, dense)
    ] + [fresh]
    broad, duel = edges.load(frozen, "verified8"), edges.load_duel(frozen, "verified10")
    positions = edges.archives(base)
    qx = np.array([r["q"] for r in records])
    is_report = np.array([r["report"] is not None for r in records])
    held = {r["id"] for r in frozen[0]["val_report"]}
    assert len(held) == 1012
    assert held == {r["id"] for r in records if r["report"] is not None}
    fold = folds(split)
    _, groups = np.unique([edges.passage(r) for r in split], return_inverse=True)
    assert len(split) == 2003 and len(set(groups)) == 968
    for mask in [is_report, *(fold == j for j in range(5))]:
        assert set(groups[mask]).isdisjoint(groups[~mask])
    ptr = [0]
    x, y, anchor, anchor_report, manifest, initial = [], [], [], [], [], []
    for j, r in enumerate(split):
        i, ctx = r["id"], r["context"]
        voters = [m.get(i, ("", "invalid")) for m in channels]
        saved = records[j]
        more = [saved["readers"][name] for name in EXTRA]
        options, n_direct, values = features(
            ctx,
            r["question"],
            base[i],
            [s[i] for s in seeds],
            voters,
            more,
            broad,
            duel,
            i,
            positions[i],
        )
        # Append anchors only as separate evaluation indices, after candidate generation.
        anchor.append(ptr[-1] + locate(options, saved["old"]))
        anchor_report.append(
            ptr[-1] + locate(options, saved["report"]) if is_report[j] else -1
        )
        assert bool(r["answers"]) != bool(r["is_impossible"])
        y.extend(labels(ctx, options, r["answers"]))
        x.extend(values)
        initial.append(n_direct)
        manifest.append(
            {
                "id": i,
                "options": options,
                "old": saved["old"],
                "report": saved["report"],
            }
        )
        ptr.append(len(x))
        if (j + 1) % 500 == 0:
            print("Encoded", j + 1, "questions", len(x), "candidates", flush=True)
    arrays = {
        k: np.asarray(v, dtype="<i4")
        for k, v in zip(
            ("ptr", "direct", "fold", "group", "anchor", "anchor_report"),
            (ptr, initial, fold, groups, anchor, anchor_report),
            strict=True,
        )
    }
    arrays.update(
        x=np.array(x, dtype="<f4"),
        q=qx.astype("<f4"),
        target=np.array(y, dtype="<f4"),
        report=is_report,
    )
    assert all(a.dtype.kind in "ibf" and np.isfinite(a).all() for a in arrays.values())
    assert arrays["target"].shape == (ptr[-1], 6)
    for idx, expected in [
        (anchor, 85.5288),
        (arrays["anchor_report"][is_report], 86.8981),
    ]:
        score = float(arrays["target"][idx, 0].mean(dtype=float)) * 100
        assert round(score, 4) == expected, (score, expected)
    data = folder("data", {"dataset-metadata.json", "choices32.npz"})
    path = data / "choices32.npz"
    np.savez_compressed(path, **arrays)
    digest = sha256(path.read_bytes()).hexdigest()
    meta = {
        "id": f"{OWNER}/{DATA}",
        "title": DATA,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (data / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (OUT / (digest + ".json")).write_text(json.dumps(manifest, ensure_ascii=False))
    print(
        "Staged",
        digest,
        "shape",
        arrays["x"].shape,
        arrays["q"].shape,
        "direct",
        sum(initial),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["kernel"]:
        kernel(sha256((HERE / "build/data/choices32.npz").read_bytes()).hexdigest())
    elif len(sys.argv) == 1:
        prepare()
    else:
        raise SystemExit("Usage: stage32.py [kernel]")
