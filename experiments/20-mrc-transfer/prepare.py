"""Reconstruct the shared splits, retaining gold and IDs locally."""
from pathlib import Path
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SHA = "62c5fa2eb211467ddca8fb63bbc63f459b59a03f"
SPLITS = ("shift_dev_tune", "shift_dev_report", "val_tune", "val_report")


def rows(path):
    data = [json.loads(s) for s in path.read_text().splitlines()]
    if len({r["id"] for r in data}) != len(data):
        raise ValueError(f"Duplicate IDs in {path}")
    return data


def restore():
    OUT.mkdir(exist_ok=True)
    for name in (*SPLITS, "llm_shift_dev_report", "llm_shift_dev_tune"):
        src = ("experiments/12-llm-router-new-segment/work" if name.startswith("llm_")
               else "data/processed")
        (OUT / f"{name}.jsonl").write_bytes(subprocess.check_output(
            ["git", "show", f"{SHA}:{src}/{name}.jsonl"], cwd=ROOT))
    data = {name: rows(OUT / f"{name}.jsonl") for name in SPLITS}
    for prefix in ("val", "shift_dev"):
        a, b = (data[prefix + "_" + part] for part in ("tune", "report"))
        for key in ("context", "id"):
            if set(r[key] for r in a) & set(r[key] for r in b):
                raise ValueError(f"Overlap in {prefix} {key}")
    official = rows(ROOT / "data/processed/official_val.jsonl")
    if {r["id"]: r for r in official} != {r["id"]: r for r in data["val_tune"] + data["val_report"]}:
        raise ValueError("Official validation data mismatch")
    return data


def package(data, dest):
    dest.mkdir(parents=True, exist_ok=True)
    manifest, packets = [], []
    for name, split in data.items():
        groups = {}
        for row in split:
            groups.setdefault(row["context"], []).append(row)
        for context, group in groups.items():
            for i in range(0, len(group), 5):
                batch = group[i:i+5]
                packets.append({"context": context, "questions": [r["question"] for r in batch]})
                if "suggestions" in batch[0]:
                    packets[-1]["suggestions"] = [r["suggestions"] for r in batch]
                manifest.append([name, [r["id"] for r in batch]])
    payload = json.dumps(packets, ensure_ascii=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (dest / "packets.json").write_bytes(payload)
    (OUT / f"{digest}.json").write_text(json.dumps(manifest))
    print(len(packets), "groups", sum(len(p["questions"]) for p in packets), "questions", digest)
    return digest


if __name__ == "__main__":
    package(restore(), HERE / "build/validation")
