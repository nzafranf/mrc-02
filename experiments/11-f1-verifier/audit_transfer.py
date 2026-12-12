"""Audit the declared English QA source before using the transfer checkpoint."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def main():
    source = HERE / "out/squad-train.json"
    docs = json.loads(source.read_text())["data"]
    passages, questions = set(), set()
    for doc in docs:
        for paragraph in doc["paragraphs"]:
            passages.add(key(paragraph["context"]))
            questions.update(key(q["question"]) for q in paragraph["qas"])
    prefixes = {s[:120] for s in passages}
    result = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(), n_passages=len(passages),
                  n_questions=len(questions), splits={})
    for split in ("train", "dev", "official_val", "test"):
        path = ROOT.parent / "test.jsonl" if split == "test" else ROOT / f"data/processed/{split}.jsonl"
        rows = [json.loads(line) for line in path.open()]
        p = {key(r["context"]) for r in rows}
        q = {key(r["question"]) for r in rows}
        result["splits"][split] = dict(n=len(rows), contexts=len(p & passages),
                                       prefix120=len({s[:120] for s in p} & prefixes),
                                       questions=len(q & questions))
    print(result)
    if any(d["contexts"] or d["prefix120"] or d["questions"] for d in result["splits"].values()):
        raise SystemExit("Review potential transfer-data collisions")
    (HERE / "transfer_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
