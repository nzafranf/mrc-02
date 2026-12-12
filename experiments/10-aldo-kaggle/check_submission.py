"""Check ZIP contents locally using the organizer parser. Test answers are never scored."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
import scoring_script


def check(archive, rows):
    csv_path = archive.with_suffix(".csv")
    with ZipFile(archive) as z:
        if z.namelist() != ["submission.csv"] or z.testzip() or z.read("submission.csv") != csv_path.read_bytes():
            raise ValueError(f"{archive}: invalid contents or mismatched CSV")
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader) != ["id", "answer"] or any(len(r) != 2 for r in reader):
            raise ValueError(f"{archive}: invalid CSV format")
    answers = scoring_script.read_submission(csv_path)
    if list(answers) != [r["id"] for r in rows]:
        raise ValueError(f"{archive}: missing, extra, repeated or reordered IDs")
    if any(answers[r["id"]] not in r["context"] for r in rows):
        raise ValueError(f"{archive}: answer outside context")
    print(archive.name, "rows", len(rows), "empty", sum(not a for a in answers.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (ROOT.parent / "test.jsonl").read_text().splitlines()]
    for archive in args.archives:
        check(archive, rows)
