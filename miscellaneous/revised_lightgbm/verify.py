"""Read-only checks for the revised Track 1 LightGBM notebook and its original or renamed output."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

VERSION = Path(__file__).with_name("version.json")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def source_hash(blob):
    # Ignore Kaggle cell IDs, execution counters, metadata and rendered results.
    cells = json.loads(blob)["cells"]
    source = [
        "".join(c["source"]).replace("\r\n", "\n").rstrip()
        for c in cells
        if c["cell_type"] == "code"
    ]
    return sha(json.dumps(source, ensure_ascii=False, separators=(",", ":")).encode())


def verify_notebook(path, v):
    blob = path.read_bytes()
    require(
        source_hash(blob) == v["code_sha256"],
        "Notebook code differs from the recorded revision",
    )
    print(
        "Code matches. Original notebook bytes match:",
        sha(blob) == v["notebook_sha256"],
    )


def verify_archive(path, receipt, v):
    info = json.loads(receipt.read_text(encoding="utf8"))
    require(path.name in (v["output"], v["alias"]), "Unexpected archive name")
    require(
        info["file"] == v["output"] and info["info"]["track"] == "1",
        "Expected a revised LightGBM receipt",
    )
    require(info["inputs"] == v["inputs"], "Input revision mismatch")
    diag = info["info"]
    require(
        "test_actions" in diag
        and "routing" in diag
        and diag["augmentation"]["rows"] == v["augmented_rows"],
        "Unexpected run configuration",
    )
    require(path.stat().st_size <= 16 * 1024**2, "Archive exceeds local size limit")
    blob = path.read_bytes()
    require(sha(blob) == info["zip_sha256"], "Archive bytes differ from receipt")
    with ZipFile(io.BytesIO(blob)) as z:
        require(
            z.namelist() == ["submission.csv"],
            "Expected only submission.csv at the root",
        )
        require(
            z.infolist()[0].file_size <= 32 * 1024**2, "CSV exceeds local size limit"
        )
        raw = z.read("submission.csv")
    require(sha(raw) == info["csv_sha256"], "CSV differs from receipt")
    rows = csv.reader(io.StringIO(raw.decode("utf8"), newline=""), strict=True)
    require(next(rows, None) == ["id", "answer"], "Wrong CSV header")
    ids = set()
    empty = 0
    for row in rows:
        require(
            len(row) == 2 and row[0].strip() and row[0] not in ids,
            "Malformed row or duplicate ID",
        )
        ids.add(row[0])
        empty += not row[1]
    require(
        len(ids) == info["n"] == v["rows"] and empty == info["empty"],
        "Incorrect row or empty-answer count",
    )
    print("Revised LightGBM receipt and archive match.", len(ids), "rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.receipt) or not (args.notebook or args.archive):
        parser.error("Supply --notebook or both --archive and --receipt")
    try:
        v = json.loads(VERSION.read_text(encoding="utf8"))
        if args.notebook:
            verify_notebook(args.notebook, v)
        if args.archive:
            verify_archive(args.archive, args.receipt, v)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        BadZipFile,
        csv.Error,
    ) as exc:
        parser.exit(1, f"Check failed: {exc}\n")


if __name__ == "__main__":
    main()
