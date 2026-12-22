"""Build independent train demonstrations for official validation questions."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = "aldofhrzy"
MODEL = "pbm-mrc-aldo-retrieval25"
DATA = "pbm-mrc-demo25"
TRAIN = ROOT/"data/raw/train.jsonl"
VAL = ROOT/"data/processed/official_val.jsonl"


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def words(text):
    return re.findall(r"\w+", text.casefold())


def shingles(text):
    w = words(text)
    return {tuple(w[i:i+8]) for i in range(len(w)-7)}


def excerpt(row):
    ctx = row["context"]
    if row["answers"]:
        a = row["answers"][0]
        pos, answer = a["answer_start"], a["text"]
        if not answer or len(answer) > 165 or ctx[pos:pos+len(answer)] != answer:
            return None
    else:
        answer = ""
        terms = set(words(row["question"]))
        spans = list(re.finditer(r"[^.!?\n]+[.!?]?", ctx))
        if not spans:
            return None
        sentence = max(spans, key=lambda m: len(terms.intersection(words(m[0]))))
        pos = (sentence.start()+sentence.end())//2
    start = max(0, pos-(320-len(answer))//2)
    start = min(start, max(0, len(ctx)-320))
    sample = ctx[start:start+320]
    if answer not in sample:
        raise ValueError("Answer not in demonstration")
    return dict(cuplikan=sample, pertanyaan=row["question"], jawaban=answer)


def pool(train, val):
    banned = {tuple(words(r["question"])) for r in val}
    contexts = {r["context"] for r in val}
    normalized = {"".join(words(c)) for c in contexts}
    phrases = {s for c in contexts for s in shingles(c)}
    output = []
    for row in train:
        ctx = row["context"]
        if ("".join(words(ctx)) in normalized or not phrases.isdisjoint(shingles(ctx))
                or tuple(words(row["question"])) in banned):
            continue
        demo = excerpt(row)
        if demo:
            output.append((ctx, demo))
    return output


def packets():
    for path, expected in [(TRAIN, "0f8908f415d77da862373df1ad4f9df54d13da1ca0acd0bef6058b236da5dcdb"),
                           (VAL, "38a829e2b3a383128d127dd0bfda3f160e51409c44e4ed37f5a9ebb09813c12b")]:
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Changed input split")
    train = rows(TRAIN)
    val = [{k:r[k] for k in ("id","context","question")} for r in rows(VAL)]
    ids = {r["id"] for r in val}
    if len(ids) != 2003 or len(val) != len(ids) or any(r["id"] in ids for r in train):
        raise ValueError("Invalid split")
    demos = pool(train, val)
    print("Eligible training examples", len(demos))
    questions = [d["pertanyaan"] for _,d in demos]
    queries = [r["question"] for r in val]
    scores = None
    for analyzer, lengths, weight in [("word",(1,2),.5), ("char_wb",(3,5),.5)]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=lengths,
                                     sublinear_tf=True, dtype=np.float32)
        index = vectorizer.fit_transform(questions)
        sim = (vectorizer.transform(queries) @ index.T).toarray() * weight
        scores = sim if scores is None else scores + sim
    groups = defaultdict(list)
    for i, row in enumerate(val):
        groups[row["context"]].append(i)
    payload, manifest = [], []
    for ctx, indices in groups.items():
        for start in range(0, len(indices), 3):
            batch = indices[start:start+3]
            selected, used = [], set()
            for i in batch:
                order = np.argsort(-scores[i], kind="stable")
                signs = [True, False, True] if i == batch[0] else [True, False]
                for sign in signs:
                    for j in order:
                        context, demo = demos[j]
                        if context not in used and bool(demo["jawaban"]) == sign:
                            selected.append(demo)
                            used.add(context)
                            break
                    else:
                        raise ValueError("Insufficient demonstrations")
            payload.append(dict(context=ctx, questions=[queries[i] for i in batch], demos=selected))
            manifest.append([val[i]["id"] for i in batch])
    return payload, manifest


def worker(h):
    src = (HERE.parent/"22-dense-review/build/review/run.py").read_text()
    if sha256(src.encode()).hexdigest() != "dd2733a17dfb3fcecf28b65d7a3d299f228edf61ca97b29d3df541099d53e7bf":
        raise ValueError("Rebuild the verified experiment 22 worker")
    runtime = src[src.index("import hashlib"):src.index("INSTRUCTION =")]
    server = src[src.index("def fetch("):src.index("def request(packet):")]
    code = f"EXPECTED_SHA = {h!r}\n" + runtime + server + (HERE/"generate.py").read_text()
    compile(code, "run.py", "exec")
    return code


def stage():
    payload, ids = packets()
    body = json.dumps(payload, ensure_ascii=False).encode()
    h = sha256(body).hexdigest()
    code = worker(h)
    for name, allowed in [("data", {"packets.json", "dataset-metadata.json"}),
                          ("kernel", {"run.py", "kernel-metadata.json"})]:
        folder = HERE/"build"/name
        folder.mkdir(parents=True, exist_ok=True)
        if folder.is_symlink() or any(p.name not in allowed or p.is_symlink() for p in folder.iterdir()):
            raise ValueError("Unexpected upload files")
    data = HERE/"build/data"
    kernel = HERE/"build/kernel"
    dataset = dict(id=f"{OWNER}/{DATA}", title=DATA, isPrivate=True, licenses=[dict(name="other")])
    meta = dict(id=f"{OWNER}/{MODEL}", title=MODEL, is_private=True, language="python",
                code_file="run.py", kernel_type="script", enable_gpu=True, enable_internet=True,
                dataset_sources=[dataset["id"]], competition_sources=[], kernel_sources=[])
    (HERE/"out").mkdir(exist_ok=True)
    (HERE/"out"/f"{h}.json").write_text(json.dumps(ids))
    (data/"packets.json").write_bytes(body)
    (data/"dataset-metadata.json").write_text(json.dumps(dataset, indent=2))
    (kernel/"run.py").write_text(code)
    (kernel/"kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(len(payload), sum(map(len,ids)), h, sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    stage()
