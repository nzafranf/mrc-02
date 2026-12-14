"""15 step 2: tag passages with an Indonesian NER model and a POS tagger (CPU, passages only, no answers).

  python experiments/15-analysis-span-typology/tag.py --split val_tune shift_dev_tune
Writes work/tags_<split>.jsonl: {key: md5(passage), ents: [[start, end, label]], pos: [[start, end, tag]]}.
Reruns skip passages already tagged.
"""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import pipeline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NER = "cahya/xlm-roberta-base-indonesian-NER"
POS = "w11wo/indonesian-roberta-base-posp-tagger"


def key(ctx):
    return hashlib.md5(ctx.encode("utf-8")).hexdigest()


def run(p, text):
    # long passages: tag in ~1500-character windows cut at sentence ends, offsets mapped back
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + 1500)
        if j < len(text):
            k = text.rfind(". ", i, j)
            j = k + 1 if k > i + 200 else j
        for x in p(text[i:j]):
            out.append([x["start"] + i, x["end"] + i, x["entity_group"]])
        i = j
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True)
    a = ap.parse_args()
    ner = pipeline("token-classification", model=NER, aggregation_strategy="simple", device=-1)
    pos = pipeline("token-classification", model=POS, aggregation_strategy="none", device=-1)
    (HERE / "work").mkdir(exist_ok=True)
    for split in a.split:
        out = HERE / "work" / f"tags_{split}.jsonl"
        done = {json.loads(l)["key"] for l in open(out, encoding="utf-8")} if out.exists() else set()
        ctxs = {}
        for l in open(ROOT / f"data/processed/{split}.jsonl", encoding="utf-8"):
            c = json.loads(l)["context"]
            ctxs.setdefault(key(c), c)
        todo = [(k, c) for k, c in ctxs.items() if k not in done]
        print(f"{split}: {len(ctxs)} passages, {len(todo)} to tag", flush=True)
        with open(out, "a", encoding="utf-8") as f:
            for n, (k, c) in enumerate(todo, 1):
                ents = run(ner, c)
                # POS without aggregation: one row per subword; keep word-initial pieces, extend to word end
                raw = run(lambda t: [{"start": x["start"], "end": x["end"], "entity_group": x["entity"]} for x in pos(t)], c)
                words = []
                for s, e, t in raw:
                    if words and s == words[-1][1] and s > 0 and c[s - 1].isalnum() and c[s].isalnum():  # same word
                        words[-1][1] = e
                    else:
                        words.append([s, e, t.replace("B-", "").replace("I-", "")])
                f.write(json.dumps({"key": k, "ents": ents, "pos": words}, ensure_ascii=False) + "\n")
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
