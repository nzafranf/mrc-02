"""Check matched-sample results and distinguish requested abstentions from invalid generations."""
import json
from score import GOLD, HERE, ROWS, compare, load_order, load_jsonl, scorer, sha

ids = load_order("official_val")[:1000]
gold = {i: GOLD[i] for i in ids}
reference = HERE.parent / "13-span-scoring/out/zero_large_transfer_official_val.jsonl"
all_preds = {p["id"]: p["pred"] for p in load_jsonl(reference)}
assert set(all_preds) == set(GOLD)
pred = {i: all_preds[i] for i in ids}
out = {"six_readers": scorer.score_rows(gold, pred), "reference_sha256": sha(reference)}
for model in ("seallms", "sealion"):
    raw = load_jsonl(HERE / f"out/{model}/preds_official_val.jsonl")
    assert [p["id"] for p in raw] == ids
    ans = {p["id"]: p["pred"] for p in raw}
    assert all(ans[i] in ROWS[i]["context"] for i in ids)
    invalid = [p["id"] for p in raw if p["status"] == "invalid"]
    out[model] = dict(invalid_with_answer=sum(bool(ROWS[i]["answers"]) for i in invalid),
                      invalid_unanswerable=sum(not ROWS[i]["answers"] for i in invalid),
                      six_reader_gain_mean=compare(ans, pred))
print(out)
(HERE / "runs/sea/matched.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
