# 36 · interpretability of Pipeline 1's span-extraction model (XLM-R-large, experiment 09 checkpoints).
# Analysis only, not a submission. Inference only: no training, no gold on Kaggle (gold is joined locally).
# Inputs: the official test questions from dataset pbm-mrc-proj, the three checkpoints from kernel pbm-mrc-09-xlmr.
# Outputs (/kaggle/working/interp/):
#   logits_seed{13,42,87}.pkl.gz : per question, every window's start/end logits (fp16), offsets, sequence ids
#   lens_seed13.pkl.gz           : per question, best window only, the span head applied to every layer's hidden states
#                                  (25 x L start and end logits, fp16)
#   ig_seed13.pkl.gz             : per question, integrated-gradients attribution of (start+end logit of the best
#                                  span) to each word (whitespace word, char offsets) of the question and the passage
#   check.json                   : agreement of the re-decoded best span with experiment 09's saved prediction
import glob, gzip, json, os, pickle, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0", "sentencepiece", "protobuf"],
               check=True)
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer

SEEDS = [13, 42, 87]
IG_SEED, IG_STEPS, IG_BATCH = 13, 16, 8
MAX_LEN, STRIDE, MAX_ANS = 384, 128, 30
LIMIT = int(os.environ.get("LIMIT", "0"))  # >0: first N questions only
OUT = "/kaggle/working/interp"
os.makedirs(OUT, exist_ok=True)
dev = "cuda"
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)

test_path = glob.glob("/kaggle/input/**/data/processed/official_test.jsonl", recursive=True)[0]
rows = [json.loads(x) for x in open(test_path, encoding="utf-8")]
assert all("answers" not in r for r in rows)
if LIMIT:
    rows = rows[:LIMIT]
ck_paths = {s: glob.glob(f"/kaggle/input/**/xlmr_large/seed{s}/checkpoint.pt", recursive=True) for s in SEEDS}
pred_paths = {s: glob.glob(f"/kaggle/input/**/xlmr_large/seed{s}/preds_official_test.jsonl", recursive=True)
              for s in SEEDS}
print({s: v for s, v in ck_paths.items()}, flush=True)

tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-large", use_fast=True)
config = AutoConfig.from_pretrained("FacebookAI/xlm-roberta-large", num_labels=2)


def load(seed):
    ck = torch.load(ck_paths[seed][0], map_location="cpu", weights_only=False)
    m = AutoModelForQuestionAnswering.from_config(config)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    assert not unexpected and not [k for k in missing if "position_ids" not in k], (missing[:5], unexpected[:5])
    return m.to(dev).eval()


def encode(r):
    enc = tok(r["question"], r["context"], truncation="only_second", max_length=MAX_LEN, stride=STRIDE,
              return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    seq = [enc.sequence_ids(i) for i in range(len(enc["input_ids"]))]
    return enc, seq


def best_span(sl, el, seq, offs):
    """Best (score, start_tok, end_tok) over context tokens of one window, end - start < MAX_ANS."""
    ctx = np.array([s == 1 for s in seq])
    s_ = np.where(ctx, sl, -1e9)
    e_ = np.where(ctx, el, -1e9)
    best = (-1e18, 0, 0)
    top_s = np.argsort(-s_)[:20]
    top_e = np.argsort(-e_)[:20]
    for i in top_s:
        for j in top_e:
            if i <= j < i + MAX_ANS and ctx[i] and ctx[j]:
                sc = s_[i] + e_[j]
                if sc > best[0]:
                    best = (float(sc), int(i), int(j))
    return best


encs = {r["id"]: encode(r) for r in rows}
check = {}
best_win = {}
for seed in SEEDS:
    t0 = time.time()
    model = load(seed)
    saved = {}
    if pred_paths[seed]:
        for x in open(pred_paths[seed][0], encoding="utf-8"):
            d = json.loads(x)
            saved[d["id"]] = d
    out, agree, n = {}, 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for r in rows:
            enc, seq = encs[r["id"]]
            ids = torch.tensor(enc["input_ids"], device=dev)
            am = torch.tensor(enc["attention_mask"], device=dev)
            o = model(input_ids=ids, attention_mask=am)
            sl, el = o.start_logits.float().cpu().numpy(), o.end_logits.float().cpu().numpy()
            cand = [best_span(sl[w], el[w], seq[w], enc["offset_mapping"][w]) + (w,) for w in range(len(seq))]
            sc, i, j, w = max(cand)
            offs = enc["offset_mapping"][w]
            text = r["context"][offs[i][0]:offs[j][1]]
            if seed == IG_SEED:
                best_win[r["id"]] = (w, i, j)
            s = saved.get(r["id"])
            if s:
                n += 1
                agree += (s.get("pred") or "").strip() == text.strip()
            out[r["id"]] = {"start": sl.astype(np.float16), "end": el.astype(np.float16),
                            "offsets": enc["offset_mapping"], "seq": seq, "best": (w, i, j, text)}
    with gzip.open(f"{OUT}/logits_seed{seed}.pkl.gz", "wb") as f:
        pickle.dump(out, f)
    check[seed] = {"compared": n, "agree_top_span": agree, "keys_example": list(next(iter(saved.values())).keys())
                   if saved else None, "sec": round(time.time() - t0)}
    print(seed, check[seed], flush=True)
    if seed != IG_SEED:
        del model
        torch.cuda.empty_cache()
    else:
        ig_model = model
json.dump(check, open(f"{OUT}/check.json", "w"), indent=1)

# logit lens and integrated gradients on seed IG_SEED, best window only
model = ig_model
emb = model.roberta.embeddings.word_embeddings
head = model.qa_outputs
pad_id = tok.pad_token_id
lens, ig = {}, {}
t0 = time.time()
for k, r in enumerate(rows):
    enc, seq = encs[r["id"]]
    w, i, j = best_win[r["id"]]
    L = int(sum(enc["attention_mask"][w]))  # drop padding: about half of each 384-token window
    ids = torch.tensor([enc["input_ids"][w][:L]], device=dev)
    am = torch.tensor([enc["attention_mask"][w][:L]], device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        o = model(input_ids=ids, attention_mask=am, output_hidden_states=True)
        hs = torch.stack(o.hidden_states, 0)[:, 0]                      # (25, L, H)
        lg = head(hs.to(head.weight.dtype)).float()                       # (25, L, 2)
    lens[r["id"]] = {"start": lg[:, :L, 0].cpu().numpy().astype(np.float16),
                     "end": lg[:, :L, 1].cpu().numpy().astype(np.float16), "win": w, "best": (i, j)}
    # integrated gradients, baseline: <pad> embedding on question and passage tokens, specials kept
    x = emb(ids).detach()
    special = torch.tensor([[s is None for s in seq[w][:L]]], device=dev).unsqueeze(-1)
    base = torch.where(special, x, emb(torch.full_like(ids, pad_id)).detach())
    total = torch.zeros_like(x, dtype=torch.float32)
    alphas = (torch.arange(IG_STEPS, device=dev, dtype=torch.float32) + 0.5) / IG_STEPS
    for b in range(0, IG_STEPS, IG_BATCH):
        a = alphas[b:b + IG_BATCH].view(-1, 1, 1)
        xi = (base + a * (x - base)).requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            oo = model(inputs_embeds=xi, attention_mask=am.expand(len(a), -1))
            tgt = (oo.start_logits[:, i] + oo.end_logits[:, j]).float().sum()
        g, = torch.autograd.grad(tgt, xi)
        total += g.float().sum(0, keepdim=True)
    attr = ((x - base).float() * total / IG_STEPS).sum(-1)[0, :L].detach().cpu().numpy()
    offs = enc["offset_mapping"][w]
    # aggregate sub-word attributions to whitespace words of the question (part 0) and passage (part 1)
    words = {}
    for t in range(L):
        p = seq[w][t]
        if p is None:
            continue
        text = r["question"] if p == 0 else r["context"]
        s0, e0 = offs[t]
        if e0 <= s0:
            continue
        ws = s0
        while ws > 0 and not text[ws - 1].isspace():
            ws -= 1
        key = (p, ws)
        if key not in words:
            we = e0
            while we < len(text) and not text[we].isspace():
                we += 1
            words[key] = [p, ws, we, 0.0, 0]
        words[key][3] += float(attr[t])
        words[key][4] += 1
    ig[r["id"]] = {"words": list(words.values()), "win": w, "best": (i, j), "sum_attr": float(attr.sum())}
    if k % 100 == 0:
        print(f"lens/ig {k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
for name, obj in (("lens", lens), ("ig", ig)):
    with gzip.open(f"{OUT}/{name}_seed{IG_SEED}.pkl.gz", "wb") as f:
        pickle.dump(obj, f)
print("done", time.time() - t0, flush=True)
