"""Matched zero-shot generator screen. The generator sees only the question and context."""
import gc
import json
import traceback

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0"], check=True)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(work / "experiments/global"))
from mrc.eval_order import make_order
from mrc.evaluate import load_jsonl

models = {"seallms": "SeaLLMs/SeaLLMs-v3-1.5B-Chat", "sealion": "aisingapore/Qwen-SEA-LION-v4-4B-VL"}
rows = load_jsonl("data/processed/official_val.jsonl")
ids = make_order(rows)[:1000]
data = {r["id"]: (r["context"], r["question"]) for r in rows}
prompt = ("Jawab pertanyaan hanya berdasarkan konteks. Salin persis satu potongan teks terpendek "
          "dari konteks yang menjawab pertanyaan. Jika jawabannya tidak ada, tulis unanswerable. "
          "Jangan beri penjelasan.\n\nKonteks: {}\n\nPertanyaan: {}\nJawaban:")


@torch.inference_mode()
def generate(key, name):
    folder = out / key
    folder.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if key == "seallms" else Qwen3VLForConditionalGeneration
    model = cls.from_pretrained(name, dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
    cfg = dict(name=name, revision=getattr(model.config, "_commit_hash", None), prompt=prompt, n=len(ids),
               device=torch.cuda.get_device_name(), max_new_tokens=32, batch_size=8, do_sample=False)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    results = {}
    for start in range(0, len(ids), cfg["batch_size"]):
        batch = sorted_ids[start:start + cfg["batch_size"]]
        texts = [tok.apply_chat_template([dict(role="user", content=prompt.format(*data[i]))],
                                         tokenize=False, add_generation_prompt=True) for i in batch]
        inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        output = model.generate(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                                do_sample=False, max_new_tokens=cfg["max_new_tokens"], pad_token_id=tok.pad_token_id)
        decoded = tok.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        for i, answer in zip(batch, decoded):
            answer = answer.strip()
            if answer.casefold() == "unanswerable":
                status = "abstain"
            elif answer and answer in data[i][0]:
                status = "literal"
            else:
                status = "invalid"
            results[i] = dict(id=i, pred=answer if status == "literal" else "", status=status, raw=answer)
        if start % 80 == 0:
            print(name, len(results), flush=True)
    with (folder / "preds_official_val.jsonl").open("w") as handle:
        for i in ids:
            handle.write(json.dumps(results[i], ensure_ascii=False) + "\n")


sorted_ids = sorted(ids, key=lambda i: len(data[i][0]))
for key, name in models.items():
    try:
        generate(key, name)
    except Exception:
        (out / f"{key}_failure.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    gc.collect()
    torch.cuda.empty_cache()
