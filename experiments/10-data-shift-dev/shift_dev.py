"""Build shift-dev: a labelled proxy for the student-written half of the official test, made by LLMs to the
individual-task brief, with no test material involved.

  python experiments/10-data-shift-dev/shift_dev.py fetch      # Indonesian Wikipedia culture paragraphs (decontaminated)
  python experiments/10-data-shift-dev/shift_dev.py generate   # generator LLM: passages (seed mode) + 5 questions each
  python experiments/10-data-shift-dev/shift_dev.py verify     # verifier LLM (other family) answers every question
  python experiments/10-data-shift-dev/shift_dev.py build      # keep agreed items, split tune/report by passage

Every API response (with the model's reasoning) is cached under work/cache/, so a run stopped by a daily quota resumes
where it stopped and repeats nothing. Spec and expectations: PREREG.md.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments/global"))
from mrc import official_metric as om  # noqa: E402
from mrc.llm_api import ApiClient, extract, reasoning_text  # noqa: E402
from mrc.paths import PROC, RAW, SPLITS  # noqa: E402
from mrc.prepare_external import jl, shingles  # noqa: E402

WORK = HERE / "work"
SEED = 13
GEN = dict(backend="openrouter", model="nvidia/nemotron-3-ultra-550b-a55b:free")
VER = dict(backend="gemini", model="gemini-3.8-flash")  # 2.5-flash: unavailable to new keys (2026-12-13)
VER_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-latest",
              "gemini-3-flash-preview"]  # free tier: 20 requests/model/day
N_WIKI_PER_CAT, N_SEEDS = 2, 24
CATEGORIES = ["Masakan Indonesia", "Kue Indonesia", "Tarian Indonesia", "Alat musik Indonesia", "Upacara adat",
              "Rumah adat Indonesia", "Senjata tradisional Indonesia", "Kain tradisional Indonesia",
              "Kerajaan di Nusantara", "Pahlawan nasional Indonesia", "Cerita rakyat Indonesia", "Suku bangsa di Indonesia"]
SEEDS = [
    "aturan adat pewarisan harta pusaka tinggi di sebuah nagari di Minangkabau",
    "proses pembuatan kain tenun ikat oleh sebuah kelompok penenun di Sumba Timur",
    "sejarah sebuah pasar tradisional kecil di pinggiran Yogyakarta",
    "biaya dan urutan upacara Rambu Solo sebuah keluarga di Tana Toraja",
    "asal-usul dan resep kue tradisional sebuah keluarga Betawi",
    "penyelesaian adat sengketa batas tanah ulayat antara dua kampung di Papua",
    "perjalanan dagang seorang nakhoda Bugis pada abad ke-18",
    "pendirian sebuah pesantren di Jawa Timur dan para pengasuhnya",
    "lomba layang-layang tradisional sebuah banjar di Sanur",
    "teknik dan pantangan seorang empu pembuat keris di Madura",
    "peraturan desa adat tentang hutan larangan di pedalaman Kalimantan",
    "sejarah sebuah perkebunan teh di Jawa Barat pada masa kolonial",
    "pembagian peran penari dalam satu rombongan Reog Ponorogo",
    "kisah merantau dua bersaudara dari Pariaman",
    "jadwal tanam dan pembagian air subak di sebuah desa di Tabanan",
    "ritual sedekah laut nelayan di sebuah desa pesisir utara Jawa",
    "pemugaran sebuah masjid tua di Ternate",
    "bahan dan cara memasak hidangan khas Manado dalam sebuah acara keluarga",
    "urutan acara pernikahan adat Batak Toba sebuah keluarga di Samosir",
    "sejarah becak dan paguyuban penarik becak di Surabaya",
    "perajin gerabah Kasongan dan perubahan produknya dari masa ke masa",
    "motif kain songket Palembang dan makna yang dipakai dalam upacara",
    "pertunjukan Didong antara dua kelompok di Takengon",
    "pedagang di pasar terapung Lok Baintan dan jam ramainya",
    "perayaan Cap Go Meh di Singkawang dan peran para tatung",
    "gotong royong membangun rumah adat di Nias Selatan",
]

GEN_PROMPT = """Kamu menyusun data uji Machine Reading Comprehension (MRC) ekstraktif berbahasa Indonesia, mengikuti pedoman tugas berikut.

Pedoman:
- Passage: satu paragraf berbahasa Indonesia yang baik, 5 sampai 12 kalimat, koheren, relevan dengan budaya Indonesia, dan BUKAN pengetahuan umum ensiklopedik.
- Pertanyaan harus menantang: utamakan pemahaman bahasa (parafrasa, sinonim, rujukan) dan multi-hop (menggabungkan informasi dari dua kalimat atau lebih). Paling banyak satu pertanyaan informasi langsung.
- Pertanyaan yang baik punya lebih dari satu kandidat jawaban bertipe sama di passage, sehingga pencocokan kata saja tidak cukup.
- Jawaban adalah potongan teks PERSIS dari passage (salin karakter demi karakter), sesingkat mungkin tetapi lengkap.
- Pertanyaan unanswerable: memakai kata atau frasa yang memang muncul di passage, tetapi hubungan yang ditanyakan tidak didukung passage. Jawabannya string kosong.
- Pertanyaan tidak ambigu, gramatikal, dan bisa dijawab manusia dari passage (untuk yang answerable).

{task}

Tulis tepat 5 pertanyaan: {n_unans} unanswerable dan {n_ans} answerable (minimal 2 multi_hop dan 2 language_understanding di antara yang answerable).
Keluarkan HANYA JSON valid, tanpa teks lain, dengan bentuk:
{{"passage": "<passage>", "items": [{{"question": "...", "answer": "<potongan persis atau kosong>", "is_impossible": false, "reasoning_type": "multi_hop|language_understanding|direct|unanswerable", "evidence": "<kalimat passage yang dipakai>"}}]}}"""

TASK_WIKI = "Gunakan passage berikut apa adanya (salin persis ke field \"passage\"):\n{passage}"
TASK_SEED = ("Tulis sendiri passage tentang: {seed}. Gunakan nama orang, tempat, tanggal, jumlah, dan istilah lokal yang "
             "spesifik (boleh rekaan tetapi masuk akal), dengan beberapa entitas bertipe sama (misalnya dua tanggal "
             "atau tiga nama orang) supaya ada kandidat pengecoh.")

VER_PROMPT = """Baca passage lalu jawab setiap pertanyaan dengan menyalin potongan teks PERSIS dari passage (sesingkat mungkin tetapi lengkap). Jika passage tidak memuat jawabannya, tulis string kosong.

Passage:
{passage}

Pertanyaan:
{questions}

Keluarkan HANYA JSON valid: {{"answers": ["<jawaban 1>", "<jawaban 2>", ...]}} dengan urutan sama seperti pertanyaan."""


def wiki_get(params: dict) -> dict:
    import requests
    params = {"format": "json", "formatversion": 2, "maxlag": 5, **params}
    for attempt in range(6):
        time.sleep(1.5)
        r = requests.get("https://id.wikipedia.org/w/api.php", params=params, timeout=30,
                         headers={"User-Agent": "mrc-course-project/0.1 (educational; low volume)"})
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(max(10 * (attempt + 1), float(r.headers.get("Retry-After", 0) or 0)))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return r.json()


def sentences(p: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", p.strip()) if s]


def fetch() -> None:
    held = jl(RAW / "train.jsonl") + jl(RAW / "validation.jsonl") + jl(RAW / "test.jsonl")
    held_sh = set().union(*(shingles(r["context"]) for r in held))
    rng = random.Random(SEED)
    out, log = [], Counter()
    for cat in CATEGORIES:
        mem = wiki_get({"action": "query", "list": "categorymembers", "cmtitle": f"Kategori:{cat}",
                        "cmtype": "page", "cmlimit": 100}).get("query", {}).get("categorymembers", [])
        rng.shuffle(mem)
        got = 0
        for m in mem:
            if got >= N_WIKI_PER_CAT:
                break
            pages = wiki_get({"action": "query", "prop": "extracts", "explaintext": 1, "titles": m["title"]})
            text = (pages.get("query", {}).get("pages") or [{}])[0].get("extract") or ""
            paras = [p.strip() for p in text.split("\n") if p.strip() and not p.startswith("=")]
            if any(shingles(p) & held_sh for p in paras):  # whole article out if any paragraph touches our data
                log["article overlaps train/validation/test"] += 1
                continue
            ok = [p for p in paras if 5 <= len(sentences(p)) <= 12 and 60 <= len(p.split()) <= 260]
            if not ok:
                log["no 5-12 sentence paragraph"] += 1
                continue
            out.append({"pid": f"wiki_{len(out):03d}", "mode": "wiki", "category": cat, "title": m["title"],
                        "source": "https://id.wikipedia.org/wiki/" + m["title"].replace(" ", "_"),
                        "passage": max(ok, key=lambda p: len(sentences(p)))})
            got += 1
        log[f"{cat}: {got}"] += 1
    WORK.mkdir(exist_ok=True)
    (WORK / "wiki_passages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                              encoding="utf-8")
    print(f"{len(out)} Wikipedia passages; {dict(log)}")


def tasks() -> list[dict]:
    rng = random.Random(SEED)
    wiki = jl(WORK / "wiki_passages.jsonl")
    seeds = [{"pid": f"seed_{i:03d}", "mode": "seed", "seed": s, "source": GEN["model"]}
             for i, s in enumerate(SEEDS[:N_SEEDS])]
    for t in wiki + seeds:  # about 15% unanswerable overall: one in three of every four passages
        t["n_unans"] = 1 if rng.random() < 0.75 else 0
    return wiki + seeds


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def client(spec: dict, **kw) -> ApiClient:
    extra = {"reasoning": {"enabled": True}} if spec["backend"] == "openrouter" else {"reasoning_effort": "low"}
    return ApiClient(spec["backend"], model=spec["model"], rpm=8, max_tokens=8000, timeout=300,
                     cache_dir=WORK / "cache", extra=extra, **kw)


def generate() -> None:
    c = client(GEN)
    c.params["temperature"] = 0.7  # diverse questions; fixed in the cache key, so reruns hit the cache
    out = []
    for t in tasks():
        task = TASK_WIKI.format(passage=t["passage"]) if t["mode"] == "wiki" else TASK_SEED.format(seed=t["seed"])
        prompt = GEN_PROMPT.format(task=task, n_unans=t["n_unans"], n_ans=5 - t["n_unans"])
        try:
            rec = c.chat([{"role": "user", "content": prompt}])
        except RuntimeError as e:
            print(f"stopped at {t['pid']}: {e}")
            break
        d = parse_json(extract(rec)[0]) or {}
        out.append({**t, "generated": d, "gen_reasoning_chars": len(reasoning_text(rec)),
                    "gen_model": rec.get("model_returned")})
        print(f"{t['pid']}: {len(d.get('items', []))} items", flush=True)
    (WORK / "generated.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                          encoding="utf-8")
    print(f"generated {len(out)} passages ({c.n_calls} new calls, {c.n_cached} cached)")


def candidates() -> list[dict]:
    """Generated items that pass the mechanical checks: passage within spec, answer an exact span."""
    items, why = [], Counter()
    held = jl(RAW / "train.jsonl") + jl(RAW / "validation.jsonl") + jl(RAW / "test.jsonl")
    held_sh = set().union(*(shingles(r["context"]) for r in held))
    for g in jl(WORK / "generated.jsonl"):
        d = g["generated"]
        passage = g["passage"] if g["mode"] == "wiki" else (d.get("passage") or "").strip()
        if not passage or not (5 <= len(sentences(passage)) <= 12):
            why["passage missing or not 5-12 sentences"] += 1
            continue
        if shingles(passage) & held_sh:
            why["passage overlaps train/validation/test"] += 1
            continue
        for k, it in enumerate(d.get("items", [])):
            q, a, imp = (it.get("question") or "").strip(), (it.get("answer") or "").strip(), bool(it.get("is_impossible"))
            if not q or (imp and a) or (not imp and (not a or a not in passage)):
                why["answer not an exact span (or inconsistent flag)"] += 1
                continue
            items.append({"id": f"sd_{g['pid']}_{k}", "pid": g["pid"], "mode": g["mode"], "context": passage,
                          "question": q, "is_impossible": imp, "reasoning_type": it.get("reasoning_type"),
                          "answers": [] if imp else [{"text": a, "answer_start": passage.index(a)}],
                          "source": g.get("source"), "gen_model": g.get("gen_model")})
    print(f"{len(items)} candidate items; dropped {dict(why)}")
    return items


def verify() -> None:
    """Each passage's questions in one request. Gemini's free tier allows 20 requests per model per day, so the
    models in VER_MODELS are used in order, moving on when one's daily quota is spent; the model that checked each
    item is recorded. Items already verified are skipped."""
    path = WORK / "verified.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out = {k: (v if isinstance(v, dict) else {"answer": v, "model": "gemini-3.8-flash"}) for k, v in old.items()
           if v is not None and (not isinstance(v, dict) or v.get("answer") is not None)}
    by_p: dict[str, list[dict]] = {}
    for it in candidates():
        by_p.setdefault(it["pid"], []).append(it)
    todo = [(pid, its) for pid, its in by_p.items() if any(it["id"] not in out for it in its)]
    models = list(VER_MODELS)
    c = client({**VER, "model": models.pop(0)})
    calls = 0
    while todo:
        pid, its = todo[0]
        qs = "\n".join(f"{i + 1}. {it['question']}" for i, it in enumerate(its))
        try:
            rec = c.chat([{"role": "user", "content": VER_PROMPT.format(passage=its[0]["context"], questions=qs)}])
        except RuntimeError as e:
            if models:  # daily quota spent or the model is overloaded (503): next model
                print(f"{c.model}: {str(e)[:60]} at {pid}; switching to {models[0]}")
                c = client({**VER, "model": models.pop(0)})
                continue
            print(f"stopped at {pid}: {e}")
            break
        calls += 1
        ans = (parse_json(extract(rec)[0]) or {}).get("answers", [])
        for i, it in enumerate(its):
            if i < len(ans) and isinstance(ans[i], str):
                out[it["id"]] = {"answer": ans[i], "model": c.model}
        todo.pop(0)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"verified {len(out)} items; {len(todo)} passages left ({calls} new calls this run)")


def build() -> None:
    ver = json.loads((WORK / "verified.json").read_text(encoding="utf-8"))
    kept, why = [], Counter()
    for it in candidates():
        v = (ver.get(it["id"]) or {}).get("answer") if isinstance(ver.get(it["id"]), dict) else ver.get(it["id"])
        vm = ver[it["id"]].get("model") if isinstance(ver.get(it["id"]), dict) else "gemini-3.8-flash"
        if v is None:
            why["not verified"] += 1
            continue
        s = om.per_example([it], {it["id"]: {"pred": v}})[it["id"]]
        if (it["is_impossible"] and v.strip() == "") or (not it["is_impossible"] and s["f1"] >= 0.5):
            kept.append({**it, "verifier_answer": v, "verifier_f1": s["f1"], "verifier_model": vm})
        else:
            why["verifier disagrees (unanswerable)" if it["is_impossible"] else "verifier disagrees (F1 < 0.5)"] += 1
    pids = sorted({it["pid"] for it in kept})
    random.Random(SEED).shuffle(pids)
    tune = set(pids[::2])
    for name, rows in (("shift_dev_tune", [r for r in kept if r["pid"] in tune]),
                       ("shift_dev_report", [r for r in kept if r["pid"] not in tune])):
        (PROC / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        (SPLITS / f"{name}_ids.txt").write_text("".join(r["id"] + "\n" for r in rows), encoding="utf-8")
        n = max(1, len(rows))
        print(f"{name}: {len(rows)} items, {len({r['pid'] for r in rows})} passages, "
              f"unanswerable {100 * sum(r['is_impossible'] for r in rows) / n:.0f}%, "
              f"types {dict(Counter(r['reasoning_type'] for r in rows))}")
    print(f"kept {len(kept)}; dropped {dict(why)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "generate", "verify", "build"])
    {"fetch": fetch, "generate": generate, "verify": verify, "build": build}[ap.parse_args().step]()
