"""Retain experiment 20 v6's exact staging and change only the model package."""
from hashlib import sha256
import json
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "20-mrc-transfer"
SLUG = "pbm-mrc-aldo-gemma21"
DIGEST = "5b18e6435d049343d1c2e637109b0b32423a234ae4bb419acaaa3a86d1e6c5d4"


BLIND_DIGEST = "5c6918b77ef4f62b2c116eaf89e2b3dd2bdb50f8e9ece2f62372a2183b599727"


def build(blind=False):
    kind = "validation" if blind else "review"
    expected = BLIND_DIGEST if blind else DIGEST
    source_sha = ("9649985cb71c2f9340d3d0a0801861e0994f09adc0fcfb7ae6f78377504fe544" if blind else
                  "41bb4efb1c6e84b15f4375593d87ab424d7a36ab4a95bd17d758e2a1338e44a9")
    review = PREV / f"build/kernel-{kind}"
    script = (review / "run.py").read_bytes()
    if sha256(script).hexdigest() != source_sha:
        raise ValueError("Regenerate the experiment 20 bundle first")
    if sha256((PREV / f"build/{kind}/packets.json").read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected review inputs")
    code = script.decode()
    for old, new in [
        ("Qwen3.6-35B-A3B-GGUF", "gemma-4-26B-A4B-it-GGUF"),
        ("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "gemma-4-26B-A4B-it-UD-Q5_K_M.gguf"),
        ("a483e9e6cbd595906af30beda3187c2663a1118c", "c099eb48e663fd284577b04978a94ffccb261841"),
        ("ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61",
         "769d386a69d43782321c1bad04d41d29a2e84b2c06e6a277cd99fd6265ec0e80"),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unexpected model field")
        code = code.replace(old, new)
    compile(code, "run.py", "exec")
    meta = json.loads((review / "kernel-metadata.json").read_text())
    if not (meta["is_private"] and meta["enable_gpu"] and not meta["competition_sources"]
            and not meta["kernel_sources"] and meta["dataset_sources"] == [f"aldofhrzy/pbm-mrc-transfer20-{kind}"]):
        raise ValueError("Unexpected Kaggle inputs")
    meta.update(id="aldofhrzy/" + SLUG, title=SLUG)
    target = HERE / "build" / kind
    target.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() or p.name not in {"run.py", "kernel-metadata.json"} for p in target.iterdir()):
        raise ValueError("Unexpected upload paths")
    (target / "run.py").write_text(code)
    (target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", action="store_true", help="Use the full validation passages with no suggestions")
    build(ap.parse_args().blind)
