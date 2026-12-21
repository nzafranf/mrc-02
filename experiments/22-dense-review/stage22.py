"""Build the private, validation-only dense reviewer from the matched Gemma job."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP21 = HERE.parent / "21-gemma-review"
sys.path.insert(0, str(EXP21))
from bundle import build

SLUG = "pbm-mrc-aldo-dense22"
REVISION = "c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
WEIGHTS = "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84"


def swap_model(code):
    if sha256(code.encode()).hexdigest() != "ab9fe86b606e2b65777a28505a599e6c1e23026dda212142383d9f61e708bd0d":
        raise ValueError("Wrong source script")
    for old, new in [
        ("gemma-4-26B-A4B-it-GGUF", "gemma-4-31B-it-GGUF"),
        ("gemma-4-26B-A4B-it-UD-Q5_K_M.gguf", "gemma-4-31B-it-Q4_K_M.gguf"),
        ("c099eb48e663fd284577b04978a94ffccb261841", REVISION),
        ("769d386a69d43782321c1bad04d41d29a2e84b2c06e6a277cd99fd6265ec0e80", WEIGHTS),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unexpected model manifest")
        code = code.replace(old, new)
    compile(code, "run.py", "exec")
    return code


def stage():
    build(False)
    source = EXP21 / "build/review"
    code = swap_model((source / "run.py").read_text())
    meta = json.loads((source / "kernel-metadata.json").read_text())
    if not (meta["is_private"] and meta["enable_gpu"] and not meta["competition_sources"]
            and not meta["kernel_sources"] and meta["dataset_sources"] == ["aldofhrzy/pbm-mrc-transfer20-review"]):
        raise ValueError("Unexpected inputs")
    meta.update(id="aldofhrzy/" + SLUG, title=SLUG)
    target = HERE / "build/review"
    target.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() or p.name not in {"run.py", "kernel-metadata.json"} for p in target.iterdir()):
        raise ValueError("Unexpected upload payload")
    (target / "run.py").write_text(code)
    (target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], sha256(code.encode()).hexdigest())


if __name__ == "__main__":
    stage()
