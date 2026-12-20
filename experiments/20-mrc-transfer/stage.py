"""Bundle only validation inputs and private Kaggle kernel metadata."""
import json
from prepare import HERE, restore, package

OWNER = "aldofhrzy"
KERNEL = "pbm-mrc-aldo-transfer20"


def stage(data, name):
    folder = HERE / "build" / name
    folder.mkdir(parents=True, exist_ok=True)
    allowed = {"packets.json", "dataset-metadata.json"}
    if any(p.name not in allowed or p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Unexpected dataset contents")
    digest = package(data, folder)
    dataset = f"pbm-mrc-transfer20-{name}"
    metadata = dict(id=f"{OWNER}/{dataset}", title=dataset, isPrivate=True, licenses=[{"name": "other"}])
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    target = HERE / "build" / ("kernel-" + name)
    target.mkdir(exist_ok=True)
    code = f"EXPECTED_SHA = {digest!r}\n" + (HERE / "kernel.py").read_text()
    if name == "review":
        prompt = (HERE / "review_prompt.py").read_text().replace("def request(", "def review_request(")
        code = prompt + "\n" + code.replace("        from review_prompt import request as review_request\n", "")
    compile(code, "run.py", "exec")
    meta = dict(id=f"{OWNER}/{KERNEL}", title=KERNEL, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[metadata["id"]], competition_sources=[], kernel_sources=[])
    (target / "run.py").write_text(code)
    (target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return digest


if __name__ == "__main__":
    stage(restore(), "validation")
