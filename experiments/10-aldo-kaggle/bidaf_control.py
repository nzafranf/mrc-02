"""Mask only explicit typography features, keeping character features and question strings."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03-nn-bidaf"))
from bidaf import Vocab, build_model, featurize, predict
from mrc.make_submission import decide


def disable_style(folder, rows, threshold):
    torch.set_num_threads(2)
    ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    vocab = Vocab.from_state(ck["vocab"])
    model = build_model(ck["config"], vocab)
    model.load_state_dict(ck["model"])
    assert model.style is not None
    features = [featurize(r, vocab, ck["config"]["max_ctx"]) for r in rows]
    for f in features:
        f.style = (False, False)
    muted = predict(model, features, {r["id"]: r["context"] for r in rows})
    return dict(decide(rows, muted, threshold, literal=True))
