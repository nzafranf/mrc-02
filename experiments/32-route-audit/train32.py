"""Private offline validation worker. No network, text, identifiers or test inputs."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXPECTED = "@INPUT_SHA@"
SEEDS = (13, 42, 87)
EPOCHS = 26
BATCH = 512
MARGIN = 0.15
ARMS = ("single", "joint")


def assignments(d):
    fold, group, report = d["fold"], d["group"], d["report"]
    assert sorted(set(fold)) == list(range(5)) and report.dtype == np.bool_
    for j, mask in enumerate([*(fold == f for f in range(5)), report]):
        train, held = np.flatnonzero(~mask), np.flatnonzero(mask)
        assert (
            len(train)
            and len(held)
            and not np.intersect1d(group[train], group[held]).size
        )
        yield j, train, held


def expand(ptr, direct):
    size = np.diff(ptr)
    assert ptr[0] == 0 and np.all((size >= direct) & (direct >= 2))
    which = np.repeat(np.arange(len(size)), size)
    offset = np.arange(len(which)) - ptr[which]
    n, m = direct[which], size[which] - direct[which]
    direct_mass = np.where(m == 0, 1.0, 0.80)
    w = np.where(offset < n, direct_mass / n, (1 - direct_mass) / np.maximum(1, m))
    np.testing.assert_allclose(np.bincount(which, weights=w), 1.0)
    return which, w.astype(np.float32), offset > 0


def standardize(x, train):
    # All scaling parameters use this fit's training partition only.
    mean = x[train].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = x[train].std(axis=0, dtype=np.float64).astype(np.float32)
    return np.clip((x - mean) / np.maximum(sd, 0.2), -5.0, 5.0).astype(np.float32)


class Network(nn.Module):
    def __init__(self, nx, nq):
        super().__init__()
        self.question = nn.Sequential(nn.Linear(nq, 32), nn.LayerNorm(32), nn.GELU())
        self.shared = nn.Sequential(
            nn.Linear(nx + 32, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.GELU(),
        )
        # Identical initialization in both runs, even for channels with loss disabled.
        self.span = nn.Linear(48, 5)
        self.answerable = nn.Linear(32, 1)

    def forward(self, x, q):
        z = self.question(q)
        h = self.shared(torch.cat([x, z], dim=1))
        return torch.cat([self.span(h), self.answerable(z)], dim=1)


def objective(logits, y, weight, nonempty, joint):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    primary = loss[:, 0]
    if joint:
        mask = nonempty * y[:, 5]
        primary = primary + 0.20 * (
            loss[:, 1] + loss[:, 2] + loss[:, 5] + mask * (loss[:, 3] + loss[:, 4])
        )
    return (primary * weight).mean()


def fit(train_x, train_q, train_y, weights, nonempty, hold_x, hold_q, seed, joint):
    # No held-out labels, group numbers, anchor predictions or early stopping.
    torch.manual_seed(seed)
    net = Network(train_x.shape[1], train_q.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        for index in torch.randperm(len(train_x), generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            pred = net(train_x[index], train_q[index])
            loss = objective(
                pred, train_y[index], weights[index], nonempty[index], joint
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    net.eval()
    with torch.inference_mode():
        return net(hold_x, hold_q)[:, 0].sigmoid().numpy()


def predictions(d):
    ptr = d["ptr"]
    which, weight, nonempty = expand(ptr, d["direct"])
    x, q, y = d["x"], d["q"], d["target"]
    assert len(x) == len(which) == len(y) and len(q) + 1 == len(ptr)
    assert y.shape == (len(x), 6) and ((0 <= y) & (y <= 1)).all()
    assert np.isfinite(x).all() and np.isfinite(q).all()
    assert np.allclose(y[:, 0], y[:, 1:3].mean(axis=1))
    assert np.all(y[:, 5] == y[ptr[:-1], 5][which])
    pred = np.full((2, len(SEEDS), len(ARMS), len(x)), -1.0, dtype=np.float32)
    for fold, tr, te in assignments(d):
        run = int(fold == 5)
        train = np.flatnonzero(np.isin(which, tr))
        held = np.flatnonzero(np.isin(which, te))
        assert (pred[run, :, :, held] == -1).all()
        xs = standardize(x, train)
        qs = standardize(q, tr)[which]
        args = [
            torch.from_numpy(a)
            for a in (
                xs[train],
                qs[train],
                y[train],
                weight[train] * (len(train) / len(tr)),
                nonempty[train].astype(np.float32),
                xs[held],
                qs[held],
            )
        ]
        for j, seed in enumerate(SEEDS):
            for k, arm in enumerate(ARMS):
                scores = fit(*args, seed, arm == "joint")
                assert (
                    np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
                )
                pred[run, j, k, held] = scores
            print("split", fold, "seed", seed, "both fits complete", flush=True)
    assert (pred[0] >= 0).all()
    assert (pred[1, :, :, d["report"][which]] >= 0).all()
    assert (pred[1, :, :, ~d["report"][which]] == -1).all()
    return pred


def choose(ptr, ids, anchor, values):
    """Return global indices. Every block starts with the one canonical blank."""
    start, end = ptr[ids], ptr[ids + 1]
    old = anchor[ids]
    assert ((old >= start) & (old < end)).all()
    free = np.array([a + np.argmax(values[a:b]) for a, b in zip(start, end)])
    filled = np.array(
        [a + 1 + np.argmax(values[a + 1 : b]) for a, b in zip(start, end)]
    )
    locked = np.where(old == start, start, filled)
    careful = np.where(values[locked] - values[old] > MARGIN, locked, old)
    return free, locked, careful


def policies(d, pred, run, seed=None):
    report = bool(run)
    ids = np.flatnonzero(d["report"]) if report else np.arange(len(d["fold"]))
    scores = (
        pred[run].mean(axis=0, dtype=np.float64) if seed is None else pred[run, seed]
    )
    anchor = d["anchor_report" if report else "anchor"]
    free, stage, cautious = choose(d["ptr"], ids, anchor, scores[0])
    joint_free, joint, joint_cautious = choose(d["ptr"], ids, anchor, scores[1])
    return ids, {
        "baseline": anchor[ids],
        "single_task": free,
        "multi_stage": stage,
        "multi_task": joint,
        "joint_free": joint_free,
        "stage_margin": cautious,
        "joint_margin": joint_cautious,
    }


def metrics(d, pred):
    results = {}
    for run, name in enumerate(("oof", "report")):
        results[name] = {}
        for j, seed in enumerate((*SEEDS, "mean")):
            _, chosen = policies(d, pred, run, None if seed == "mean" else j)
            table = {}
            ref = chosen["baseline"]
            for mode, ix in chosen.items():
                rows = d["target"][ix, :3]
                delta = rows[:, 1] - d["target"][ref, 1]
                table[mode] = {
                    **dict(
                        zip(
                            ("score", "exact_match", "token_f1"),
                            (100 * rows.mean(axis=0, dtype=np.float64))
                            .round(4)
                            .tolist(),
                            strict=True,
                        )
                    ),
                    "wins": int((delta > 0).sum()),
                    "losses": int((delta < 0).sum()),
                    "changed": int((ix != ref).sum()),
                }
            results[name][str(seed)] = table
    return results


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    (path,) = Path("/kaggle/input").rglob("choices32.npz")
    h = sha256(path.read_bytes()).hexdigest()
    if h != EXPECTED:
        raise ValueError("Input digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        # Hold all previous classifier decisions outside the fit.
        data = {
            k: archive[k]
            for k in ("x", "q", "target", "ptr", "direct", "fold", "report", "group")
        }
        assert (
            len(data["q"]) == 2003
            and data["report"].sum() == 1012
            and len(set(data["group"])) == 968
        )
        print("Verified", h, "torch", torch.__version__, "seeds", SEEDS, flush=True)
        scores = predictions(data)
        data.update(anchor=archive["anchor"], anchor_report=archive["anchor_report"])
    table = metrics(data, scores)
    for name, score in (("oof", 85.5288), ("report", 86.8981)):
        assert table[name]["mean"]["baseline"]["score"] == score
        print(name, json.dumps(table[name]["mean"]), flush=True)
    dst = Path("/kaggle/working")
    for j, seed in enumerate(SEEDS):
        folder = dst / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "scores32.npz", scores=scores[:, j])
    output = {
        "input_sha256": h,
        "seeds": SEEDS,
        "torch": torch.__version__,
        "epochs": EPOCHS,
        "metrics": table,
    }
    (dst / "metrics32.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
