"""Expected boundary error under a distribution over valid contiguous spans."""
import torch
from torch.nn import functional as F


def boundary_risk(start, end, mask, gold_start, gold_end, width=30):
    """Average of exact boundary error and subword position F1 error.

    Index zero denotes the null answer. Context tokens form a contiguous
    interval, so checking both endpoints also excludes all question tokens.
    Overlength gold answers still use the original cross entropy.
    """
    if width < 1:
        raise ValueError("width must be positive")
    start, end = start.float(), end.float()
    mask = mask.bool()
    positions = torch.arange(start.shape[1], device=start.device)
    left = positions[None, :, None]
    lengths = torch.arange(1, width + 1, device=start.device)[None, None, :]
    right = left + lengths - 1
    end_scores = F.pad(end, (0, width - 1)).unfold(1, width, 1)
    end_valid = F.pad(mask, (0, width - 1)).unfold(1, width, 1)
    valid = (left > 0) & mask[:, :, None] & end_valid
    span_logits = (start[:, :, None] + end_scores).masked_fill(~valid, -torch.inf)
    null = (start[:, 0] + end[:, 0])[:, None]
    probs = torch.cat([null, span_logits.flatten(1)], 1).softmax(1)
    s, e = gold_start[:, None, None], gold_end[:, None, None]
    overlap = (torch.minimum(right, e) - torch.maximum(left, s) + 1).clamp_min(0)
    f1 = 2.0 * overlap / (lengths + e - s + 1)
    exact = (left == s) & (right == e)
    gain = ((exact.float() + f1) * 0.5).flatten(1)
    reward = probs[:, 0] * (gold_start == 0) + (probs[:, 1:] * gain).sum(1)
    eligible = (gold_end - gold_start + 1) <= width
    return ((1.0 - reward) * eligible).mean()
