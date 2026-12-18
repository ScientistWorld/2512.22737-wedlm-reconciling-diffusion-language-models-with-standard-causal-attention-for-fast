"""Evaluator-owned baseline decoding policies (train slice).

The evaluator runs these copies under the fixed baseline names, whatever is
registered under those names in outputs/, so the comparison side of the score
file cannot be changed by a submission.  Same code as baseline/policies.py.
Baseline decoding policies for the gym harness (same released model).

* ``ARDecodingPolicy``: standard autoregressive greedy decoding with the model's
  next-token head; one token instance and one committed token per forward.  This is
  the sequential decoding the paper accelerates.
* ``BlockwiseDecodingPolicy``: block-wise parallel decoding (paper Fig. 4c): a
  block of ``B`` masks is decoded with the same entropy rule, but nothing is
  committed until the whole block is filled (stop-and-wait); then a new block starts.
* ``OnePositionPerStepPolicy``: the paper's step-wise scheme used for its quality
  tables (Tables 1-2): window of 6, the single lowest distance-penalised-entropy
  mask is filled per forward (lambda = 0.10).
"""

from __future__ import annotations

MASK = -1


def _leading_filled(slots) -> int:
    n = 0
    for tok in slots:
        if tok == MASK:
            break
        n += 1
    return n


def _select(mask_idx, ents, tau, lam):
    base = mask_idx[0]
    adj = [h + lam * (i - base) for i, h in zip(mask_idx, ents)]
    if tau is not None:
        chosen = [i for i, a in zip(mask_idx, adj) if a < tau]
        if chosen:
            return chosen
    return [mask_idx[min(range(len(adj)), key=adj.__getitem__)]]


class ARDecodingPolicy:
    def start(self, view) -> dict:
        return {"window": 1, "fill": {0: "ar"}}

    def step(self, view) -> dict:
        return {"commit": 1, "fill": {1: "ar"}, "window": 1}


class BlockwiseDecodingPolicy:
    def __init__(self, block_size: int = 16, entropy_threshold: float | None = 0.4,
                 pos_penalty: float = 0.02):
        self.block = int(block_size)
        self.tau = None if entropy_threshold is None else float(entropy_threshold)
        self.lam = float(pos_penalty)

    def start(self, view) -> dict:
        return {"window": self.block}

    def step(self, view) -> dict:
        slots = view.slots
        n = len(slots)
        if _leading_filled(slots) == n:            # block finalised: commit it, open a new one
            return {"commit": n, "window": self.block}
        mask_idx = [i for i in range(n) if slots[i] == MASK]
        ents = [view.mask_entropy[i] for i in mask_idx]
        fill = {i: "mask" for i in _select(mask_idx, ents, self.tau, self.lam)}
        return {"commit": 0, "fill": fill, "window": n}


class OnePositionPerStepPolicy:
    def __init__(self, window_size: int = 6, pos_penalty: float = 0.10):
        self.window = int(window_size)
        self.lam = float(pos_penalty)

    def start(self, view) -> dict:
        return {"window": self.window}

    def step(self, view) -> dict:
        slots = view.slots
        n = len(slots)
        commit = _leading_filled(slots)
        mask_idx = [i for i in range(commit, n) if slots[i] == MASK]
        fill = {}
        if mask_idx:
            ents = [view.mask_entropy[i] for i in mask_idx]
            fill = {i: "mask" for i in _select(mask_idx, ents, None, self.lam)}
        remaining = [0 if i in fill else slots[i] for i in range(commit, n)]
        window = max(1, min(len(remaining) + _leading_filled(remaining), view.max_window))
        return {"commit": commit, "fill": fill, "window": window}
