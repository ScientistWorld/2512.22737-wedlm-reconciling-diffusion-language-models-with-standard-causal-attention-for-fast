"""WeDLM Streaming Parallel Decoding (paper Algorithm 1) as a harness policy.

This is a line-by-line port of the official decoder (``method/WeDLM/wedlm/engine/
wedlm_decoder.py`` + ``sampler.py``) onto the gym's decoding interface:

* the window holds ``W`` slots (filled tokens or masks); the harness runs one causal
  forward per step with filled slots physically before masks and logical positions
  kept in RoPE (topological reordering);
* **commit**: the leftmost contiguous run of filled slots is committed (its KV is
  cache-valid under the causal mask);
* **predict**: among the remaining masks, every slot whose distance-penalised entropy
  ``H_i + lambda * d_i`` is below ``tau`` is filled with its argmax token; if none
  qualifies, the single lowest one is filled (``tau=None`` always takes this branch);
* **refill**: one new mask is appended per leading filled slot, so the next forward
  again carries ``W`` slots plus the slots about to be committed (no stop-and-wait).

Defaults are the official engine defaults: W=16, tau=0.4, lambda=0.02, greedy tokens.
"""

from __future__ import annotations

MASK = -1


def leading_filled(slots) -> int:
    n = 0
    for tok in slots:
        if tok == MASK:
            break
        n += 1
    return n


def select_by_entropy(mask_idx, entropies, tau, lam):
    """Paper Eq. 11: indices whose H_i + lam * d_i < tau, else the argmin."""
    base = mask_idx[0]
    adjusted = [h + lam * (i - base) for i, h in zip(mask_idx, entropies)]
    if tau is not None:
        chosen = [i for i, a in zip(mask_idx, adjusted) if a < tau]
        if chosen:
            return chosen
    best = min(range(len(adjusted)), key=adjusted.__getitem__)
    return [mask_idx[best]]


class WeDLMStreamingPolicy:
    def __init__(self, window_size: int = 16, entropy_threshold: float | None = 0.4,
                 pos_penalty: float = 0.02):
        self.window = int(window_size)
        self.tau = None if entropy_threshold is None else float(entropy_threshold)
        self.lam = float(pos_penalty)

    def start(self, view) -> dict:
        # Algorithm 1 line 2: the first window is W masks.
        return {"window": min(self.window, view.max_window)}

    def step(self, view) -> dict:
        slots = view.slots
        n = len(slots)
        commit = leading_filled(slots)                     # lines 6-9
        mask_idx = [i for i in range(commit, n) if slots[i] == MASK]
        fill = {}
        if mask_idx:                                       # lines 10-11
            ents = [view.mask_entropy[i] for i in mask_idx]
            for i in select_by_entropy(mask_idx, ents, self.tau, self.lam):
                fill[i] = "mask"
        remaining = [0 if i in fill else slots[i] for i in range(commit, n)]
        refill = leading_filled(remaining)                 # line 12 (applied before next forward)
        window = max(1, min(len(remaining) + refill, view.max_window))
        return {"commit": commit, "fill": fill, "window": window}
