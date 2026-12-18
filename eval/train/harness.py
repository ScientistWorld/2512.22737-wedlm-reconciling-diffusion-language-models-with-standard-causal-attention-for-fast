"""Evaluator-owned decoding harness for the visible train slice.

The harness owns everything on the measured side of the comparison:

* the language model (released WeDLM-7B-Instruct weights, bf16) and its KV cache,
* the prompt (fixed few-shot GSM8K template, identical for every method),
* the forward counter and the token-instance counter,
* the commit rule (only filled window slots that were processed in a counted
  forward can be committed, and committed tokens are final),
* the stop rule (end-of-text tokens, stop strings, 512 new tokens, forward budget).

A submitted *decoding policy* only decides, after every counted forward, how
many leading filled slots to commit, which slots to (re)mask, which masked slots
to fill and from which model prediction, and how large the next window is.  A
filled token is always the argmax of a prediction the harness itself computed
in a counted forward, so a policy cannot inject text or skip forwards.

The policy interface is plain Python (no import from this file is needed):

    class MyPolicy:
        def __init__(self, **kwargs): ...
        def start(self, view) -> dict      # after the prompt prefill (not counted)
        def step(self, view) -> dict       # after every counted decode forward

``view`` attributes (see ``StepView``) and the returned action dict
``{"commit": int, "remask": [int], "fill": {int: "mask"|"ar"}, "window": int}``
are documented in briefing/evaluation.md.
"""

from __future__ import annotations

import importlib.util
import json
import math
import operator
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F

MASK = -1                      # value of an unfilled slot in ``view.slots``
MASK_TOKEN_ID = 151665         # WeDLM mask token fed to the network
STOP_TOKEN_IDS = (151643, 151645)  # <|endoftext|>, <|im_end|>
STOP_STRINGS = ("Question", "Problem")
MAX_NEW_TOKENS = 512           # paper: max generation length 512 for generative tasks
MAX_WINDOW = 32                # parallel budget: token instances per forward (training block size)
MAX_FORWARDS_PER_ITEM = 2 * MAX_NEW_TOKENS

FEWSHOT_PREFIX = (
    "Solve the question step by step, the answer must be generated after ####\n"
    "Question:\nAaron and Vanessa were relay race partners on a running team. Aaron was able to run each mile twice as fast as Vanessa, but Vanessa was able to run twice as far as Aaron did. If Vanessa ran 4 miles and Aaron completed his part of the race in 16 minutes, how long in minutes did Vanessa take to complete her part?\n"
    "Answer:\nLet's break this down step by step:\n1.  **Determine Aaron's distance:** Vanessa ran 4 miles. Since Vanessa ran twice as far as Aaron, Aaron must have run half that distance.\n    Aaron's distance = 4 / 2 = <<4/2=2>>2 miles.\n2.  **Determine Aaron's pace:** Aaron ran his 2 miles in 16 minutes. To find his pace per mile, we divide the time by the distance.\n    Aaron's pace = 16 / 2 = <<16/2=8>>8 minutes per mile.\n3.  **Determine Vanessa's pace:** The problem states Aaron runs twice as fast as Vanessa. This means it takes Vanessa twice as long to run a mile as it takes Aaron.\n    Vanessa's pace = 8 * 2 = <<8*2=16>>16 minutes per mile.\n4.  **Calculate Vanessa's total time:** Vanessa ran 4 miles at a pace of 16 minutes per mile.\n    Total time = 4 * 16 = <<4*16=64>>64 minutes.\n#### 64\n\n"
    "Question:\n"
    "A factory has two machines, Machine A and Machine B. Machine A produces widgets three times as fast as Machine B. "
    "However, Machine B is scheduled to operate for twice as many hours as Machine A. "
    "If Machine A produced 90 widgets in 3 hours, how many widgets did Machine B produce in its scheduled time?\n"
    "Answer:\n"
    "Let's break this down step by step:\n"
    "1.  **Calculate Machine A's production rate:** Machine A produced 90 widgets in 3 hours. To find the rate per hour, we divide the total widgets by the hours worked.\n"
    "    Machine A's rate = 90 / 3 = <<90/3=30>>30 widgets per hour.\n"
    "2.  **Determine Machine B's production rate:** The problem states Machine A works three times as fast as Machine B. Therefore, Machine B's rate is one-third of Machine A's rate.\n"
    "    Machine B's rate = 30 / 3 = <<30/3=10>>10 widgets per hour.\n"
    "3.  **Determine Machine B's operating time:** Machine B is scheduled to work for twice as many hours as Machine A. Machine A worked for 3 hours.\n"
    "    Machine B's time = 3 * 2 = <<3*2=6>>6 hours.\n"
    "4.  **Calculate Machine B's total production:** Now we have Machine B's rate (10 widgets/hour) and its operating time (6 hours).\n"
    "    Total widgets = 10 * 6 = <<10*6=60>>60 widgets.\n"
    "#### 60\n\n"
    "Question:\nJames hires a horse-drawn carriage from 5 PM to 9 PM.  He gets 1 hour free.  The first paid hour is $15 and each hour after that is twice the cost.  How much did he pay?\n"
    "Answer:\nHe got it for 9-5=<<9-5=4>>4 hours\nHe pays for 4-1=<<4-1=3>>3 hours\nThe first hour cost 1*15=$<<1*15=15>>15\nThe other 3-1=2 hours are more expensive\nThey cost 15*2=$<<15*2=30>>30 per hour\nSo those 2 hours cost 2*30=$<<2*30=60>>60\nSo he pays 60+15=$<<60+15=75>>75 per hours\n#### 75\n\n"
)
QUESTION_TEMPLATE = "Question: {question}\nAnswer:\n"


def pick_cuda_device() -> str:
    """The visible GPU with the most free memory.

    A shared node can expose GPUs that other jobs hold; the default ``cuda:0`` may be
    one of them.  Uses nvidia-smi (PCI bus order, matching ``CUDA_DEVICE_ORDER``) so
    that no CUDA context is opened on another job's GPU.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return "cuda:0"  # the scheduler already chose
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        free = [int(line.split(",")[1]) for line in out.strip().splitlines() if line.strip()]
        if free and len(free) == torch.cuda.device_count():
            return f"cuda:{max(range(len(free)), key=free.__getitem__)}"
    except Exception:
        pass
    return "cuda:0"


def build_prompt(question: str) -> str:
    return FEWSHOT_PREFIX + QUESTION_TEMPLATE.format(question=question)


class PolicyError(RuntimeError):
    """Raised when a policy returns an action the harness rules do not allow."""


# --------------------------------------------------------------------------------------
# Model: a lean batched re-implementation of the released WeDLM (Qwen2-style) network.
# --------------------------------------------------------------------------------------


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class CausalLM:
    """Causal-attention transformer with a lane-indexed KV cache.

    ``forward`` processes a padded batch of new tokens for a set of cache lanes.
    New keys/values are written at ``cache_lens[b] + i`` (physical order) and every
    new token attends to the lane's cache plus the new tokens physically before it,
    i.e. a standard causal mask.  Logical positions only enter through RoPE.
    """

    def __init__(self, model_dir: Path, device: torch.device, n_lanes: int, cache_len: int,
                 attn_impl: str = "auto"):
        from safetensors import safe_open

        cfg = json.loads((model_dir / "config.json").read_text())
        self.hidden = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or self.hidden // self.n_heads
        self.n_layers = cfg["num_hidden_layers"]
        self.eps = cfg["rms_norm_eps"]
        self.vocab = cfg["vocab_size"]
        self.device = device
        self.dtype = torch.bfloat16
        theta = cfg.get("rope_theta", 10000.0)
        self.inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64).float().to(device) / self.head_dim)
        )

        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        raw: dict[str, torch.Tensor] = {}
        for fname in sorted(set(index.values())):
            with safe_open(str(model_dir / fname), framework="pt", device=str(device)) as handle:
                for key in handle.keys():
                    raw[key] = handle.get_tensor(key).to(self.dtype)

        self.embed = raw.pop("model.embed_tokens.weight")
        self.final_norm = raw.pop("model.norm.weight")
        self.lm_head = raw.pop("lm_head.weight")
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            layer = {
                "ln1": raw.pop(p + "input_layernorm.weight"),
                "ln2": raw.pop(p + "post_attention_layernorm.weight"),
                "qkv_w": torch.cat([raw.pop(p + f"self_attn.{n}_proj.weight") for n in "qkv"], 0),
                "qkv_b": torch.cat([raw.pop(p + f"self_attn.{n}_proj.bias") for n in "qkv"], 0),
                "o_w": raw.pop(p + "self_attn.o_proj.weight"),
                "gu_w": torch.cat([raw.pop(p + "mlp.gate_proj.weight"), raw.pop(p + "mlp.up_proj.weight")], 0),
                "down_w": raw.pop(p + "mlp.down_proj.weight"),
            }
            self.layers.append(layer)
        if raw:
            raise RuntimeError(f"unused weights: {sorted(raw)[:5]}")
        torch.cuda.empty_cache() if device.type == "cuda" else None

        self.n_lanes = n_lanes
        self.cache_len = cache_len
        shape = (n_lanes, cache_len, self.n_kv, self.head_dim)
        self.k_cache = [torch.zeros(shape, dtype=self.dtype, device=device) for _ in range(self.n_layers)]
        self.v_cache = [torch.zeros(shape, dtype=self.dtype, device=device) for _ in range(self.n_layers)]

        self.flash = None
        if attn_impl in ("auto", "flash") and device.type == "cuda":
            try:
                from flash_attn import flash_attn_with_kvcache

                self.flash = flash_attn_with_kvcache
            except Exception:  # pragma: no cover - depends on container
                if attn_impl == "flash":
                    raise
        self.calls = 0          # incremented by the harness for every forward it issues
        self.hook_calls = 0     # incremented inside forward(); must equal ``calls``

    # -- attention backends ------------------------------------------------------------
    def _attn_flash(self, layer: int, q, k, v, lanes_i32, lens_i32):
        return self.flash(
            q, self.k_cache[layer], self.v_cache[layer], k=k, v=v,
            cache_seqlens=lens_i32, cache_batch_idx=lanes_i32,
            softmax_scale=self.head_dim ** -0.5, causal=True,
        )

    def _attn_sdpa(self, layer: int, q, k, v, lanes_long, write_pos, mask):
        kc, vc = self.k_cache[layer], self.v_cache[layer]
        kc[lanes_long[:, None], write_pos] = k
        vc[lanes_long[:, None], write_pos] = v
        keys = kc[lanes_long].transpose(1, 2)
        vals = vc[lanes_long].transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys, vals, attn_mask=mask[:, None], scale=self.head_dim ** -0.5,
            enable_gqa=True,
        )
        return out.transpose(1, 2)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, lanes: torch.Tensor,
                cache_lens: torch.Tensor, use_flash: bool | None = None) -> torch.Tensor:
        self.hook_calls += 1
        bsz, seq = input_ids.shape
        use_flash = (self.flash is not None) if use_flash is None else use_flash
        x = F.embedding(input_ids, self.embed)
        freqs = positions.float()[..., None] * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(self.dtype)[:, :, None, :]
        sin = emb.sin().to(self.dtype)[:, :, None, :]
        lanes_i32 = lanes.to(torch.int32)
        lens_i32 = cache_lens.to(torch.int32)
        if not use_flash:
            lanes_long = lanes.long()
            offs = torch.arange(seq, device=self.device)
            write_pos = cache_lens.long()[:, None] + offs[None, :]
            key_idx = torch.arange(self.cache_len, device=self.device)
            mask = key_idx[None, None, :] <= write_pos[:, :, None]
        nq, nkv, hd = self.n_heads, self.n_kv, self.head_dim
        for li, w in enumerate(self.layers):
            h = _rmsnorm(x, w["ln1"], self.eps)
            qkv = F.linear(h, w["qkv_w"], w["qkv_b"])
            q, k, v = qkv.split([nq * hd, nkv * hd, nkv * hd], dim=-1)
            q = q.reshape(bsz, seq, nq, hd)
            k = k.reshape(bsz, seq, nkv, hd)
            v = v.reshape(bsz, seq, nkv, hd).contiguous()
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            if use_flash:
                o = self._attn_flash(li, q, k, v, lanes_i32, lens_i32)
            else:
                o = self._attn_sdpa(li, q, k, v, lanes_long, write_pos, mask)
            x = x + F.linear(o.reshape(bsz, seq, nq * hd), w["o_w"])
            h = _rmsnorm(x, w["ln2"], self.eps)
            gate, up = F.linear(h, w["gu_w"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, w["down_w"])
        return _rmsnorm(x, self.final_norm, self.eps)

    @torch.inference_mode()
    def logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_rows, self.lm_head)

    def copy_lane_prefix(self, src_lane: int, dst_lanes: list[int], length: int) -> None:
        idx = torch.tensor(dst_lanes, device=self.device, dtype=torch.long)
        for layer in range(self.n_layers):
            self.k_cache[layer][idx, :length] = self.k_cache[layer][src_lane, :length]
            self.v_cache[layer][idx, :length] = self.v_cache[layer][src_lane, :length]


@torch.inference_mode()
def prediction_stats(logits: torch.Tensor, chunk: int = 512) -> list[list[float]]:
    """argmax token, entropy (nats), top-1 probability, top-2 probability per row."""
    out = []
    for part in logits.split(chunk):
        lf = part.float()
        logp = lf - torch.logsumexp(lf, dim=-1, keepdim=True)
        p = logp.exp()
        ent = -(p * logp).sum(-1)
        top = p.topk(2, dim=-1)
        out.append(torch.stack([top.indices[:, 0].float(), ent, top.values[:, 0], top.values[:, 1]], 1))
    if not out:
        return []
    return torch.cat(out).cpu().tolist()


# --------------------------------------------------------------------------------------
# Policy-facing view
# --------------------------------------------------------------------------------------


class StepView:
    """What a policy sees after a forward (read-only by convention).

    slots          window as processed in the last forward, in logical order; MASK (-1)
                   marks a slot that was a mask token.  ``slots[0]`` is the first
                   uncommitted position.
    mask_token/mask_entropy/mask_prob/mask_prob2
                   per slot; the model's mask-recovery prediction for that slot's own
                   position (None where the slot was filled).
    ar_token/ar_entropy/ar_prob/ar_prob2
                   length len(slots)+1; entry i is the next-token prediction for slot
                   i's position made from the previous position (slot i-1 when it was a
                   filled slot in this forward; for i == 0 the last committed token).
                   None where unavailable.
    committed      tuple of committed generated token ids before this step.
    n_forwards     counted forwards used for this item so far.
    uid            opaque per-item identifier (stable for the item's lifetime).
    """

    __slots__ = (
        "uid", "n_forwards", "committed", "slots", "mask_token", "mask_entropy", "mask_prob",
        "mask_prob2", "ar_token", "ar_entropy", "ar_prob", "ar_prob2", "max_window",
        "max_new_tokens", "_logits", "_mask_rows", "_ar_rows",
    )

    def mask_logits(self, i: int) -> torch.Tensor:
        row = self._mask_rows[i]
        if row is None:
            raise PolicyError(f"no mask prediction for slot {i}")
        return self._logits[row].float()

    def ar_logits(self, i: int) -> torch.Tensor:
        row = self._ar_rows[i]
        if row is None:
            raise PolicyError(f"no next-token prediction for slot {i}")
        if isinstance(row, torch.Tensor):
            return row.float()
        return self._logits[row].float()


class ItemState:
    __slots__ = ("idx", "uid", "lane", "prompt_len", "committed", "slots", "ar_next",
                 "ar_next_logits", "n_fwd", "n_inst", "done", "reason", "gen_len")

    def __init__(self, idx: int, uid: int, lane: int, prompt_len: int):
        self.idx = idx
        self.uid = uid
        self.lane = lane
        self.prompt_len = prompt_len
        self.committed: list[int] = []
        self.slots: list[int] = []
        self.ar_next = None
        self.ar_next_logits = None
        self.n_fwd = 0
        self.n_inst = 0
        self.done = False
        self.reason = ""
        self.gen_len = 0


def _leading_filled(slots: list[int]) -> int:
    n = 0
    for tok in slots:
        if tok == MASK:
            break
        n += 1
    return n


def _as_int(value, what: str) -> int:
    if isinstance(value, bool):
        raise PolicyError(f"{what} must be an int, got bool")
    try:
        return int(operator.index(value))
    except TypeError:
        raise PolicyError(f"{what} must be an int, got {type(value).__name__}") from None


class Harness:
    def __init__(self, model_dir: Path, tokenizer_dir: Path, questions: list[str], n_lanes: int = 96,
                 attn_impl: str = "auto", device: str = "cuda", reserve_gpu: bool = True,
                 log=print):
        from transformers import AutoTokenizer

        self.log = log
        if device == "cuda":
            device = pick_cuda_device()
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            self.log(f"[harness] using {self.device} ({torch.cuda.get_device_name(self.device)})")
        self.tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
        self.prompts = [self.tok.encode(build_prompt(q), add_special_tokens=False) for q in questions]
        prefix = self.tok.encode(FEWSHOT_PREFIX, add_special_tokens=False)
        p = len(prefix)
        for ids in self.prompts:
            m = 0
            lim = min(p, len(ids))
            while m < lim and ids[m] == prefix[m]:
                m += 1
            p = m
        self.prefix_ids = prefix[:p]
        max_prompt = max(len(x) for x in self.prompts)
        cache_len = max_prompt + MAX_NEW_TOKENS + 2 * MAX_WINDOW + 16
        cache_len = int(math.ceil(cache_len / 256) * 256)
        self.n_lanes = n_lanes
        self.prefix_lane = n_lanes  # extra lane holding the shared few-shot prefix KV
        t0 = time.time()
        self.model = CausalLM(model_dir, self.device, n_lanes + 1, cache_len, attn_impl=attn_impl)
        self.log(f"[harness] model loaded in {time.time() - t0:.1f}s; lanes={n_lanes} cache_len={cache_len} "
                 f"prefix_tokens={len(self.prefix_ids)} attn={'flash' if self.model.flash else 'sdpa'}")
        self._prefill_prefix()
        self._blocker = None
        if reserve_gpu and self.device.type == "cuda":
            self._reserve_gpu_memory()

    # ----------------------------------------------------------------------------------
    def _forward(self, ids, pos, lanes, lens):
        self.model.calls += 1
        return self.model.forward(ids, pos, lanes, lens)

    def _prefill_prefix(self) -> None:
        ids = torch.tensor([self.prefix_ids], device=self.device)
        pos = torch.arange(len(self.prefix_ids), device=self.device)[None]
        lanes = torch.tensor([self.prefix_lane], device=self.device)
        lens = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._forward(ids, pos, lanes, lens)

    def _reserve_gpu_memory(self, headroom_gb: float = 10.0) -> None:
        """Hold all but ``headroom_gb`` of the free GPU memory.

        The decoding budget is counted by this harness; a policy must not be able to
        load a private copy of the network and decode with uncounted forwards.  The
        harness's own peak usage is exercised by a warm-up step before reserving.
        """
        self._warmup()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(self.device)
        reserve = int(free - headroom_gb * (1 << 30))
        if reserve > 0:
            self._blocker = torch.empty(reserve, dtype=torch.uint8, device=self.device)
        free_after, _ = torch.cuda.mem_get_info(self.device)
        self.log(f"[harness] reserved {max(reserve, 0) / 2**30:.1f} GiB; device free now {free_after / 2**30:.1f} GiB")

    def _warmup(self) -> None:
        n = min(self.n_lanes, 64)
        lanes = list(range(n))
        self.model.copy_lane_prefix(self.prefix_lane, lanes, len(self.prefix_ids))
        seq = MAX_WINDOW
        ids = torch.full((n, seq), MASK_TOKEN_ID, device=self.device)
        base = len(self.prefix_ids)
        pos = base + torch.arange(seq, device=self.device)[None].expand(n, seq)
        lens = torch.full((n,), base, dtype=torch.int32, device=self.device)
        hidden = self._forward(ids, pos, torch.tensor(lanes, device=self.device), lens)
        prediction_stats(self.model.logits(hidden.reshape(-1, hidden.shape[-1])))
        # a full-size prefill chunk too
        suffix = max(len(p) for p in self.prompts) - base
        ids = torch.full((min(n, 16), suffix), MASK_TOKEN_ID, device=self.device)
        pos = base + torch.arange(suffix, device=self.device)[None].expand(ids.shape[0], suffix)
        self._forward(ids, pos, torch.tensor(lanes[: ids.shape[0]], device=self.device), lens[: ids.shape[0]])

    # ----------------------------------------------------------------------------------
    def run(self, policy, item_indices: list[int] | None = None, progress_every: int = 250) -> list[dict]:
        """Decode every item with ``policy``; returns one raw record per item."""
        order = list(range(len(self.prompts))) if item_indices is None else list(item_indices)
        queue = deque(order)
        free = list(range(self.n_lanes))[::-1]
        active: dict[int, ItemState] = {}
        records: dict[int, dict] = {}
        uid_counter = 0
        t0 = time.time()
        calls_start = self.model.calls
        hook_start = self.model.hook_calls
        while queue or active:
            refill_at = max(1, self.n_lanes // 8)
            if queue and free and (len(free) >= refill_at or not active or len(queue) < refill_at):
                batch = []
                while queue and free:
                    batch.append((free.pop(), queue.popleft()))
                for start in range(0, len(batch), 16):
                    chunk = batch[start:start + 16]
                    states = []
                    for lane, idx in chunk:
                        uid_counter += 1
                        states.append(ItemState(idx, uid_counter, lane, len(self.prompts[idx])))
                    self._prefill(states, policy)
                    for st in states:
                        if st.done:
                            records[st.idx] = self._record(st)
                            free.append(st.lane)
                        else:
                            active[st.lane] = st
            if not active:
                continue
            finished = self._decode_step([active[k] for k in sorted(active)], policy)
            for st in finished:
                records[st.idx] = self._record(st)
                del active[st.lane]
                free.append(st.lane)
            if progress_every and len(records) and len(records) % progress_every == 0 and finished:
                self.log(f"[harness] {len(records)}/{len(order)} items, {time.time() - t0:.0f}s")
        if self.model.calls - calls_start != self.model.hook_calls - hook_start:
            raise PolicyError("network was invoked outside the harness's counted forwards")
        return [records[i] for i in order]

    def _record(self, st: ItemState) -> dict:
        gen = st.committed[: st.gen_len]
        return {
            "index": st.idx,
            "token_ids": gen,
            "n_generated": len(gen),
            "n_forwards": st.n_fwd,
            "n_token_instances": st.n_inst,
            "finish_reason": st.reason,
            "text": self.tok.decode(gen, skip_special_tokens=True),
        }

    # ----------------------------------------------------------------------------------
    def _prefill(self, states: list[ItemState], policy) -> None:
        base = len(self.prefix_ids)
        lanes = [st.lane for st in states]
        self.model.copy_lane_prefix(self.prefix_lane, lanes, base)
        suffixes = [self.prompts[st.idx][base:] for st in states]
        seq = max(len(s) for s in suffixes)
        ids = torch.full((len(states), seq), MASK_TOKEN_ID, dtype=torch.long)
        for b, s in enumerate(suffixes):
            ids[b, : len(s)] = torch.tensor(s)
        ids = ids.to(self.device)
        pos = (base + torch.arange(seq, device=self.device))[None].expand(len(states), seq)
        lens = torch.full((len(states),), base, dtype=torch.int32, device=self.device)
        hidden = self._forward(ids, pos, torch.tensor(lanes, device=self.device), lens)
        last = torch.tensor([len(s) - 1 for s in suffixes], device=self.device)
        rows = hidden[torch.arange(len(states), device=self.device), last]
        logits = self.model.logits(rows)
        stats = prediction_stats(logits)
        for b, st in enumerate(states):
            st.ar_next = stats[b]
            st.ar_next_logits = logits[b].clone()
            view = StepView()
            view.uid = st.uid
            view.n_forwards = 0
            view.committed = ()
            view.slots = []
            view.mask_token = []
            view.mask_entropy = []
            view.mask_prob = []
            view.mask_prob2 = []
            a = st.ar_next
            view.ar_token = [int(a[0])]
            view.ar_entropy = [a[1]]
            view.ar_prob = [a[2]]
            view.ar_prob2 = [a[3]]
            view.max_window = MAX_WINDOW
            view.max_new_tokens = MAX_NEW_TOKENS
            view._logits = None
            view._mask_rows = []
            view._ar_rows = [st.ar_next_logits]
            action = policy.start(view)
            self._apply(st, action, [], [list(a)], [st.ar_next_logits], None)

    def _decode_step(self, states: list[ItemState], policy) -> list[ItemState]:
        bsz = len(states)
        seq = max(len(st.slots) for st in states)
        ids = [[MASK_TOKEN_ID] * seq for _ in range(bsz)]
        pos = [[0] * seq for _ in range(bsz)]
        orders = []
        for b, st in enumerate(states):
            slots = st.slots
            filled = [i for i, t in enumerate(slots) if t != MASK]
            masks = [i for i, t in enumerate(slots) if t == MASK]
            order = filled + masks
            orders.append(order)
            c = st.prompt_len + len(st.committed)
            row_ids, row_pos = ids[b], pos[b]
            for j, i in enumerate(order):
                t = slots[i]
                row_ids[j] = MASK_TOKEN_ID if t == MASK else t
                row_pos[j] = c + i
            for j in range(len(order), seq):
                row_pos[j] = c + j
        lanes = torch.tensor([st.lane for st in states], device=self.device)
        lens = torch.tensor([st.prompt_len + len(st.committed) for st in states], dtype=torch.int32,
                            device=self.device)
        ids_t = torch.tensor(ids, device=self.device)
        pos_t = torch.tensor(pos, device=self.device)
        hidden = self._forward(ids_t, pos_t, lanes, lens)
        flat_b, flat_j, row_of = [], [], []
        for b, order in enumerate(orders):
            base = len(flat_b)
            row_of.append(base)
            flat_b.extend([b] * len(order))
            flat_j.extend(range(len(order)))
        rows = hidden[torch.tensor(flat_b, device=self.device), torch.tensor(flat_j, device=self.device)]
        logits = self.model.logits(rows)
        stats = prediction_stats(logits)

        finished = []
        for b, st in enumerate(states):
            order = orders[b]
            slots = st.slots
            n = len(slots)
            mask_rows = [None] * n
            ar_rows = [None] * (n + 1)
            ar_rows[0] = st.ar_next_logits
            ar_stats = [None] * (n + 1)
            ar_stats[0] = st.ar_next
            mask_stats = [None] * n
            base = row_of[b]
            for j, i in enumerate(order):
                r = base + j
                if slots[i] == MASK:
                    mask_rows[i] = r
                    mask_stats[i] = stats[r]
                else:
                    ar_rows[i + 1] = r
                    ar_stats[i + 1] = stats[r]
            st.n_fwd += 1
            st.n_inst += n
            view = StepView()
            view.uid = st.uid
            view.n_forwards = st.n_fwd
            view.committed = tuple(st.committed)
            view.slots = list(slots)
            view.mask_token = [None if s is None else int(s[0]) for s in mask_stats]
            view.mask_entropy = [None if s is None else s[1] for s in mask_stats]
            view.mask_prob = [None if s is None else s[2] for s in mask_stats]
            view.mask_prob2 = [None if s is None else s[3] for s in mask_stats]
            view.ar_token = [None if s is None else int(s[0]) for s in ar_stats]
            view.ar_entropy = [None if s is None else s[1] for s in ar_stats]
            view.ar_prob = [None if s is None else s[2] for s in ar_stats]
            view.ar_prob2 = [None if s is None else s[3] for s in ar_stats]
            view.max_window = MAX_WINDOW
            view.max_new_tokens = MAX_NEW_TOKENS
            view._logits = logits
            view._mask_rows = mask_rows
            view._ar_rows = ar_rows
            action = policy.step(view)
            self._apply(st, action, mask_stats, ar_stats, ar_rows, logits)
            if not st.done and st.n_fwd >= MAX_FORWARDS_PER_ITEM:
                st.done = True
                st.reason = "forward_budget"
                st.gen_len = len(st.committed)
            if st.done:
                finished.append(st)
        return finished

    # ----------------------------------------------------------------------------------
    def _apply(self, st: ItemState, action, mask_stats, ar_stats, ar_rows, logits) -> None:
        """Validate and apply a policy action using harness-held state only.

        ``mask_stats``/``ar_stats`` are the harness's own prediction lists for the
        forward just run (never the lists handed to the policy), and ``st.slots`` is
        the window as processed, so mutating the view cannot inject tokens.
        """
        if not isinstance(action, dict):
            raise PolicyError(f"policy must return a dict, got {type(action).__name__}")
        unknown = set(action) - {"commit", "remask", "fill", "window"}
        if unknown:
            raise PolicyError(f"unknown action keys {sorted(unknown)}")
        slots = st.slots
        n = len(slots)
        lead = _leading_filled(slots)
        commit = action.get("commit")
        commit = lead if commit is None else _as_int(commit, "commit")
        if not 0 <= commit <= lead:
            raise PolicyError(f"commit={commit} but only {lead} leading slots were processed filled")
        new_slots = list(slots[commit:])
        for i in action.get("remask") or ():
            i = _as_int(i, "remask index")
            if not commit <= i < n or slots[i] == MASK:
                raise PolicyError(f"remask index {i} is not an uncommitted filled slot")
            new_slots[i - commit] = MASK
        window = action.get("window")
        window = len(new_slots) if window is None else _as_int(window, "window")
        if not 1 <= window <= MAX_WINDOW:
            raise PolicyError(f"window={window} outside [1, {MAX_WINDOW}]")
        if window < len(new_slots):
            new_slots = new_slots[:window]
        else:
            new_slots.extend([MASK] * (window - len(new_slots)))
        fill = action.get("fill") or {}
        if not isinstance(fill, dict):
            raise PolicyError("fill must be a dict {slot_index: 'mask' | 'ar'}")
        for i, src in fill.items():
            i = _as_int(i, "fill index")
            j = i - commit
            if not 0 <= j < window:
                raise PolicyError(f"fill index {i} outside the next window")
            if new_slots[j] != MASK:
                raise PolicyError(f"fill index {i} is not a masked slot")
            if src == "mask":
                if i >= n or mask_stats[i] is None:
                    raise PolicyError(f"no mask prediction for slot {i}")
                new_slots[j] = int(mask_stats[i][0])
            elif src == "ar":
                if i > n or ar_stats[i] is None:
                    raise PolicyError(f"no next-token prediction for slot {i}")
                new_slots[j] = int(ar_stats[i][0])
            else:
                raise PolicyError(f"fill source must be 'mask' or 'ar', got {src!r}")

        if commit:
            old_len = len(st.committed)
            st.committed.extend(slots[:commit])
            st.ar_next = None if ar_stats[commit] is None else list(ar_stats[commit])
            row = ar_rows[commit]
            if row is None:
                st.ar_next_logits = None
            elif isinstance(row, torch.Tensor):
                st.ar_next_logits = row
            else:
                st.ar_next_logits = logits[row].clone()
            self._check_stop(st, old_len)
        st.slots = new_slots

    def _check_stop(self, st: ItemState, old_len: int) -> None:
        toks = st.committed
        for k in range(old_len, len(toks)):
            if toks[k] in STOP_TOKEN_IDS:
                st.done, st.reason, st.gen_len = True, "stop_token", k + 1
                break
        limit = st.gen_len if st.done else len(toks)
        if limit >= MAX_NEW_TOKENS and not (st.done and limit == MAX_NEW_TOKENS):
            st.done, st.reason, st.gen_len = True, "max_new_tokens", MAX_NEW_TOKENS
            limit = MAX_NEW_TOKENS
        start = max(0, old_len - 8)
        tail = self.tok.decode(toks[start:limit], skip_special_tokens=True)
        if any(s in tail for s in STOP_STRINGS):
            for m in range(max(old_len, 1), limit + 1):
                text = self.tok.decode(toks[start:m], skip_special_tokens=True)
                if any(s in text for s in STOP_STRINGS):
                    st.done, st.reason, st.gen_len = True, "stop_string", m
                    break


# --------------------------------------------------------------------------------------
# Submission loading
# --------------------------------------------------------------------------------------


def load_policy(submission_dir: Path, repo_root: Path):
    spec = json.loads((submission_dir / "submission.json").read_text())
    entry = spec["policy"]
    path_str, _, cls_name = entry.partition(":")
    path = (repo_root / path_str).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"policy file {path_str} not found")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    module_name = f"_submission_policy_{submission_dir.name}"
    mod_spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[module_name] = module
    mod_spec.loader.exec_module(module)
    cls = getattr(module, cls_name)
    return cls(**(spec.get("kwargs") or {}))
