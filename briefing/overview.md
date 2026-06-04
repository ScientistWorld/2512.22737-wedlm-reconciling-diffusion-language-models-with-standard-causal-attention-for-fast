# Overview

- **Paper ID:** 2512.22737
- **Title:** WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference
- **Domain:** Language model inference
- **TL;DR:** WeDLM makes diffusion-style parallel token recovery compatible with
  causal attention and KV caching so multiple cache-valid tokens can be
  committed per decoding forward.

## Short Summary

WeDLM targets the inference bottleneck of token-by-token autoregressive
generation. It combines causal mask recovery, dual-stream masking, and streaming
parallel decoding to recover masked tokens under standard causal attention while
growing a reusable left-to-right prefix. The paper reports that this preserves
or improves quality relative to strong autoregressive backbones and increases
inference efficiency against optimized serving baselines.

This reproduction packages the official implementation and evaluates released
WeDLM weights on a small curated reasoning benchmark. The scores measure both
answer quality and cache-friendly decoding efficiency.

## Key Results

- The reproduced conservative and aggressive WeDLM settings both achieved exact
  final-answer accuracy on the curated benchmark.
- Both WeDLM settings committed more than one generated token per decode forward,
  while the one-position baseline remained at one token per forward.
- The aggressive operating point further reduced decode forwards, exposing an
  additional quality-efficiency setting.
