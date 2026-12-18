# Overview

- **Paper ID:** 2512.22737
- **Title:** WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference
- **Domain:** Language model inference
- **TL;DR:** WeDLM makes diffusion-style parallel token recovery compatible with
  causal attention and KV caching, so several cache-valid tokens can be committed
  per decoding forward.

## Short Summary

WeDLM targets the inference bottleneck of token-by-token autoregressive
generation. It combines causal mask recovery, dual-stream masking and streaming
parallel decoding to recover masked tokens under standard causal attention while
growing a reusable left-to-right prefix. The paper reports two things:
- quality is preserved or improved relative to strong autoregressive backbones;
- inference is faster than optimized AR serving.

This gym fixes the released WeDLM-7B-Instruct checkpoint and the GSM8K task.
It measures a submitted decoding policy through an evaluator-owned harness that:
- counts every forward itself;
- scores generated tokens per forward together with answer accuracy.

## Key Results (hidden test, 3000 GSM8K problems)

- The reference, streaming parallel decoding with the released engine defaults,
  gets 1.86 tokens per forward at 0.891 accuracy.
- Sequential decoding of the same checkpoint gets 1.00 tokens per forward at
  0.912 accuracy.
- Block-wise stop-and-wait decoding gets 1.54 tokens per forward at 0.897
  accuracy; the paper's Fig. 4(c) shows the same streaming-over-block-wise
  ordering.
- There is headroom above the reference. Policies written during hardening
  reached 2.8 to 3.7 tokens per forward at 0.906 to 0.909 accuracy.
