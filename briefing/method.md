# Paper Method

## Key Contribution

WeDLM adapts autoregressive language models into diffusion-style decoders while
retaining standard causal attention and KV-cache compatibility.

## Approach

The key training mechanism is causal mask recovery. Masked and observed tokens
are topologically reordered so observed tokens occupy the physical prefix, while
their original logical positions are preserved through RoPE position IDs. Under
a normal causal mask, masked positions can attend to all observed tokens without
bidirectional attention.

The paper also trains with dual-stream masking: a clean memory stream supplies
finalized history, while a masked prediction stream learns to recover tokens in
blocks. This reduces the mismatch between denoising training and prefix-based
inference.

At inference time, Streaming Parallel Decoding maintains a sliding window of
filled and masked slots. Each step reorders filled slots before masks, runs a
causal forward with the existing KV cache, commits the leftmost contiguous
filled prefix, fills low-entropy mask slots using a distance-penalized confidence
rule, and appends new masks to keep the window size stable.

## Main Claims

The central claim is that diffusion-style parallel decoding can preserve the
quality of strong autoregressive backbones while improving practical inference
efficiency under cache-friendly causal attention. Secondary claims include
quality preservation across broad reasoning, code, and knowledge benchmarks and
improved speed over optimized autoregressive serving in matched settings.

This workspace vendors the official Tencent WeDLM implementation and uses the
released `tencent/WeDLM-7B-Instruct` weights for the scaled reproduction.
