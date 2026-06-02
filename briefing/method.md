# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
## Paper Method

WeDLM adapts autoregressive language models into diffusion-style decoders while
retaining standard causal attention.

The key training mechanism is causal mask recovery. Masked and observed tokens
are topologically reordered so observed tokens occupy the physical prefix, while
their original logical positions are preserved through RoPE position IDs. Under
a normal causal mask, masked positions can therefore attend to all observed
tokens without bidirectional attention.

The paper also trains with dual-stream masking: a clean memory stream supplies
finalized history, while a masked prediction stream learns to recover tokens in
blocks. This reduces the mismatch between denoising training and prefix-based
inference.

At inference time, Streaming Parallel Decoding maintains a sliding window of
filled and masked slots. Each step reorders filled slots before masks, runs a
causal forward with the existing KV cache, commits the leftmost contiguous
filled prefix, fills low-entropy mask slots using a distance-penalized confidence
rule, and appends new masks to keep the window size stable.

This workspace vendors the official Tencent WeDLM implementation and uses the
released `tencent/WeDLM-7B-Instruct` weights for the scaled reproduction.
