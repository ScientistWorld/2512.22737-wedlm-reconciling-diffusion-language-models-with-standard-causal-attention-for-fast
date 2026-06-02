# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
## Overview

WeDLM is a diffusion-style language model framework designed to make parallel
token recovery compatible with standard causal attention and KV caching. It uses
topological reordering, dual-stream masking, and streaming parallel decoding to
commit multiple cache-valid prefix tokens per forward pass.

This reproduction packages the official implementation and evaluates released
WeDLM weights on a small curated reasoning benchmark. The scores measure both
answer quality and the constraint the paper emphasizes: cache-friendly decoding
efficiency.
