# WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.22737"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.22737-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.22737](https://arxiv.org/abs/2512.22737) |
|:---|:---|
| **Domain** | Language model inference |
| **TL;DR** | WeDLM makes diffusion-style parallel token recovery compatible with |

## Summary

WeDLM targets the inference bottleneck of token-by-token autoregressive
generation. It combines causal mask recovery, dual-stream masking, and streaming
parallel decoding to recover masked tokens under standard causal attention while
growing a reusable left-to-right prefix. The paper reports that this preserves
or improves quality relative to strong autoregressive backbones and increases
inference efficiency against optimized serving baselines.

This reproduction packages the official implementation and evaluates released
WeDLM weights on a small curated reasoning benchmark. The scores measure both
answer quality and cache-friendly decoding efficiency.

## Problem

How can a language-generation system produce high-quality answers while
increasing the amount of useful generated text obtained from each decoding
forward pass?

The validated benchmark focuses on short math and structured-reasoning prompts
from a fast curated arithmetic set. A submitted method receives a prompt,
generates normal text, and is evaluated on whether the final numeric answer is
correct and whether its decoding counters show useful parallel progress.

## The paper's method

WeDLM adapts autoregressive language models into diffusion-style decoders while
retaining standard causal attention and KV-cache compatibility.

## Key results of the paper

- The reproduced conservative and aggressive WeDLM settings both achieved exact
- Both WeDLM settings committed more than one generated token per decode forward,
- The aggressive operating point further reduced decode forwards, exposing an

## Run it

```bash
pip install sciworld
sw research 2512.22737 --mode innovate --agent claude-code
sw evaluate 2512.22737
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

