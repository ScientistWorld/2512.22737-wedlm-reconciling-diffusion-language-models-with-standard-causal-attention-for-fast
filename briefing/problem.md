# Problem Definition

## Research Question

A language model can be asked to produce more than one output token per network
forward pass. How many useful output tokens can a decoding procedure obtain per
forward pass from a fixed, released checkpoint, without making the answers worse?

## Setting

- **Model.** The released `tencent/WeDLM-7B-Instruct` checkpoint (bf16), fixed.
  Training or fine-tuning it is out of scope: the hidden test only runs decoding.
  Besides the usual next-token prediction at every input position, the checkpoint
  can also predict the token at a position that is fed as the special mask token
  (`151665`). The two kinds of prediction can be mixed in one forward pass.
- **Task.** GSM8K grade-school math word problems. Every problem uses the same
  fixed 3-shot prompt (`FEWSHOT_PREFIX` + `Question: {q}\nAnswer:\n`). Decoding is
  greedy and stops at an end-of-text token, at the strings `Question` or `Problem`,
  or after 512 new tokens.
- **What you submit.** A *decoding policy*: a Python class that the evaluator
  calls after every forward pass it runs. The policy decides which model
  predictions to accept and which positions to work on next. The evaluator owns
  the model, the KV cache, the prompt, the counters and the final text. A policy
  can only accept tokens that are the model's own argmax predictions from a
  forward the evaluator ran and counted. The full interface is in
  `briefing/evaluation.md`.

## Inputs

For every problem, the policy sees only what the model predicted in the last
forward pass: per-slot predicted tokens, entropies, top-1 and top-2
probabilities and full logits. It also sees the tokens committed so far and its
own forward count. It never sees the question text separately from the prompt,
or any answer.

## Outputs

The evaluator records the committed token ids, the number of forwards and the
number of token instances processed for each problem. You do not write
predictions or counters; you register a submission instead:

```
outputs/<name>/submission.json
{"method": "<name>", "policy": "path/to/file.py:ClassName", "kwargs": {...}}
```

## Success Criteria

More generated tokens per counted forward pass (benefit), at GSM8K answer
accuracy that stays at or above a fixed floor and preferably does not drop at all
(constraint). Sequential one-token-per-forward decoding of the same checkpoint
defines the quality level to preserve.
