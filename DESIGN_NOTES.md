# Train/Test Evaluation Design Notes (final hardening iteration)

## Design

- **Harness.** `eval/train/` and `eval/test/` each hold their own copy of the
  decoding harness (`harness.py`), the evaluator (`evaluate.py`), the
  evaluator-owned baselines (`baselines.py`) and the quality floor
  (`config.json`). They share no imports, and neither imports `method/`.
- **Submissions.** A submission is `outputs/<name>/submission.json`, which
  points at a decoding-policy class. Both scripts discover every submission on
  disk and always add the three baselines with the evaluator's own code.
- **Child runs.** Each submission runs in its own subprocess through the
  harness. The child writes raw per-item records: token ids, forwards and
  token instances.
- **Scoring.** The parent deletes the score file first. After all children
  exit, it loads the answers and re-decodes the token ids with its own
  byte-level BPE decoder. It then recomputes accuracy, tokens/forward and
  prefix cacheability.
- **Failures.** Impossible records, rule violations, crashes, uncounted network
  calls and accuracy below the floor all give the worst value in every metric.
- **Splits.**
  - Test: 3000 GSM8K problems (all 1319 test plus 1681 train), only in
    `eval/test/`.
  - Train: 400 other GSM8K-train problems in `data/`.
  - `eval/test/build_split.py` (seed 20251226) rebuilds both splits from
    public GSM8K.

## Checks run

- Login-node logic test with a stub model:
  - injection, committing unprocessed slots and window overflow raise
    `PolicyError`;
  - view tampering has no effect;
  - verified decoding reproduces sequential decoding;
  - stop rules work.
- GPU self-check (`hardening/selfcheck.py`): the lean batched model agrees with
  the released HF implementation on every argmax, for prefill and for a
  reordered window. Flash and SDPA agree, and a batch agrees with a single lane.
- The full hidden test and train slice for the reference, 3 baselines, 8
  variants and 7 shortcut policies (see `HARDENING.md`).
- `python validate.py` passes.
