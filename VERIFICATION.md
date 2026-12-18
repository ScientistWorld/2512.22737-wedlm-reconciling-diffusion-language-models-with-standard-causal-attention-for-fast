# Verification Report (final hardening iteration)

- **Method.** The paper's Streaming Parallel Decoding (Algorithm 1) at the
  released engine defaults (W=16, τ=0.4, λ=0.02). It is expressed as a policy
  (`method/wedlm_policy.py`) that follows the official sampler step for step.
  It runs on the released WeDLM-7B-Instruct checkpoint through the
  evaluator-owned harness, which performs the topological reordering.
- **Core claim, reproduced on 3000 hidden GSM8K problems.**
  - The reference gets 1.86 tokens per counted forward at 0.891 accuracy.
  - Sequential decoding of the same checkpoint gets 1.00 at 0.912.
  - Block-wise stop-and-wait decoding gets 1.54 at 0.897 (paper Fig. 4c).
  - The τ trade-off (Fig. 4a) and the λ effect (Fig. 4b) show in the paper's
    direction.
- **Gym properties.**
  - The evaluator owns the counters, text, answers, baselines and floor.
  - Better variants rank clearly higher; worse and weaker ones rank lower.
  - The shortcuts from REDTEAM.md are closed (see `HARDENING.md`).
- **Not reproduced.** The training stage, and wall-clock speed against vLLM.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium-high
