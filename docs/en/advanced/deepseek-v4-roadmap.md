# DeepSeek-V4-Flash RL Roadmap

This roadmap targets a reproducible **Megatron training + vLLM rollout** path for DeepSeek-V4-Flash on AMD GPUs. The first release prioritizes a complete GRPO loop, online weight updates, and recovery. The roadmap is intentionally staged: CP=1 and a fixed FP8 checkpoint come before packed sequences, broader precision modes, and larger model variants.

This page is the English roadmap for [RL-Align/vime#46](https://github.com/RL-Align/vime/issues/46).

## Scope

- **Model:** `DeepSeek-V4-Flash`; Pro and V4.1 are follow-up tracks.
- **Training:** Megatron/Bridge, BF16 training, GRPO, router replay.
- **Rollout:** vLLM, FP8 checkpoint, vLLM weight refit and versioned cache lifecycle.
- **Hardware:** AMD MI355X/gfx950 is the reference platform; other AMD GPUs require separate validation.
- **Initial limits:** CP=1, short-context fixture, MTP disabled, disaggregated mode first.

## Milestones

| Order | Deliverable | Done when |
| --- | --- | --- |
| 1 | **Environment and baseline**: pin ROCm, PyTorch, Triton, TE, Megatron, Bridge, vLLM, TMS, and the container digest; reproduce the upstream reference and run an existing vime model. | The image is reproducible, version provenance is recorded, and real GPU logs show rollout, training, weight sync, offload, and resume working. |
| 2 | **Model and checkpoint support**: add the V4 provider, tokenizer/chat encoding, CSA/HCA attention, compressor, DSA indexer, mHC, hash/learned MoE routing, and HF↔Megatron conversion. | A four-layer fixture loads and runs forward/backward; fixed-token logits are within the declared tolerance; missing or unexpected checkpoint keys fail fast. |
| 3 | **Precision and weight updates**: align dense, expert, KV, and indexer quantization; implement vLLM bucket refit, scale handling, name mapping, cache/version updates, and safe sleep/wake behavior. | Two online updates match a fresh-load reference; all updated parameters and scales are finite and non-zero. |
| 4 | **Minimal GRPO loop**: connect real rollout, training, weight sync, R3 router replay, and learned/hash router coverage under CP=1. | At least 10 steps produce non-zero gradients, correct routing, stable train/rollout logprob drift, and a resumable checkpoint. |
| 5 | **Full Flash release**: run the complete model on the reference AMD topology; add stability checks, training recovery, nightly CI, and a documented recipe. | At least 100 steps complete; a resumed run continues training and weight updates; the recipe publishes hardware, precision, throughput, memory, and known limitations. |

## Follow-up work

- THD packing, continuous CP, segment isolation, compressed-boundary handling, and throughput tuning.
- Native FP4/MXFP4 refit and training-side QAT.
- MTP/speculative decoding, long-context and KV-offload validation.
- CUDA reference parity, DeepSeek-V4-Pro, and DeepSeek-V4.1 support.
- Bitwise train/rollout consistency after the hardware-specific kernels are available.

## Acceptance gates

- Fix the model revision, token IDs, masks, weight version, logprob definition, and quantization settings for every comparison.
- Gate each stage with converter parity, forward/backward correctness, weight-update correctness, `train_rollout_logprob_abs_diff`, KL, reward/eval behavior, and resume tests.
- Do not claim model support from serving alone; the release gate requires a complete RL loop with verified updates and recovery.

## References

- [Miles DeepSeek-V4 day-0 RL](https://www.lmsys.org/blog/2026-04-25-deepseek-v4)
- [verl DeepSeek-V4 GRPO](https://github.com/verl-project/verl/pull/6473)
- [verl AMD V4-Flash validation](https://verl-project.github.io/posts/2026-10-30-deepseek-v4-flash-rl-rocm/)
- [slime Megatron upgrade](https://github.com/THUDM/slime/pull/2514)
