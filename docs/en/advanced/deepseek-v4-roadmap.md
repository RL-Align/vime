# DeepSeek-V4 RL Roadmap

This roadmap targets a reproducible **Megatron training + vLLM rollout** path for DeepSeek-V4, starting with DeepSeek-V4-Flash and covering GRPO, online weight updates, and checkpoint recovery.

## Scope

- **Model:** DeepSeek-V4-Flash first; Pro and V4.1 are follow-up tracks.
- **Training:** Megatron/Bridge, BF16 training, GRPO, MoE router replay, and indexer replay.
- **Rollout:** vLLM, FP8 checkpoint support, weight refit, and versioned KV-cache lifecycle.
- **Initial limits:** CP=1, short-context fixture, MTP disabled, and a fixed reference topology selected in P0.

## Milestones

| Order | Deliverable | Done when |
| --- | --- | --- |
| 1 | **Environment and baseline:** pin the accelerator runtime, PyTorch, Triton, TE, Megatron, Bridge, vLLM, TMS, and container digest; reproduce the reference and run an existing vime model. | The image is reproducible, provenance is recorded, and logs show rollout, training, weight sync, offload, and resume working. |
| 2 | **Model and checkpoint support:** add the V4 provider, tokenizer/chat encoding, CSA/HCA attention, compressor, DSA indexer, mHC, hash/learned MoE routing, and HF↔Megatron conversion. | A four-layer fixture passes forward/backward; fixed-token logits meet the declared tolerance; missing or unexpected checkpoint keys fail fast. |
| 3 | **Precision and weight updates:** align dense, expert, KV, and indexer quantization; implement vLLM bucket refit, scale handling, name mapping, cache/version updates, and safe sleep/wake. | Two online updates match a fresh-load reference; all updated parameters and scales are finite and non-zero. |
| 4 | **Minimal GRPO loop:** connect rollout, training, weight sync, router replay, indexer replay, and learned/hash router coverage under CP=1. | At least 10 steps produce non-zero gradients, correct routing, stable train/rollout logprob drift, and a resumable checkpoint. |
| 5 | **Full Flash release:** run the complete model on the reference topology; add recovery, CI, and a documented recipe. | At least 100 steps complete; a resumed run continues training and weight updates; the recipe publishes precision, throughput, memory, topology, and known limitations. |

## Follow-up work

- THD packing, continuous CP, segment isolation, compressed-boundary handling, and throughput tuning.
- Native FP4/MXFP4 refit and training-side QAT.
- MTP/speculative decoding, long-context, and KV-offload validation.
- Additional hardware backends and hardware-specific kernels.
- DeepSeek-V4-Pro, DeepSeek-V4.1, and bitwise train/rollout consistency.

## Acceptance gates

Fix the model revision, token IDs, masks, weight version, logprob definition, and quantization settings for every comparison. Gate each stage with converter parity, forward/backward correctness, weight-update correctness, `train_rollout_logprob_abs_diff`, KL, reward/eval behavior, and resume tests.

## References

- [DeepSeek-V4 in vLLM](https://vllm-project.github.io/2026/04/24/deepseek-v4.html)
- [Miles DeepSeek-V4 day-0 RL](https://www.lmsys.org/blog/2026-04-25-deepseek-v4)
- [verl DeepSeek-V4 GRPO](https://github.com/verl-project/verl/pull/6473)
- [verl V4 quantized weight refit](https://github.com/verl-project/verl/pull/7224)
- [slime Megatron upgrade](https://github.com/THUDM/slime/pull/2514)
