# Penghe Li / 李鹏赫

PhD candidate in Artificial Intelligence at Harbin Institute of Technology (HIT), advised by Prof. Jianbin Qiu (邱剑彬).

I work on efficient inference for large language and vision-language models, with a focus on edge VLMs, mixed-precision quantization, and visual KV-cache.

## Research interests

- Edge vision-language models (VLMs)
- Mixed-precision quantization
- Visual KV-cache
- Model-system co-design for inference

## Open-source contributions (PRs pending review)

Correctness fixes and encoder CUDA graph support submitted to upstream projects. As of 2026-12-31, none of these pull requests have been merged. Please treat them as pending review, not as upstream-adopted work.

**Primary**

- [FlashInfer #9309](https://github.com/flashinfer-ai/flashinfer/pull/9309) — Align FA2 JIT dispatch with instantiated query tiles to avoid dynamic linking failures; adds compile, link, and load regression tests. Status: open, 617 commits behind current main; a targeted CI request and independent SM86 JIT/linkage validation (16/16) have been posted, still awaiting maintainer authorization and review.
- [Triton #12510](https://github.com/triton-lang/triton/pull/12510) — Make MXFP4 nearest-even rounding elementwise, so one element's rounding is not affected by unrelated values; adds midpoint and neighbor regressions. Status: open, awaiting review.

**Other open PRs**

- [Triton #12598](https://github.com/triton-lang/triton/pull/12598) — Preserve closure bindings when the interpreter rewrites kernels.
- [SGLang #44162](https://github.com/sgl-project/sglang/pull/44162) — Compensate cumulative request-arrival-time drift in the serving benchmark.
- [vLLM #71488](https://github.com/vllm-project/vllm/pull/71488) — Load Pixtral HF projector weights and undo the vision Q/K RoPE permutation, so HF shards match Mistral-format loads; adds synthetic-weight regression tests. Status: open; reviewer comments received and a follow-up was pushed, still awaiting further review.
- [vLLM #76985](https://github.com/vllm-project/vllm/pull/76985) — Compute per-layer embeddings (`embed_tokens_per_layer`) in text-only `Gemma3nForCausalLM` so logits match HuggingFace; adds CPU regression tests. Status: open, awaiting review.
- [vLLM #78217](https://github.com/vllm-project/vllm/pull/78217) — Add opt-in image encoder CUDA graph support for `MiMo-V2-Omni` (part of RFC #38175), precomputing 2D RoPE, `cu_seqlens`, and column-SWA permutation indices outside the graph; adds GPU capture/replay and guard regression tests. Status: open, awaiting review.
- [FlashInfer #11404](https://github.com/flashinfer-ai/flashinfer/pull/11404) — Preserve `NaN` logsumexp propagation in `MergeState*Kernel` and `state_t::merge` while keeping `-inf` empty-state semantics; adds FP16/BF16 GPU regression tests across `merge_state`, `merge_state_in_place`, and `merge_states`. Status: open, awaiting review.
- [FlashInfer #11476](https://github.com/flashinfer-ai/flashinfer/pull/11476) — Propagate `NaN` scales in `FP8TokenHeadQuantizeAppendPagedKVCacheWithSlotMappingKernel` and `fp8_pth_block_max` using bitwise NaN checks resilient to `-use_fast_math`; adds FP16/BF16 E4M3/E5M2 regression tests across single-warp and two-warp head dims. Status: open, awaiting review.
- [FlashInfer #11477](https://github.com/flashinfer-ai/flashinfer/pull/11477) — Propagate `NaN` block scales in `FusedAddRMSNormFP8BlockQuantKernel` across lane, warp-subgroup, and floor reductions; adds FP16/BF16 regression tests for `input`, `residual`, and `weight` NaNs. Status: open, awaiting review.
- [FlashInfer #11550](https://github.com/flashinfer-ai/flashinfer/pull/11550) — Validate `cos_sin_cache` 2D rank and `rope_dim` width in `rope_quantize` and `rope_quantize_append_paged_kv_cache` to prevent silent RoPE position shifts or out-of-bounds reads; adds regression tests across both FP8 RoPE entry points. Status: open; maintainer review received and follow-up commits pushed, awaiting re-review.

## Technical stack

Python · C/C++ · CUDA · PyTorch · Triton · Linux · Git

## Contact

GitHub: [@Lipenghee](https://github.com/Lipenghee)
