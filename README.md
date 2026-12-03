![Halo Trellis: a copper path woven through a sculptural trellis halo. More model. Fewer weight bytes.](media/hero.png)

# HTR — Halo Trellis (`v0.3.1`)

**More model. Fewer bytes. Now on the NPU.**

**HTR v0.3.1 — Precision low-bit trellis quantization for AMD Strix Halo GPUs and XDNA2 NPUs.**

HTR combines Hessian-aware encoding, rotated trellis quantization, and hardware-oriented GPU kernels to preserve model fidelity while storing and moving fewer weight bytes. It brings the codec, encoder, packed format, and execution path together around the Radeon 8060S's shared-memory architecture.

The goal is practical: **more model in memory, less weight traffic per generated token, and precision where it matters.**

HTR was inspired by exlr8 and builds on work by the ExLlamaV3/EXL3, QTIP, QuIP/QuIP#, and GPTQ/LDLQ authors. We gratefully acknowledge that foundation; our [lineage and technical differences](docs/LINEAGE.md) explain how HTR specializes the codebook, checkpoint format, and execution path for Strix Halo.

[What's new in v0.3.1](#whats-new-in-v031) · [Calibration schema](docs/CALIBRATION_SCHEMA.md) · [Findings & evidence](docs/EVIDENCE.md) · [How it works](docs/METHODOLOGY.md) · [Get started](docs/USAGE.md) · [Format specification](docs/FORMAT.md) · [XDNA2 NPU (`SO4-3.00`)](docs/XDNA_SO4.md) · [Research & references](docs/REFERENCES.md)

## What's new in v0.3.1

**The XDNA tooling release.** HTR brings hardware-native **3.000 BPW `SO4-3.00`** quantization to AMD XDNA2 / AIE2P NPUs, alongside the existing GPU-oriented `HTR-W1` codec.

- **Quantize without a GPU:** `htr-quantize-xdna` combines a CPU encoder with an automatically compiled AVX-512 Viterbi / LDLQ C accelerator.
- **Pack once, serve prefill and decode:** A unified `weights_so4.bin` slab, hardware-native `vldb.4x32` lookup table, and explicit checkpoint metadata target the AIE2P execution path.
- **Go from weights to an API:** Export checkpoints for **[HTR-XDNA Server](https://github.com/HawgAuto/htr-xdna-server)**, the XRT-independent, zero-GPU text / multimodal / Decisions API server. Its NPU kernels and native runtime use **[HRX / Loom tooling](https://github.com/ROCm/hrx-system)**.
- **Start with ready-made models:** Published LFM3-1.7B, LFM3-Omni-2B, and d1-Omni-2B SO4 checkpoints are linked in the [XDNA format and usage guide](docs/XDNA_SO4.md).
- **Keep existing GPU checkpoints:** `SO4-3.00` is a separate companion format, not a change to `HTR-W1` or the `rdna24` decoders. The v0.3.0 encoder and calibration improvements remain available.

```bash
htr-quantize-xdna --model /path/to/model --out /path/to/model-HTR-SO4 \
  --calib /path/to/calibration.txt --export-unified
```

**This repository quantizes; the [companion server](https://github.com/HawgAuto/htr-xdna-server) serves.** Kernel generators, API routes, runtime scheduling, and server benchmarks belong there. See [release status](docs/RELEASE_STATUS.md) for the version boundaries.

## What's new in v0.3.0

`v0.3.0` is a major precision and tooling upgrade for large Mixture-of-Experts (MoE) and hybrid-attention quantization — pairing **five controlled-ablation encoder/solver upgrades**, **NVIDIA CUDA cooperative Viterbi** alongside RDNA 3.5, and our complete **Multi-Scale True-BF16 Self-Gen Calibration Schema** while keeping the **`HTR-W1` wire format and `rdna24` decoders 100% unchanged and backward-compatible**:

| Upgrade | Measured impact | How to use |
|---|---|---|
| **Multi-Scale True-BF16 Self-Gen Calibration Schema** ([`docs/CALIBRATION_SCHEMA.md`](docs/CALIBRATION_SCHEMA.md), [`calibration/v0.3.0/`](calibration/v0.3.0/)) | **`2,883,584` tokens** across `2K` (`1,024x2048`), `4K` (`128x4096`), and `8K` (`32x8192`) windows (`81,624` unique tokens), **`44-52%` active assistant tokens at every scale**, `768` deterministic self-gen prompts (`1,089,266` verified unquantized BF16 tokens via `teacher_cert`, `0` failed / `0` looped), and `297` distinct `wikitext-2` train articles | Run the published 3-step pipeline in [`calibration/v0.3.0/`](calibration/v0.3.0/) (`build_v3_prompt_manifest.py` -> `run_bf16_selfgen.py` -> `build_v3_calib_and_eval_packs.py`). |
| **CurveTQ intra-block curvature weighting** (`htr/encode.py`) | **-1.96% combined KL**, **-4.02% assistant KL**, **-3.07% GSM8K KL**, and **-1.89% long-4K KL** on controlled OLMoE-1B-7B K3 ablations (`98,244` tokens) at **zero wall-time overhead** (`1319s` vs `1330s`) | Pass `intra_block_curv=True` to `htr.encode.encode_group` / `encode_matrix` (orthogonal to seam & scale refit). |
| **`softp_sq_blend` MoE Hessians + EBSS audit** (`htr/moe_encode.py`) | Exact $p_e(x)^2$ output-variance weighting with adaptive linear-`softp` shrinkage floor (`N_eff` / `n0`) for rare experts: **-21.83% mean K3 proxy error**, **-12.66% tail-expert MSE**, **-5.60% assistant KL**, and **-2.27% long-4K KL** vs `v0.2.0` `softp` | Use `hess_mode="softp_sq_blend"` (`floor_alpha=0.05`, `n0=256`) and audit per-layer routing coverage via `ebss_coverage_report()`. |
| **MaCa multi-scale Hessian aggregation** (`htr/moe_encode.py`) | Trace-normalizes `2K` / `4K` / `8K` Hessians before blending (`w2, w4, w8`) so long-context sparse/DSA layers are never drowned out by 2K token counts: **-3.99% MBPP code KL**, **-2.54% WikiTest KL**, **-2.83% assistant KL** | Combine scale Hessians via `combine_multiscale_hessians()` (e.g. `weights=(0.50, 0.28, 0.22)`). |
| **Combined `v0.3.0` MoE recipe** (`CurveTQ` + `MaCa` + `softp_sq_blend`) | **-21.43% mean K3 proxy**, **-12.49% tail-expert MSE**, **-7.22% GSM8K math KL** (best across all 13 arms), **-4.19% MBPP code KL**, and **-3.21% assistant KL** at identical wire bytes | Locked default recipe for ERNIE-5.5 v3; validated via 13-arm controlled OLMoE ablation (see [Findings & evidence](docs/EVIDENCE.md)). |
| **NVIDIA CUDA cooperative Viterbi** (`htr/vit_v2.py`) | Extends `v0.2.0`'s wave-cooperative DP + single-launch GPU backtracking & tail-biting mask to **NVIDIA CUDA (`sm_80`/`sm_86`/`sm_89`/`sm_90`)** with **100% bit-identity** to `k_group` — enabling fast multi-GPU cloud encoding on `A40` / `H100` / `RTX 3090` | Automatic via `viterbi_auto()` on both ROCm (`gfx1151`) and CUDA GPUs. |
| **Chunked single-layer sensitivity screener** (`htr/k_screen.py`) | Memory-bounded single-layer BF16-swap $\Delta\text{KL}_L / \text{GiB}$ screener & greedy budget selector (`select_layers_for_budget()`) for principled selective `K3 -> K4` promotion | Import `htr.k_screen` to rank layers by KL gain per extra GiB. |
| **Expanded verification** | **`139` CPU regression tests** covering CurveTQ, `softp_sq_blend`, MaCa, EBSS coverage, `k_screen`, cooperative Viterbi dispatch, seam, scale refit, and cache/reader identity | `python -m unittest discover -s tests -v` |

> **Ablation discipline:** In our 13-arm controlled OLMoE ablation ([`docs/EVIDENCE.md`](docs/EVIDENCE.md)), we also tested QEP, GPTAQ, and aggressive assistant-token upweighting (`asst_alpha=1.0`). GPTAQ degraded assistant KL (`+1.34%`) and `delta_nll` (`+39%`) on sparse MoE, and `asst_alpha=1.0` hurt `wiki_test` (`+2.75%`), so they were intentionally left out of the default recipe.

### Flagship proof of concept: `ERNIE-5.5-Flash-Preview-HTR v3`

To prove `HTR v0.3.0` end-to-end at frontier MoE scale, we quantized the full **`558.4 GiB`** unquantized BF16 [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) (43 layers, 512 routed experts/layer, 6 MLA-DSA sparse attention layers, `201,216` vocab) down to **`101.87 GiB`** (**`5.48x`** compression, pure All-K3 routed experts + K5 trunk/`lm_head`, zero wire change) using the locked `HTR v0.3.0` recipe (`CurveTQ` + `MaCa` + `softp_sq_blend` + Multi-Scale `2K/4K/8K` BF16 Self-Gen Calibration) — published at **[`hstolte/ERNIE-5.5-Flash-Preview-HTR` (`v3`)](https://huggingface.co/hstolte/ERNIE-5.5-Flash-Preview-HTR/tree/v3)** (raw artifact: [`evidence/ernie55-v3-verified.json`](evidence/ernie55-v3-verified.json)):

| Exact BF16 Teacher Verification Suite | Tokens | `PPL (BF16 -> HTR v3)` | `delta_nll` | Exact KL | Top-1 Agreement |
|---|---:|---|---:|---:|---:|
| **Held-out `v3_2048` — Assistant generation** | `17,341` | `4.118 -> 4.206` *(pack)* | `+0.02124` | **`0.01430`** | **`94.97%`** *(96.24% factual)* |
| **Held-out `v3_8192` — 8K Assistant generation** | `23,884` | `3.202 -> 3.365` *(pack)* | `+0.04969` | **`0.02179`** | **`91.33%`** *(full 8K DSA)* |
| **Legacy `eval_2048`** (`reasoning`, `code`, `agentic`, `prose`, `zh`) | `131,008` | `11.124 -> 11.291` | `+0.01488` | **`0.16935`** | **`90.64%`** *(95.73% STEM)* |
| **Legacy `eval_4096`** (`code_4k`, `reasoning_4k`, `prose_zh_4k`, `agentic_4k`) | `32,760` | `26.688 -> 26.491` | **`-0.00743`** | `0.31560` | `86.33%` *(94.25% `code_4k`)* |
| **`wikitext2_2048`** *(only `7.8%` Wiki calib across `297` articles)* | `65,504` | `2.145 -> 2.401` | `+0.11266` | `0.17119` | `89.24%` |

- **Mean target K3 proxy error:** `0.00654` across all 42 MoE layers (`21,504` routed experts); **`lm_head` K5 proxy:** `0.00003` (`201,216 x 4,096`).
- **Beats prior generations cleanly:** Recovers `v2`'s `code_4k` regression (`0.05546 -> 0.05257`), delivers the highest `agentic_hermes` top-1 agreement (`83.98%`) and cleanest `agentic_4k` perplexity (`1658.7` vs `v1` `2054.7` / `v2` `2096.5`), and matches `v2`'s exact `2.401` WikiText PPL while slashing WikiText calibration from `25%` (`78` articles) down to `7.8%` (`297` articles).
- **Fits single-box AMD Strix Halo (128 GiB unified memory) at 1M context** with [`vLLM HTR`](https://github.com/HawgAuto/vllm-htr) alongside the bundled `5.14 GiB` 3-layer DSpark K2 speculative drafter.

### AMD XDNA2 NPU Codec (`HTR-SO4` / `SO4-3.00`)

HTR now also ships the **`SO4-3.00` (3.000 BPW)** sign-separated 4D trellis quantizer and AVX-512 Viterbi/LDLQ C accelerator for **AMD XDNA2 / AIE2P NPUs** (`htr/xdna_so4.py`, `htr/csrc/htr_xdna_viterbi.c`, [`docs/XDNA_SO4.md`](docs/XDNA_SO4.md)):

- **Hardware-native `vldb.4x32` LUT:** `L=11` (`2,048` states, `16 KiB` duplicated-bank LUT), `K_shift=8`, `V=4` with 4 explicit sign bits (`(8+4)/4 = 3.000 BPW`), both-side RHT-128, 16-col Block-LDLQ + CurveTQ + GPTAQ, and a single unified weight slab shared bit-identically by decode and prefill.
- **Zero-GPU CPU quantization:** Run `htr-quantize-xdna --model <hf_dir> --out <out_dir> --calib <corpus.txt> --export-unified` on CPU with automatic JIT compilation of `htr/csrc/htr_xdna_viterbi.c`.
- **NPU serving runtime & published checkpoints:** Served zero-GPU on Strix Halo NPU via **[`HawgAuto/htr-xdna-server`](https://github.com/HawgAuto/htr-xdna-server)** with pre-quantized checkpoints [`hstolte/LFM3-1.7B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-1.7B-HTR-SO4), [`hstolte/LFM3-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-Omni-2B-HTR-SO4), and [`hstolte/d1-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/d1-Omni-2B-HTR-SO4).

## What's new in v0.2.0

`v0.2.0` upgrades the encoder's quality, speed, MoE calibration, and cache/reader safety while keeping the **HTR-W1 wire format and `rdna24` decoders 100% unchanged and backward-compatible**:

| Improvement | Measured impact | How to use |
|---|---|---|
| **QTIP tail-biting seam (new CLI default)** | **−9.12%** matrix proxy error (200/200 MiMo-9B K3 matrices) and **−8.02% teacher KL** (`[-11.02%, -5.30%]`) at identical wire bytes *(old-seam control retained slightly lower corpus PPL; see [component status](docs/RELEASE_STATUS.md))* | Default in `htr.quantize`; pass `--seam htr` for legacy compatibility. Also opt-in via `--seam qtip` on `htr.encode_q38` and `htr.moe_encode`. |
| **Wave-cooperative Viterbi + GPU backtrack (`htr/vit_v2.py`)** | **100% bit-identical** to `k_group` with measured Radeon 8060S (`gfx1151`) full-encode wall speedups of **~1.20× (K3)**, **~1.48× (K4)**, and **~2.90× (K5)** (zero scratch spills, halved SGPRs, single-launch GPU backtracking & in-place tail-biting mask, trimmed pass-1 buffers) | Automatic on `gfx1151` via `viterbi_auto`; override anytime with `HTR_VITERBI_IMPL=group` or `impl=`. |
| **Opt-in fixed-path FP16 row-scale refit (`htr/scale_refit.py`)** | Refits FP16 row scales post-encode without altering codes or signs; default OFF on dense encodes (where dense QTIP+refit did not improve KL/PPL), beneficial on MoE experts | Pass `--scale-refit` (K2–K5) on `htr.quantize`, `htr.encode_q38`, or `htr.moe_encode` (recipe-safe cache/resume). |
| **Router-weighted MoE Hessians (`htr/moe_encode.py`)** | Streaming FP32 `softp` + `--scale-refit` reduced held-out routed-expert squared output error by **−11.23% (K4)** and **−11.29% (K5)** vs hard routing (30/32 experts improved on the Qwen3.8 L2 testbed) | Opt-in `--hessian-mode {hard,softp,shrink}` (default `hard`, `--shrink-n0 1024`). |
| **Cache provenance & reader-identity hardening** | Dense caches verify group seed/signs and SHA-256 weight/Hessian digests (**17.9 s** across 41.4 GiB on MiMo-9B); `htr.vllm_plugin` fails closed on non-`HTR-W1`/`rdna24` declarations; canonical layer-dir Hessian binding | Automatic on new dense caches; pass `--require-cache-inputs` to refuse unverified legacy caches. |
| **Expanded verification** | **131 CPU regression tests** (up from 7) covering codec, seam, scale refit, cooperative dispatch, cache identity, reader guards, and Q38/MoE adapters | `python -m unittest discover -s tests -v` |

See [component status](docs/RELEASE_STATUS.md) for the full v0.2.0 release notes and verified boundaries.

## What HTR brings

- **A useful low-bit range.** K2–K5 trellis streams support different size/fidelity budgets, with per-tensor policies and retained-precision tensors where needed.
- **Calibration-aware fidelity.** Randomized Hadamard transforms condition the weights; block-LDLQ feedback and tail-biting Viterbi search choose an encoding that accounts for the model's activation statistics.
- **Compact, explicit storage.** HTR-W1 stores K bits per weight plus row scales and packed signs. Circular streams avoid a separate initial-state record for every tile.
- **RDNA-oriented reconstruction.** The RDNA24 procedural codebook reconstructs values with integer multiply/add and byte-sum operations rather than a large per-weight codebook lookup.
- **Packed execution for small batches.** HIP kernels reconstruct weights as they consume them, keeping the low-bit representation on the generation path instead of maintaining a full BF16 weight expansion.
- **An inspectable toolchain.** CPU reference code, CUDA/HIP encoder sources, checkpoint tools, native kernel sources, format documentation, tests, and saved experimental data are all here.

![HTR pipeline: condition weights using calibration and Hadamard transforms, encode with block-LDLQ and Viterbi, then reconstruct for GEMV or GEMM.](media/method-map.png)

## Findings at a glance

The measurements below come from our published [dense 9B case study](docs/case-studies/dense-9b.md). They illustrate the design's benefits with explicit controls and workloads.

| Finding | Measured result | Why it matters |
|---|---|---|
| Better fidelity per bit in the codec screen | K4 HTR: **56.10% lower teacher KL** at **5.80% fewer target bits** than the tested GPTQ4-g128 control | Lower teacher divergence without buying it with a larger target representation |
| Higher fidelity at the same bit budget | K3 HTR: **40.03% lower teacher KL** than the rotated scalar LDLQ control, both at **3.003299 target bpw** | Improves on a rotation-and-feedback scalar baseline without more target bits |
| Fidelity survives packing | K4 trunk + K4 head: packed **PPL 9.047606**, compared with **9.019484** for the BF16 teacher and **9.048045** for the fake-quantized reconstruction | The real packed checkpoint closely tracks the encoder's reconstruction |
| Faster generation on Radeon 8060S | K4/K4-head and K3/K4-head achieved **3.14× / 3.75×** the BF16 wall-generation rate in the recorded single-sequence test | Fewer weight bytes translated into an end-to-end generation benefit on the target hardware |

Teacher KL measures distribution fidelity, not task accuracy; target bpw covers the quantized subset. The serving results are historical, use a 16-token prompt and 256 output tokens, and include prompt time. Prefill was slower in that test. [Full conditions, all controls, repetitions, and current verification scope](docs/EVIDENCE.md) are published alongside the results.

![Teacher fidelity versus target bitrate for all twelve quantized codec-screen rows. HTR is highlighted; the exact controls and values remain in the linked evidence.](media/codec-fidelity.png)

[Explore the chart and full measurements →](docs/EVIDENCE.md)

## Where HTR fits best

**Bandwidth-bound local generation.** When reading weights dominates a small-batch decode step, compact storage and fused reconstruction can reduce the work spent moving those weights.

**Memory-constrained model deployment.** Large matrices need only a small sign/scale overhead beyond their nominal K-bit streams. Tensor-level policy keeps sensitive or unsupported components in a suitable representation rather than forcing one precision everywhere.

**Quantization and runtime development.** The reference implementation and explicit wire format let you inspect an encoding, check reconstruction, measure the result, and build a consuming runtime against a defined contract.

## Get started

Use a Python environment with PyTorch, Safetensors, and Transformers installed for your platform. Keep your existing platform-specific ROCm/CUDA PyTorch build.

```bash
git clone https://github.com/HawgAuto/HTR.git
cd HTR
python -m pip install --no-build-isolation --no-deps .
python -m unittest discover -s tests -v
python -m htr.quantize --help
```

The CPU regression tests run without a GPU and include a real matrix encode → safetensors → reopen → decode round trip. [Usage](docs/USAGE.md) covers the matrix API, checkpoint encoding, calibration, output heads, and architecture-specific adapters.

**Current release: v0.3.1.** The repository includes experimental packed-linear/vLLM integration; a supported HTR loader is required for model serving. See [component status](docs/RELEASE_STATUS.md) for the verified paths and native-runtime work. Model weights and calibration datasets are not bundled.

## Explore the implementation

| Area | Entry points |
|---|---|
| W1 packing, codebook, transforms, reference decoding | [`htr/wire.py`](htr/wire.py) · [Format](docs/FORMAT.md) |
| XDNA2 NPU `SO4-3.00` codec, Viterbi C accelerator, slab packer | [`htr/xdna_so4.py`](htr/xdna_so4.py) · [`htr/csrc/htr_xdna_viterbi.c`](htr/csrc/htr_xdna_viterbi.c) · [XDNA SO4 Spec](docs/XDNA_SO4.md) |
| Hessian-aware grouping, encoding, and scale refit | [`htr/encode.py`](htr/encode.py) · [`htr/scale_refit.py`](htr/scale_refit.py) · [Methodology](docs/METHODOLOGY.md) |
| Reference and cooperative Viterbi search | [`htr/reference.py`](htr/reference.py) · [`htr/vit_v2.py`](htr/vit_v2.py) |
| Checkpoint conversion, heads, and MoE/Q38 adapters | [`htr/quantize.py`](htr/quantize.py) · [`htr/lmhead.py`](htr/lmhead.py) · [`htr/encode_q38.py`](htr/encode_q38.py) · [`htr/moe_encode.py`](htr/moe_encode.py) |
| Packed-linear execution and vLLM plugin | [`htr/ops.py`](htr/ops.py) · [`htr/csrc/`](htr/csrc/) · [`htr/vllm_plugin.py`](htr/vllm_plugin.py) |
| Research & references | [Published research & citations](docs/REFERENCES.md) · [Lineage](docs/LINEAGE.md) |
| Results and reproducible checks | [Findings](docs/EVIDENCE.md) · [Case study](docs/case-studies/dense-9b.md) · [`evidence/`](evidence/) · [`tests/`](tests/) |

## Research & references

HTR's codec, solver, and multi-scale MoE calibration pipeline draw directly from published quantization research — including **GPTQ** ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)), **QuIP / QuIP#** ([arXiv:2307.13304](https://arxiv.org/abs/2307.13304), [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)), **QTIP** ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235)), **CurveTQ** ([arXiv:2610.09212](https://arxiv.org/abs/2610.09212)), **MaCa** ([arXiv:2602.07465](https://arxiv.org/abs/2602.07465)), **MoEQuant** ([arXiv:2505.03804](https://arxiv.org/abs/2505.03804)), **Self-Calibration** ([arXiv:2410.17170](https://arxiv.org/abs/2410.17170)), and controlled ablations against **GPTAQ** ([arXiv:2504.02692](https://arxiv.org/abs/2504.02692)) and **QEP** ([arXiv:2504.09629](https://arxiv.org/abs/2504.09629)).

See **[`docs/REFERENCES.md`](docs/REFERENCES.md)** for the full paper-to-code mapping table and **[`docs/LINEAGE.md`](docs/LINEAGE.md)** for open-source lineage (`EXL3`, `exlr8`).

## Acknowledgments and license

See [Lineage and acknowledgments](docs/LINEAGE.md) for upstream credits and source-reuse disclosures, and [HTR versus EXL3](docs/LINEAGE.md#htr-and-exl3-what-actually-differs) for the codebook, format, and RDNA execution differences.

HTR code is [MIT licensed](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) and source-model licenses retain their own scope. [Artwork, chart sources, and typography](media/README.md).
