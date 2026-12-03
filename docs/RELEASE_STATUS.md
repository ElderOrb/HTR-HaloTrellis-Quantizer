# HTR component status

## v0.3.1 (Current): XDNA2 tooling

- **NPU companion codec:** `SO4-3.00` is a sign-separated 4D trellis representation targeting AMD XDNA2 / AIE2P at 3.000 BPW for the packed weight slab. Auxiliary tensors and metadata are additional storage.
- **CPU quantization CLI:** `htr-quantize-xdna` (`htr/xdna_so4.py`) with the JIT-compiled C Viterbi / LDLQ accelerator (`htr/csrc/htr_xdna_viterbi.c`).
- **Export tooling:** Unified decode/prefill slabs, `vldb.4x32` LUT construction, checkpoint metadata, and optional multimodal weight export. See [format and usage](XDNA_SO4.md).
- **Companion runtime:** [HTR-XDNA Server](https://github.com/HawgAuto/htr-xdna-server) owns NPU kernels and serving. Its XRT-independent execution path uses [HRX / Loom](https://github.com/ROCm/hrx-system) tooling and the native AMD runtime; it still requires the Linux `amdxdna` driver.
- **Compatibility:** Additive tooling release. No changes to the existing `HTR-W1` format, `rdna24` decoders, or v0.3.0 calibration artifacts. SO4 checkpoints require the companion SO4 loader; they are not W1 checkpoints.
- **Regression verification:** CPU-only `python -m unittest discover -s tests -v`: **142 tests run, 141 passed, 1 skipped**. All three `tests/test_xdna_so4.py` checks passed: LUT layout, C/NumPy Viterbi parity, and encode/pack/decode round trip. Server performance numbers are recorded by the companion project, not remeasured by this quantizer release.

## v0.3.0

- **Wire & Decoder Compatibility:** `HTR-W1` format and `rdna24` kernels are **100% unchanged and backward-compatible** with `v0.2.0` and `vllm-htr`.
- **Multi-Scale BF16 Self-Gen Calibration Schema:** Full specification ([`docs/CALIBRATION_SCHEMA.md`](CALIBRATION_SCHEMA.md)) and reproducible 3-stage pipeline + verified receipts ([`calibration/v0.3.0/`](../calibration/v0.3.0/)) covering `2,883,584` tokens across `2K`/`4K`/`8K` windows (`768` prompts, `1,089,266` verified unquantized BF16 generated tokens, `44-52%` assistant fraction at every scale).
- **Precision Upgrades (13-Arm Controlled OLMoE Ablation Verified):**
  - `CurveTQ` intra-block curvature weighting (`intra_block_curv=True` in `htr/encode.py`): `-1.96%` combined KL, `-4.02%` assistant KL at zero overhead.
  - `softp_sq_blend` adaptive quadratic MoE Hessians + `ebss_coverage_report()` (`htr/moe_encode.py`): `-21.83%` mean K3 proxy, `-12.66%` tail-expert MSE, `-5.60%` assistant KL.
  - `MaCa` trace-normalized multi-scale Hessian aggregation (`combine_multiscale_hessians()`): `-3.99%` MBPP KL, `-2.54%` Wiki KL.
  - Combined `v0.3.0` recipe (`A6_curv_maca_sq`): `-21.43%` K3 proxy, `-7.22%` GSM8K KL, `-4.19%` MBPP KL, `-3.21%` assistant KL.
- **Tooling & Verification:** NVIDIA CUDA cooperative Viterbi (`htr/vit_v2.py`), chunked single-layer sensitivity screener (`htr/k_screen.py`), and **`139` passing CPU regression tests**.

## v0.2.0: QTIP seam default, opt-in scale refit, cooperative Viterbi acceleration, and cache/reader hardening

Highlights since `v0.1.0-rc.1`:

- **QTIP tail-biting seam (`--seam {htr,qtip}`):** Default for new `htr.quantize` CLI encodes (measured MiMo-9B K3 proxy −9.12%, teacher KL −8.02%); explicit `--seam htr` preserves legacy encode/cache compatibility (required with `--viterbi v1`). Opt-in `--seam` is also exposed in `htr.encode_q38` and `htr.moe_encode` (default `htr`).
- **Opt-in fixed-path FP16 row-scale refit (`--scale-refit`):** Available across `htr.quantize`, `htr.encode_q38`, and `htr.moe_encode` (default OFF, K2–K5, codes/signs preserved, recipe-safe resume).
- **Wave-cooperative Viterbi acceleration (`htr/vit_v2.py`):** Automatic gfx1151 cooperative dispatch (`_AUTO_ROUTES`) plus compile-time specialized `k_group_coop_spec` kernels (zero scratch spills), single-launch GPU backtracking and in-place tail-biting mask, and trimmed pass-1 backpointer allocation — 100% bit-identical to shipped `k_group` with measured full-encode speedups (~1.20× K3, ~1.48× K4, ~2.90× K5).
- **Item 5 router-weighted MoE Hessians (`htr/moe_encode.py`):** Opt-in `--hessian-mode {hard,softp,shrink}` (default `hard`) implementing streaming FP32 soft-p and low-n shrinkage Hessians.
- **Cache & reader safety:** Group cache seed/sign + weight/Hessian SHA-256 verification (`--require-cache-inputs` for strict refusal of legacy caches) in `htr.quantize`; canonical layer-dir Hessian binding; fail-closed `HTR-W1`/`rdna24` wire & generator identity guards in `htr.vllm_plugin`.
- **Verification:** 131/131 CPU regression tests pass in the pinned ROCm image alongside native gfx1151 hardware parity and timing verification.

## v0.1.0rc1: codec and encoder source preview

The release packages HTR's W1 codec, reference encoder, accelerated encoder sources, checkpoint tools, and experimental packed-linear integration. The [source manifest](../provenance/source-snapshot.json) records imported and packaged file hashes; the [prerelease](https://github.com/HawgAuto/HTR/releases/tag/v0.1.0-rc.1) provides an installable source wheel and checksum.

| Component | Included | Verified boundary |
|---|---|---|
| W1 packing, signs, transforms, reference decoder | Python source and wire specification | CPU tests with an independent K2–K5 bitstream oracle |
| Reference Viterbi and matrix encoder | Self-contained PyTorch implementation | Circular-state checks and real encode → safetensors → reopen → exact decoded reconstruction |
| Python package and CLI entry points | Installable wheel, module commands, vLLM plugin registration | Isolated installation and CLI help checks; anonymous clone/download verification |
| Accelerated encoders and packed-linear kernels | CUDA/HIP encoder source, HIP inference source | Source included; native execution of this distributable snapshot has a separate qualification boundary |
| Model conversion and architecture adapters | Dense/head tools and specialized dense/expert adapters | Interfaces and intermediate artifacts documented in [usage](USAGE.md) and [adapters](ADAPTERS.md) |
| Experimental vLLM integration | Plugin and consuming-source snapshot | Complete model/runtime qualification remains separate from the CPU package tests |

The seven CPU tests exercise the shipped reference and packaging. [Saved model experiments](EVIDENCE.md) provide fidelity and performance evidence for their recorded artifacts/runtimes, rather than a fresh benchmark of the source wheel.

## Native runtime checklist

An end-to-end deployment needs:

1. A complete checkpoint with explicit widths, retained-precision tensors, layout identity, and index coverage.
2. Matching loader, native kernels, model adapters, and a pinned compatible runtime build.
3. Native checks of the published checkpoint layout through the actual launch path.
4. Memory accounting that separates weights, auxiliary tensors, KV cache, and runtime workspace.
5. Fidelity/task checks and separate prefill, generation, and full-request measurements under stated conditions.

Model weights, calibration datasets, and deployment images are independently versioned artifacts. Their release-specific inventory and launch instructions belong with those artifacts; this repository documents the reusable HTR implementation.

## Source packaging and documentation

Packaging added the in-package reference Viterbi, explicit input paths, setuptools metadata, and CPU tests while preserving the imported encoder numerics. The documentation refresh reorganizes the findings and moves model-specific tables into a case study. Encoder source, raw evidence, original tests, source provenance, acknowledgments, and license notices remain unchanged by that editorial pass.
