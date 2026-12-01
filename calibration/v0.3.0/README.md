# HTR v0.3.0 Calibration Schema Artifacts

This directory contains the exact reproducible calibration schema, self-generation prompt builder, BF16 teacher harvest runner, multi-scale pack assembler, and verified receipts introduced in **HTR v0.3.0**.

See [docs/CALIBRATION_SCHEMA.md](../../docs/CALIBRATION_SCHEMA.md) for the full specification, design invariants, and window/domain breakdown.

## Files

| File | Purpose |
|---|---|
| `build_v3_prompt_manifest.py` | Deterministic prompt manifest generator (`768` prompts across `13` buckets: `744` calibration + `24` held-out eval; `seed=20261129`). Contains all self-generation prompt templates and topic generators. |
| `run_bf16_selfgen.py` | OpenAI-compatible BF16 teacher harvest client with mandatory `teacher_cert` verification (`quantization_config: null`), streaming loop detection, and SHA-256 receipt emission. |
| `build_v3_calib_and_eval_packs.py` | Multi-scale (`2048` / `4096` / `8192`) calibration and held-out eval pack assembler enforcing strict disjointness between scales and eval splits. |
| `bf16_selfgen_raw.receipt.json` | Verified BF16 harvest receipt (`768/768` completed, `0` failed, `0` looped, `1,089,266` generated tokens). |
| `CALIB-V3-REPORT.json` | Verified multi-scale pack report (`2,883,584` total tokens, `81,624` unique tokens, per-scale `assistant_mask` fractions, domain counts, and pack SHA-256 checksums). |
