# HTR findings and evidence

HTR's results connect three questions: **how much fidelity fits in a bit budget, whether the packed artifact preserves that fidelity, and whether fewer weight bytes improve execution.** This page presents the findings; the [dense 9B case study](case-studies/dense-9b.md) contains the complete model-specific tables and conditions.

The current public model dataset is from MiMo-V2.6-Distill-Qwen-9B. Codec and packed-quality evaluations use 64×2048 held-out WikiText windows, with 131,008 scored tokens. Serving measurements use Radeon 8060S. The observations below retain their own measurement scopes rather than combining different tests into a single product score.

## 1. More fidelity per target bit

The codec screen compares the same target tensors against the same BF16 teacher. Embeddings and the output head are outside this target subset. HTR combines the rotated representation and block-LDLQ feedback with a trellis search over valid code sequences.

| Comparison | HTR target bpw | Control target bpw | HTR teacher KL | Control teacher KL | Lower KL | Fewer target bits |
|---|---:|---:|---:|---:|---:|---:|
| `htr:4` / `gptq:4` | 4.003299 | 4.250000 | 0.028893 | 0.065814 | 56.10% | 5.80% |
| `htr:3` / `gptq:3` | 3.003299 | 3.250000 | 0.082963 | 0.237551 | 65.08% | 7.59% |
| `htr:3` / `ldlq_scalar_rht:3` | 3.003299 | 3.003299 | 0.082963 | 0.138338 | 40.03% | 0.00% |

The same-budget comparison shows HTR improving teacher fidelity against a scalar control that already uses rotation and LDLQ feedback. It is a direct result for the tested trellis-based encoding pipeline at matched target bitrate.

**Metric:** teacher KL here is top-128-plus-rest coarsened divergence, a lower bound on full-vocabulary KL. Lower means closer to the teacher distribution. PPL and task accuracy are different measures; the [full control table](case-studies/dense-9b.md#codec-screen-e08) retains PPL and top-1 agreement, including controls with better PPL.

Source: [`codec-screen.json`](../evidence/codec-screen.json). Percentage reductions are calculated from the full-precision rows, not the rounded display values.

![All twelve quantized codec-screen observations, plotted by target bits per weight and coarsened teacher KL.](../media/codec-fidelity.png)

## 2. Low overhead beyond the nominal bit width

W1 stores a K-bit stream plus one FP16 scale per output row and packed input/output signs. For an `m × n` matrix:

```text
payload bytes = m*n*K/8 + 2*m + n/8 + m/8
effective bpw = K + 16/n + 1/m + 1/n
```

For a **4096×4096 matrix**, including those scales and signs:

| Width | W1 payload bytes | Effective bpw | BF16 bytes / W1 bytes |
|---|---:|---:|---:|
| K2 | 4,203,520 | 2.004395 | 7.98× |
| K3 | 6,300,672 | 3.004395 | 5.33× |
| K4 | 8,397,824 | 4.004395 | 4.00× |
| K5 | 10,494,976 | 5.004395 | 3.20× |

This is exact format accounting with rounded ratios, not a whole-model measurement. Checkpoint headers, retained-precision tensors, runtime layouts, KV cache, and workspaces are separate. The practical result is that large supported matrices stay close to their nominal bitrate. See the [wire specification](FORMAT.md) and [tensor-policy methodology](METHODOLOGY.md#7-tensor-policy-precision-where-it-matters).

## 3. Packed checkpoints track the encoder's reconstruction

The packed-artifact evaluation includes a separately encoded K4 output head. The K4 trunk + K4 head achieved **PPL 9.047606**, against **9.019484** for its same-process BF16 teacher; the fake-quantized reconstruction measured **9.048045**. Packed teacher KL was **0.030529**, compared with **0.030586** for the fake-quantized reconstruction.

This closes an important gap between a quantizer experiment and a stored artifact: the packed representation retains the measured model fidelity closely. The K3 candidate and the exact BF16 repeat controls are also included in the [complete packed table](case-studies/dense-9b.md#packed-checkpoint-fidelity-e10).

Source: [`packed-quality.json`](../evidence/packed-quality.json). These whole-model evaluation results are close, not bit-identical; the CPU serialization test separately checks exact reconstruction of its encoded matrix.

## 4. Fewer weight bytes can improve generation substantially

The historical Radeon 8060S test measured one sequence, no speculation, prefix cache off, and three repetitions per configuration. Generation used 16 input tokens and 256 forced output tokens. The separate prompt test used 2048 input tokens and one output token.

| Original label | Median wall-generation tok/s | Relative to BF16 | Median prompt-wall tok/s |
|---|---:|---:|---:|
| `mimo9b-bf16-final` | 13.545 | 1.00× | 1640.73 |
| `mimo9b-htr4-lmh4-final` | 42.486 | 3.14× | 1467.09 |
| `mimo9b-htr3-lmh4-final` | 50.791 | 3.75× | 1320.11 |

The generation benefit is a measured execution result, not an inference from file size. It also shows why HTR treats decode and prefill separately: the prompt-wall rates fell by **10.58%** and **19.54%** for these two configurations, respectively.

Both metrics include the complete in-process `generate` call: generation includes its short prompt, and prompt-wall includes its one-token completion. They are not pure device timers or HTTP throughput. The [case study](case-studies/dense-9b.md#radeon-8060s-serving-e10) retains every configuration and links every repetition; [`historical-serving.json`](../evidence/historical-serving.json) records the runtime and sampling settings.

![All six historical serving configurations, with generation and prompt-wall rates separated. Bars show medians and whiskers show observed min–max across three repetitions.](../media/serving-tradeoff.png)

## 5. An executable, inspectable reference

The source-preview CPU suite covers independent K2–K5 bitstream decoding, sign packing, Hadamard inversion, a self-contained circular-state Viterbi path, native-source inclusion, path portability, and a real encode → safetensors → reopen → decode round trip.

Run it with:

```bash
python -m unittest discover -s tests -v
```

The seven tests validate the reference/packaging boundary. Historical full-model measurements remain associated with their recorded runtime; native qualification of the distributable integration is tracked in [release status](RELEASE_STATUS.md).

## Using these findings

The strongest demonstrated fit is **compact weights plus improved generation in a bandwidth-sensitive local workload**, with better teacher fidelity per bit than the specific tested codec controls. Choose widths and retained-precision tensors using model-level evaluation, and measure prefill and generation separately on the intended runtime. Wider model coverage and task-specific evaluations extend this evidence; they are not assumed from it.

---

## HTR v0.3.0 Controlled 13-Arm MoE Ablation (`OLMoE-1B-7B`, K3)

Every precision upgrade introduced in **HTR v0.3.0** was evaluated on a controlled 3-layer (`L0`, `L1`, `L15`) K3 quantization testbed of `OLMoE-1B-7B` across **98,244 held-out tokens** (`wiki_test`, `gsm_eval`, `mbpp_eval`, `long_4k`), measuring exact BF16 teacher KL, assistant-only KL, mean K3 proxy error, and tail-expert MSE:

| Arm | Configuration | Mean K3 Proxy | Tail MSE | Combined KL | Asst KL | GSM8K KL | MBPP KL | Long-4K KL | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A0` | `v0.2.0` baseline (`softp`, QTIP seam, scale refit) | `0.00631` | `0.00556` | `0.01622` | `0.00548` | `0.01188` | `0.00881` | `0.01494` | Baseline |
| `A1` | `+ softp_sq_blend` (`floor_alpha=0.05`, `n0=256`) | **`0.00493`** (`-21.8%`) | **`0.00486`** (`-12.7%`) | `0.01607` (`-0.9%`) | **`0.00518`** (`-5.6%`) | `0.01173` | `0.00872` | **`0.01460`** (`-2.3%`) | **Keep** |
| `A2` | `+ MaCa` (trace-normalized multi-scale Hessian) | `0.00630` | `0.00556` | `0.01601` (`-1.3%`) | `0.00533` (`-2.8%`) | `0.01204` | `0.00846` (`-4.0%`) | `0.01485` | **Keep** |
| `A4` | `+ CurveTQ` (`intra_block_curv=True`) | `0.00630` | `0.00556` | **`0.01590`** (`-2.0%`) | `0.00526` (`-4.0%`) | `0.01151` (`-3.1%`) | `0.00872` | `0.01466` (`-1.9%`) | **Keep** |
| `A6_curv_maca_sq` | **Combined winner (`CurveTQ` + `MaCa` + `softp_sq_blend`)** | **`0.00495`** (`-21.4%`) | **`0.00487`** (`-12.5%`) | `0.01604` (`-1.1%`) | `0.00531` (`-3.2%`) | **`0.01102`** (`-7.2%`) | **`0.00844`** (`-4.2%`) | `0.01474` | **Locked v0.3.0** |
| `A3a` | `+ asst_alpha=0.5` | `0.00613` | `0.00539` | `0.01609` | `0.00533` | `0.01244` | `0.00883` | `0.01470` | Neutral (off) |
| `A3b` | `+ asst_alpha=1.0` | `0.00598` | `0.00524` | `0.01629` (`+0.4%`) | `0.00525` | `0.01162` | `0.00861` | `0.01494` | **Rejected** (hurt Wiki) |
| `A5a` | `+ QEP (alpha=0.25)` | `0.00630` | `0.00556` | `0.01619` | `0.00542` | `0.01227` | `0.00849` | `0.01490` | **Rejected** (marginal) |
| `A5b` | `+ GPTAQ (beta=0.25)` | `0.00633` | `0.00559` | `0.01614` | `0.00556` (`+1.3%`) | `0.01170` | `0.00879` | `0.01493` | **Rejected** (hurt asst KL & NLL) |
