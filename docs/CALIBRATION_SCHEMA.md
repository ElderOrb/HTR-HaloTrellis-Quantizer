# HTR v0.3.0 Calibration Schema

**HTR v0.3.0** publishes our multi-scale, true-BF16 self-generation calibration schema for post-training trellis quantization of large Mixture-of-Experts (MoE) and hybrid-attention models.

All generator scripts, prompt templates, and verified receipts are published in [`calibration/v0.3.0/`](../calibration/v0.3.0/).

---

## 1. Design Principles & Hard Invariants

1. **100% True Unquantized BF16 Self-Generation (Zero Teacher Contamination):**
   Every self-generated calibration row must be produced by an unquantized `bfloat16` teacher (`quantization_config: null`). `run_bf16_selfgen.py` verifies the teacher checkpoint and embeds a `teacher_cert` record on every JSONL line; `build_v3_calib_and_eval_packs.py` refuses any record without a verified BF16 certificate.
2. **Multi-Scale Context Coverage (`2K` + `4K` + `8K`):**
   Quantizing long-context sparse/hybrid-attention models on `2048`-token windows alone under-calibrates long-range attention and indexer projections. The schema packs **2,883,584 total tokens** across three window lengths (`1,024 x 2048`, `128 x 4096`, `32 x 8192`) with **81,624 unique vocabulary tokens** (`77,585` unique tokens in the `2K` pack alone).
3. **Active Assistant Reasoning at Every Scale:**
   Every window length maintains a high `assistant_mask` fraction so Hessian / curvature statistics reflect actual model generation rather than prompt-only prefill:
   - **`2048`:** `52.21%` assistant tokens
   - **`4096`:** `44.80%` assistant tokens
   - **`8192`:** `44.19%` assistant tokens
4. **Strict Disjointness Across Scales and Eval Splits:**
   Long-context (`4K` / `8K`) BF16 streams are partitioned via `pack_stream_split()` into primary long-context rows and strictly disjoint tail `2K` rows (zero token reuse across scales). Held-out evaluation prompts (`eval_v3_visual_2k`, `eval_v3_factual_2k`, `eval_v3_long_8k`) are generated and packed separately with zero overlap against calibration packs.
5. **High Topic & Multilingual Diversity:**
   Wikipedia calibration is capped at `7.8%` of the `2K` pack (`80` rows) but spans **297 distinct `wikitext-2` train articles** (max `400` tokens per article slice, strictly disjoint from articles used in multi-doc `4K`/`8K` prompts), alongside restored Chinese (`zh`) and multilingual coverage.

---

## 2. BF16 Self-Generation Pipeline & Harvest Receipt

The reference harvest (`calibration/v0.3.0/bf16_selfgen_raw.receipt.json`) was generated from the unquantized `bfloat16` teacher (`558.4 GiB`, `vocab_size=201,216`, `quantization_config: null`):

| Metric | Value |
|---|---|
| Prompt manifest | `ernie55-htr-v3-bf16-prompts` (`seed=20261129`, SHA-256 `5d9ee758...`) |
| Total prompts | `768` (`744` calibration + `24` held-out eval) |
| Completed / Failed / Looped | `768` / `0` / `0` |
| Newly generated BF16 tokens | `1,089,266` |
| Harvest wall time | `2,697.1 s` (`44.95 min` on `8x H100`) |

### Self-Generation Prompt Buckets (`768` Prompts)

All `768` prompts are deterministically constructed by [`calibration/v0.3.0/build_v3_prompt_manifest.py`](../calibration/v0.3.0/build_v3_prompt_manifest.py):

| Bucket | Target Window | `max_tokens` | Count | Split | Prompt Len (min / med / max) | Prompt Focus |
|---|---:|---:|---:|---|---|---|
| `ernie_bf16_code_visual` (sub-A) | `2048` | `1792` | `200` | Calib | `95 / 138 / 375` | Systems/algorithms, Python/Rust/C++/TS, debugging, code synthesis |
| `ernie_bf16_code_visual` (sub-B) | `2048` | `1920` | `64` | Calib | `57 / 80 / 99` | Interactive HTML/SVG/Canvas/Three.js visual, simulation & game builds |
| `ernie_bf16_agent_kw` (sub-A) | `2048` | `1536` | `20` | Calib | `53 / 74 / 89` | Concise factual/abstention & precision QA |
| `ernie_bf16_agent_kw` (sub-B) | `2048` | `1792` | `220` | Calib | `70 / 104 / 216` | Multi-step agentic tool-use, planning, JSON/schema & constraint following |
| `ernie_bf16_agent_kw` (sub-C) | `2048` | `1920` | `40` | Calib | `62 / 95 / 203` | Knowledge-intensive reasoning & structured analysis |
| `ernie_bf16_zh` | `2048` | `1920` | `48` | Calib | `142 / 248 / 314` | Native Chinese reasoning, coding, technical & general prose |
| `ernie_bf16_4k_code_visual` | `4096` | `2560` | `52` | Calib | `1364 / 1745 / 1839` | Multi-file codebase refactoring, visual/UI architecture & long-form code |
| `ernie_bf16_4k_doc_qa` | `4096` | `2560` | `52` | Calib | `2057 / 2299 / 2530` | Multi-document synthesis, table/fact extraction & grounded QA |
| `ernie_bf16_8k_code_agent` | `8192` | `3840` | `24` | Calib | `4998 / 5347 / 5672` | Long-context repository debugging, multi-turn agentic traces & patches |
| `ernie_bf16_8k_doc_qa` | `8192` | `3840` | `24` | Calib | `3471 / 3784 / 4003` | Long-context multi-document retrieval, cross-referencing & synthesis |
| `eval_v3_visual_2k` | `2048` | `1920` | `8` | Held-out Eval | `74 / 80 / 88` | Disjoint visual/game/interactive coding eval |
| `eval_v3_factual_2k` | `2048` | `1536` | `8` | Held-out Eval | `49 / 62 / 76` | Disjoint factual recall & abstention eval |
| `eval_v3_long_8k` | `8192` | `3840` | `8` | Held-out Eval | `3508 / 5031 / 5641` | Disjoint `8K` long-context reasoning & synthesis eval |

---

## 3. Multi-Scale Window & Domain Breakdown (`2,883,584` Tokens)

### Summary by Window Length

| Pack | Shape (`rows x seqlen`) | Total Tokens | Share of Total | BF16 Self-Gen Rows | External / Curated Rows | `assistant_mask` Fraction |
|---|---:|---:|---:|---:|---:|---:|
| `calib_2048.pt` | `1,024 x 2,048` | `2,097,152` | `72.73%` | `480` (`46.9%`) | `544` (`53.1%`) | `52.21%` |
| `calib_4096.pt` | `128 x 4,096` | `524,288` | `18.18%` | `80` (`62.5%`) | `48` (`37.5%`) | `44.80%` |
| `calib_8192.pt` | `32 x 8,192` | `262,144` | `9.09%` | `32` (`100.0%`) | `0` (`0.0%`) | `44.19%` |
| **Total** | **`1,184` rows** | **`2,883,584`** | **`100.00%`** | **`592` (`54.5%` tok)** | **`592` (`45.5%` tok)** | — |

### `calib_2048.pt` Domain Breakdown (`1,024` Rows / `2,097,152` Tokens)

| Domain | Source Type | Rows | Tokens | Share of 2K |
|---|---|---:|---:|---:|
| `ernie_bf16_code_visual` | BF16 Self-Gen | `220` | `450,560` | `21.48%` |
| `ernie_bf16_agent_kw` | BF16 Self-Gen | `106` | `217,088` | `10.35%` |
| `ernie_bf16_zh` | BF16 Self-Gen | `40` | `81,920` | `3.91%` |
| `ernie_bf16_code_agent_longtail` | BF16 Self-Gen (8K disjoint tail) | `34` | `69,632` | `3.32%` |
| `ernie_bf16_doc_qa_longtail` | BF16 Self-Gen (4K disjoint tail) | `34` | `69,632` | `3.32%` |
| `ernie_bf16_code_visual_longtail` | BF16 Self-Gen (4K disjoint tail) | `24` | `49,152` | `2.34%` |
| `ernie_bf16_doc_qa8k_longtail` | BF16 Self-Gen (8K disjoint tail) | `22` | `45,056` | `2.15%` |
| `code_tools` | External / Curated | `112` | `229,376` | `10.94%` |
| `reasoning_stem` | External / Curated | `112` | `229,376` | `10.94%` |
| `agentic_hermes` | External / Curated | `80` | `163,840` | `7.81%` |
| `wiki_diverse_train` | External (`297` distinct `wikitext-2` articles) | `80` | `163,840` | `7.81%` |
| `zh` | External / Curated | `56` | `114,688` | `5.47%` |
| `executed_timezone_tool` | External (executed tool trajectories) | `48` | `98,304` | `4.69%` |
| `prose_chat` | External / Curated | `32` | `65,536` | `3.12%` |
| `multilingual` | External / Curated | `24` | `49,152` | `2.34%` |

### `calib_4096.pt` Domain Breakdown (`128` Rows / `524,288` Tokens)

| Domain | Source Type | Rows | Tokens | Share of 4K |
|---|---|---:|---:|---:|
| `ernie_bf16_4k_code_visual` | BF16 Self-Gen | `40` | `163,840` | `31.25%` |
| `ernie_bf16_4k_doc_qa` | BF16 Self-Gen | `40` | `163,840` | `31.25%` |
| `executed_timezone_tool` | External (executed tool trajectories) | `16` | `65,536` | `12.50%` |
| `agentic_hermes_4k` | External / Curated | `8` | `32,768` | `6.25%` |
| `code_4k` | External / Curated | `8` | `32,768` | `6.25%` |
| `reasoning_self_4k` | External / Curated | `8` | `32,768` | `6.25%` |
| `prose_zh_4k` | External / Curated | `8` | `32,768` | `6.25%` |

### `calib_8192.pt` Domain Breakdown (`32` Rows / `262,144` Tokens)

| Domain | Source Type | Rows | Tokens | Share of 8K |
|---|---|---:|---:|---:|
| `ernie_bf16_8k_code_agent` | BF16 Self-Gen | `16` | `131,072` | `50.00%` |
| `ernie_bf16_8k_doc_qa` | BF16 Self-Gen | `16` | `131,072` | `50.00%` |

---

## 4. Reproducing the Calibration Packs

```bash
# 1. Generate the deterministic 768-prompt manifest (seed=20261129)
python3 calibration/v0.3.0/build_v3_prompt_manifest.py   --tok-dir /path/to/bf16-model   --out v3_prompts_manifest.json

# 2. Harvest 100% true-BF16 teacher completions (verifies quantization_config is null)
python3 calibration/v0.3.0/run_bf16_selfgen.py   --manifest v3_prompts_manifest.json   --model-dir /path/to/bf16-model   --base-url http://127.0.0.1:8000/v1   --out bf16_selfgen_raw.jsonl

# 3. Assemble multi-scale 2K / 4K / 8K calibration + disjoint eval packs
python3 calibration/v0.3.0/build_v3_calib_and_eval_packs.py   --selfgen-jsonl bf16_selfgen_raw.jsonl   --tok-dir /path/to/bf16-model   --v1-calib-2k /path/to/pool_2k.pt   --v1-calib-4k /path/to/pool_4k.pt   --v2-calib-2k /path/to/tool_2k.pt   --v2-calib-4k /path/to/tool_4k.pt   --eval-multi /path/to/eval_multi.pt   --out-dir calib_v3/
```
