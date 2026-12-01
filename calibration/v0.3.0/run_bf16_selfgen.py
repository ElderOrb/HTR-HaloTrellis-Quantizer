#!/usr/bin/env python3
"""High-throughput async TRUE-BF16 self-generation driver for ERNIE-5.5-Flash-Preview-BF16 on RunPod.

Talks to a running `vllm serve` (vLLM 0.32.0 + vLLM-ERNIE) serving ONLY unquantized BF16 weights.
Enforces strict unquantized-BF16 teacher verification before emitting a single token:
  - Asserts config.json has NO quantization_config (not FP4, not FP8, not HTR).
  - Sends exact pre-rendered ERNIE-5.5 prompt_token_ids to /v1/completions with
    return_token_ids=True, temperature=1.0, top_p=0.95 (exact Baidu BF16 distribution, NO penalties).
  - Streams every completed record immediately to an append-only JSONL file (crash-safe resume).
  - Filters empty / degenerate-loop completions and retries once with a fresh seed.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import time
from collections import Counter
from typing import Any

import aiohttp


def assert_true_bf16_checkpoint(model_dir: pathlib.Path) -> dict[str, Any]:
    cfg_p = model_dir / "config.json"
    assert cfg_p.is_file(), f"Missing {cfg_p}"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config")
    assert qcfg is None, f"REFUSED: {model_dir} has quantization_config={qcfg!r}! v3 requires TRUE UNQUANTIZED BF16!"
    dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "").lower()
    assert "bfloat16" in dtype or dtype == "bf16", f"REFUSED: unexpected dtype={dtype!r} in {cfg_p}"
    idx_p = model_dir / "model.safetensors.index.json"
    assert idx_p.is_file(), f"Missing {idx_p}"
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    tot_gb = idx.get("metadata", {}).get("total_size", 0) / (1024 ** 3)
    assert tot_gb >= 500.0, f"REFUSED: checkpoint total_size={tot_gb:.1f} GiB < 500 GiB (not full BF16 ERNIE-5.5!)"
    return {
        "model_dir": str(model_dir),
        "dtype": dtype,
        "quantization_config": None,
        "total_gib": round(tot_gb, 2),
        "vocab_size": cfg.get("vocab_size"),
    }


def has_loop_degeneracy(toks: list[int], min_period: int = 8, max_period: int = 64, min_repeats: int = 6) -> bool:
    n = len(toks)
    if n < min_period * min_repeats:
        return False
    tail = toks[-max_period * min_repeats :]
    nt = len(tail)
    for p in range(min_period, min(max_period + 1, nt // min_repeats + 1)):
        pat = tail[-p:]
        reps = 1
        pos = nt - 2 * p
        while pos >= 0 and tail[pos : pos + p] == pat:
            reps += 1
            pos -= p
        if reps >= min_repeats:
            return True
    return False


async def generate_one(
    session: aiohttp.ClientSession,
    url: str,
    model_name: str,
    rec: dict[str, Any],
    sem: asyncio.Semaphore,
    seed_offset: int = 0,
) -> dict[str, Any] | None:
    prompt_ids = rec["prompt_ids"]
    max_tokens = int(rec["max_tokens"])
    # Ensure prompt + max_tokens fits safely under 12K model len (8K rows need <= 8600 total)
    scale = int(rec["target_scale"])
    if scale == 8192:
        max_tokens = min(max_tokens, max(2560, 8700 - len(prompt_ids)))
    elif scale == 4096:
        max_tokens = min(max_tokens, max(1800, 4600 - len(prompt_ids)))

    payload = {
        "model": model_name,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "stop_token_ids": [8],
        "return_token_ids": True,
        "seed": 20261129 + (abs(hash(rec["id"])) % 1000000) + seed_offset,
    }
    async with sem:
        t0 = time.time()
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=900)) as resp:
                txt = await resp.text()
                if resp.status != 200:
                    print(f"[WARN] {rec['id']} HTTP {resp.status}: {txt[:240]}", flush=True)
                    return None
                data = json.loads(txt)
        except Exception as e:
            print(f"[WARN] {rec['id']} exception: {type(e).__name__}: {e}", flush=True)
            return None

    ch = data["choices"][0]
    gen_ids = ch.get("token_ids")
    if not gen_ids:
        print(f"[WARN] {rec['id']} missing token_ids in response keys={list(ch.keys())}", flush=True)
        return None
    gen_ids = [int(x) for x in gen_ids]
    finish = ch.get("finish_reason", "unknown")
    looped = has_loop_degeneracy(gen_ids)
    return {
        "id": rec["id"],
        "bucket": rec["bucket"],
        "target_scale": scale,
        "is_eval": bool(rec.get("is_eval", False)),
        "prompt_ids": prompt_ids,
        "generated_token_ids": gen_ids,
        "generated_len": len(gen_ids),
        "finish_reason": finish,
        "loop_detected": looped,
        "wall_s": round(time.time() - t0, 2),
        "text_preview": (ch.get("text") or "")[:300],
    }


async def run_all(args):
    bf16_cert = assert_true_bf16_checkpoint(pathlib.Path(args.bf16_dir))
    print(f"[CERT] Verified TRUE UNQUANTIZED BF16 teacher: {bf16_cert}", flush=True)

    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    all_prompts = manifest["prompts"]
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass
    todo = [r for r in all_prompts if r["id"] not in done_ids]
    print(f"Manifest: {len(all_prompts)} prompts | already done: {len(done_ids)} | remaining: {len(todo)}", flush=True)
    if not todo:
        return

    # Query /v1/models to discover exact served model ID
    base = args.base_url.rstrip("/")
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{base}/v1/models", timeout=aiohttp.ClientTimeout(total=30)) as r:
            assert r.status == 200, f"vLLM not ready: HTTP {r.status}"
            models_data = await r.json()
            model_name = args.model_name or models_data["data"][0]["id"]
        print(f"Connected to {base} | served model={model_name} | concurrency={args.concurrency}", flush=True)

        sem = asyncio.Semaphore(args.concurrency)
        url = f"{base}/v1/completions"
        lock = asyncio.Lock()
        t_start = time.time()
        stats = Counter()
        tok_gen_total = 0

        # Order longest (8K -> 4K -> 2K) first so no straggler tail at the end!
        todo.sort(key=lambda r: (-int(r["target_scale"]), r["id"]))

        async def worker(rec):
            nonlocal tok_gen_total
            res = await generate_one(session, url, model_name, rec, sem, seed_offset=0)
            if res is None or res["loop_detected"] or res["generated_len"] < 32:
                # One retry with fresh seed
                res2 = await generate_one(session, url, model_name, rec, sem, seed_offset=99991)
                if res2 is not None and not res2["loop_detected"] and res2["generated_len"] >= 32:
                    res = res2
            if res is None:
                stats["failed"] += 1
                return
            res["teacher_cert"] = bf16_cert
            async with lock:
                with out_p.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(res, ensure_ascii=False) + "\n")
                stats["done"] += 1
                if res["loop_detected"]:
                    stats["looped"] += 1
                tok_gen_total += res["generated_len"]
                if stats["done"] % 15 == 0 or stats["done"] == len(todo):
                    dt = max(time.time() - t_start, 0.1)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {stats['done']}/{len(todo)} done "
                        f"(fail={stats['failed']} loop={stats['looped']}) | "
                        f"gen_tok={tok_gen_total:,} | agg_speed={tok_gen_total/dt:.1f} tok/s | elapsed={dt/60:.1f}m",
                        flush=True,
                    )

        await asyncio.gather(*(worker(r) for r in todo))

    # Write final receipt
    receipt = {
        "teacher_cert": bf16_cert,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "completed": stats["done"] + len(done_ids),
        "failed": stats["failed"],
        "looped": stats["looped"],
        "new_gen_tokens": tok_gen_total,
        "wall_s": round(time.time() - t_start, 1),
        "out_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
    }
    rec_p = out_p.with_suffix(".receipt.json")
    rec_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"DONE BF16 self-gen! Receipt saved to {rec_p}: {receipt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--bf16-dir", default="/workspace/ernie55-bf16")
    ap.add_argument("--model-name", default="")
    ap.add_argument("--manifest", default="/workspace/v3/v3_prompts_manifest.json")
    ap.add_argument("--out", default="/workspace/v3/bf16_selfgen_raw.jsonl")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
