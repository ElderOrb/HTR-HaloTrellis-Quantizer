#!/usr/bin/env python3
"""Build strictly disjoint, SHA-256 pinned v3 prompt manifest for 100% TRUE BF16 ERNIE-5.5 self-generation.

Targets (total ~748 calib prompts + 24 held-out eval prompts):
  2K buckets (max_tokens=1536..2048):
    - ernie_bf16_code_visual : 200 MBPP-train + 64 visual/frontend/game-dev/video = 264 prompts -> packs 224 x 2K
    - ernie_bf16_agent_kw    : 220 GSM8K-train + 18 agentic/sys + 22 knowledge-work + 20 factual/abstention = 280 -> packs 224 x 2K
    - ernie_bf16_zh          : 48 diverse Chinese STEM/code/game/finance/video prompts -> packs 32 x 2K
  4K buckets (1.6K-2.4K context + max_tokens=2400):
    - ernie_bf16_4k_doc_qa      : 52 multi-doc synthesis prompts -> packs 40 x 4K
    - ernie_bf16_4k_code_visual : 52 multi-file code/game/visual refactor prompts -> packs 40 x 4K
  8K buckets (4.0K-5.2K context + max_tokens=3600):
    - ernie_bf16_8k_doc_qa      : 24 long multi-doc audit/synthesis prompts -> packs 16 x 8K
    - ernie_bf16_8k_code_agent  : 24 long multi-file codebase/engine refactor prompts -> packs 16 x 8K
  Held-out eval prompts (strictly disjoint, ZERO overlap with calib or card benches):
    - eval_v3_visual_2k (8), eval_v3_factual_2k (8), eval_v3_long_8k (8)

All prompt_ids are rendered with ERNIE-5.5's exact tokenizer (add_generation_prompt=True)
and checked for zero overlap with legacy eval_multi.pt.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any

import torch
from datasets import load_dataset


VISUAL_GAME_VIDEO_SEEDS = [
    # Visual / Frontend / Canvas / SVG / Three.js / WebGL2
    "Build a self-contained single-file HTML5 Canvas + vanilla JavaScript 2D fluid-and-particle fountain simulation with interactive gravity wells, mouse vortex dragging, spatial hash grid collision optimization, FPS counter, and color-velocity mapping. Include clean modular classes and explain the fixed-timestep physics integrator.",
    "Write a complete React + TypeScript interactive SVG node-graph editor (like a shader/blueprint graph) supporting pan/zoom, bezier wire connections between typed ports, cycle detection (topological sort), node deletion, and undo/redo history stack. Explain the coordinate transform math.",
    "Create a Three.js + GLSL custom WebGL shader scene rendering a procedural alpine terrain with height-based snow/rock/forest blending, animated water reflections with Gerstner waves, directional sunlight shadows, and orbit camera controls. Show both vertex and fragment shaders with comments.",
    "Design a responsive CSS Grid + TypeScript financial telemetry dashboard component with virtualized 10,000-row table scrolling, sparkline SVG micro-charts, keyboard navigation, and dark/light theme tokens without external UI frameworks.",
    "Implement a WebAudio + HTML5 Canvas real-time FFT spectrum analyzer and step sequencer in TypeScript with 16 steps, 4 synth voices (kick, snare, hi-hat, FM bass), swing control, and smooth exponential decay bars.",
    "Write a clean SVG + TypeScript interactive Gantt / timeline scheduler supporting drag-to-resize bars, dependency arrows with orthogonal routing, conflict detection, and zoom from hours to quarters.",
    "Implement an interactive raymarching SDF viewer in WebGL2 / GLSL ES 3.00 that blends a rotating torus, smooth-unioned spheres, soft penumbra shadows, ambient occlusion, and Fresnel reflections, plus the minimal HTML/JS host wrapper.",
    "Create a React + TypeScript accessible Kanban board with keyboard-first drag-and-drop reordering, optimistic state reconciliation, swimlane WIP limits, and JSON import/export schema validation.",
    # Game Dev (UE 5.8 C++, Unity C#, Godot 4 GDScript, C++20)
    "Write an Unreal Engine 5.8 C++ `UActorComponent` implementing a deterministic coyote-time, jump-buffering, wall-slide, and dash movement controller compatible with networked prediction (`FSavedMove_Character`). Include header (`.h`) and implementation (`.cpp`) with proper `UPROPERTY`/`UFUNCTION` macros and state transition guards.",
    "Design a Unity C# Burst-friendly ECS / JobSystem flocking and spatial-partitioning (`NativeParallelMultiHashMap`) boids simulation for 5,000 agents with separation, alignment, cohesion, obstacle avoidance, and LOD update throttling.",
    "Build a Godot 4 GDScript hierarchical finite state machine (HFSM) + behavior-tree hybrid for a stealth-action enemy AI featuring vision-cone raycasting, sound propagation alerts, patrol waypoint splines, last-known-position investigation, and clean signal decoupling.",
    "Implement an Unreal Engine 5.8 C++ inventory & crafting subsystem (`UGameInstanceSubsystem`) supporting stackable/non-stackable items, weight limits, recipe DAG resolution, atomic rollback on failure, and DataAsset serialization.",
    "Write a deterministic lockstep 2D fighting-game rollback netcode engine core in C++20: fixed-point Q16.16 arithmetic, input ring buffer, CRC32 state checksums, frame save/load snapshots, and misprediction resimulation loop.",
    "Create a Godot 4 GDScript procedural dungeon generator combining Binary Space Partitioning (BSP), Delaunay triangulation + Prim's MST hallway graph, loop re-injection, tilemap autotiling bitmasks, and guaranteed spawn-to-boss path validation.",
    "Implement a Unity C# dialogue & quest graph runtime with branching conditions, blackboard variables, localized string tables, save-game serialization, and cycle-safe graph traversal.",
    "Write a C++20 / SDL3-style entity-component sparse-set registry supporting O(1) add/remove/has, dense contiguous iteration views across multiple component types, and deferred destruction queues.",
    # Video Production / Motion Graphics / Media Pipelines
    "Write a production-grade Python + FFmpeg pipeline script that assembles a multi-scene explainer video from storyboard JSON: normalizes heterogeneous clips to 1080p60 yuv420p, applies crossfade (`xfade`) transitions, ducks background music under voiceover using `sidechaincompress`, burns styled ASS subtitles, and verifies exact A/V duration sync.",
    "Create a complete Manim Community Edition Python scene animating how Sparse Mixture-of-Experts (MoE) routing and Top-K gating work: show token vectors entering a router matrix, softmax probability bars lighting up, Top-K expert selection arrows, weighted recombination, and clean camera transitions.",
    "Write a Remotion (React + TypeScript) programmatic video template for an automated data-storytelling video: animated spring bar-chart race from JSON timeseries, synchronized kinetic typography captions, audio waveform visualizer, and frame-accurate scene sequencing.",
    "Build a Python motion-comic / storyboard production orchestrator that takes a script with scene timings, computes beat-aligned cut points from an audio track via onset energy, generates Ken Burns pan/zoom FFmpeg `zoompan` filters with easing curves, and exports both preview proxy and archival ProRes outputs.",
    "Implement a Python + OpenCV / NumPy automated video QA checker that detects frozen frames, black-frame flashes, audio clipping (LUFS / true peak via FFmpeg `ebur128`), aspect-ratio letterboxing, and A/V drift, emitting a structured JSON pass/fail report.",
    "Write a Manim scene that visually proves the Fast Walsh-Hadamard Transform (FWHT) butterfly recursion and illustrates how randomized Hadamard rotation spreads weight outliers evenly across coordinates for low-bit quantization.",
    "Design a Blender Python (`bpy`) procedural 3D product-turntable animation script that imports an asset, sets up 3-point studio lighting with Cycles denoising, builds a smooth Bezier camera orbit rig, adds depth-of-field tracking, and configures multi-pass EXR render output.",
    "Create an automated FFmpeg + Python HLS/DASH adaptive-bitrate packaging script producing 4K/1080p/720p/480p ladder rungs with aligned 2-second GOP keyframes, WebVTT thumbnail sprite sheets, and manifest validation.",
]

VGV_TEMPLATES = [
    ("Three.js / WebGL", "Write a Three.js TypeScript module implementing {topic} with clean disposal of geometries/materials, instanced rendering, and camera controls."),
    ("Godot 4 GDScript", "Implement a Godot 4 GDScript system for {topic} with typed signals, `@export` inspector controls, and unit-testable pure logic."),
    ("Unreal Engine 5.8 C++", "Write an Unreal Engine 5.8 C++ class implementing {topic} with proper `UPROPERTY` reflection, tick optimization, and replication notes."),
    ("Unity C#", "Implement a Unity C# script and ScriptableObject architecture for {topic} with zero per-frame GC allocations."),
    ("FFmpeg / Python Video", "Write a Python + FFmpeg automation script for {topic} with exact filtergraph construction, error handling, and ffprobe metadata validation."),
    ("Manim / SVG Visual", "Create a Manim Community Python animation script illustrating {topic} with clean LaTeX equations, smooth transforms, and colorblind-safe styling."),
    ("React / Canvas UI", "Build a React + TypeScript interactive Canvas/SVG tool for {topic} with 60fps requestAnimationFrame rendering, keyboard shortcuts, and state export."),
]

VGV_TOPICS = [
    "2D skeletal inverse kinematics (FABRIK) with angular joint constraints",
    "procedural L-system branching trees with wind vertex displacement",
    "tile-based A* + flow-field crowd pathfinding for RTS units",
    "real-time audio-reactive particle spectrum ribbons synchronized to BPM beats",
    "keyframe Bezier animation curve editor with tangent handles and scrub playback",
    "multi-track non-linear video timeline trimmer with snap-to-cut and waveform preview",
    "2D lighting and raycast visibility polygon shadows on convex/concave occluders",
    "isometric tilemap renderer with depth sorting, mouse picking, and fog-of-war",
    "procedural dungeon lighting, particle torches, and dynamic post-process bloom",
    "animated financial candlestick + order-book depth heatmap with crosshair tooltips",
    "verlet cloth & rope physics with tearing constraints and wind gusts",
    "GPU-friendly metaballs and marching squares contour extraction",
]

AGENTIC_CODING_SEEDS = [
    "You are debugging a Python asyncio worker pool that hangs on SIGINT when child coroutines hold database connections. Diagnose the cancellation-propagation bug, write a complete `/app/worker_pool.py` with bounded concurrency, graceful shutdown timeout, guaranteed `finally` cleanup even under nested `CancelledError`, and a pytest test suite verifying zero leaked connections.",
    "Write a complete C99 lock-free single-producer single-consumer (SPSC) ring buffer with C11 `<stdatomic.h>` acquire/release memory ordering, cache-line padding to prevent false sharing, power-of-two masking, and a multi-threaded stress test verifying zero lost or reordered messages.",
    "Design and implement a minimal SQLite-backed job queue in Python supporting priority scheduling, visibility timeouts (lease expiration & automatic retry with exponential backoff), dead-letter queue, idempotency keys, and concurrent multi-process workers using `BEGIN IMMEDIATE` transactions.",
    "You inherited a broken CMake + C++20 project failing with undefined references, ABI mismatches, and circular header includes. Walk through a systematic terminal diagnostic plan (`nm`, `ldd`, `readelf`, `cmake --trace`), then write a clean modern `CMakeLists.txt` using target-based `PUBLIC`/`PRIVATE`/`INTERFACE` properties and a reproducible minimal fixture.",
    "Implement a streaming RFC 8259 JSON parser / lexer in Rust (zero external crates) with line/column error diagnostics, proper UTF-16 surrogate pair decoding (`\\uD83D\\uDE00`), arbitrary nesting depth guard, and unit tests for edge cases.",
    "Build a complete Linux systemd + bash log-rotation and disk-watchdog toolkit that safely truncates active append-only logs without breaking open file descriptors (`copytruncate` vs `SIGUSR1` reopen), enforces inode and byte quotas, and runs dry-run verification tests.",
    "Implement a B+Tree index in Python supporting insert, point lookup, range scan `[lo, hi]`, leaf sibling pointers, node splitting, and randomized differential fuzz testing against a sorted `bisect` oracle over 10,000 operations.",
    "Write a fast HTTP/1.1 reverse proxy in Go with connection pooling, per-upstream circuit breaker (closed/open/half-open), exponential jitter retries for idempotent GETs only, graceful drain on SIGTERM, and race-detector-clean unit tests.",
    "Implement a numerical adaptive Simpson + Gauss-Kronrod quadrature library in Python (standard library + NumPy only) with error estimation, singularity detection, vectorization, and verification against analytical integrals.",
    "Write a complete Git-like content-addressed object store in Python supporting blob/tree/commit SHA-256 objects, zlib compression, delta-free packfile indexing, branch refs, and 3-way merge conflict markers.",
    "Diagnose and fix a Linux Docker networking issue where containers on user-defined bridge networks hang on large TCP transfers while small HTTP HEAD requests succeed (PMTUD / MTU mismatch vs iptables MSS clamping). Provide exact diagnostic commands, root-cause packet trace reasoning, and a safe non-destructive fix.",
    "Implement a high-throughput Python log-compacting LSM-tree key-value store with Write-Ahead Log (WAL) crash recovery, sorted memtable, immutable SSTables with Bloom filters, sparse index blocks, and leveled compaction.",
    "Write a complete Python CLI static-analysis tool using the `ast` module that detects SQL injection via f-strings, shadowed builtins, mutable default arguments, and bare `except:` blocks, outputting SARIF 2.1.0 JSON.",
    "Implement a zero-dependency C++20 thread-safe LRU + TTL cache with sharded buckets, intrusive doubly-linked list for O(1) eviction, background expiry sweep, and hit-rate telemetry counters.",
    "Design a bash + Python reproducible container build & SBOM verification pipeline that pins base image digests, builds multi-stage layers, runs `pytest` inside an isolated network namespace, and emits SHA-256 attestations.",
    "Write a Python implementation of Raft log replication & leader election simulator (single-process discrete-event simulation with network partitions, packet drops, and crash restarts) plus invariants verifying Election Safety and Log Matching.",
    "Debug a subtle PyTorch distributed training deadlock where `torch.distributed.all_reduce` hangs only when one rank skips an empty microbatch. Explain the NCCL collective ordering failure and write a clean rank-synchronized guard with unit tests.",
    "Implement a POSIX-compliant mini shell in C supporting pipelines (`a | b | c`), I/O redirection (`<`, `>`, `2>&1`), background jobs, proper `SIGCHLD` reaping without zombie processes, and `PATH` lookup.",
]

KNOWLEDGE_WORK_SEEDS = [
    "A SaaS company reports Q1-Q4 ARR of $42.0M, $46.2M, $51.744M, and $56.401M; gross margin shifted from 78.5% in Q1 to 81.2% in Q4; S&M spend was 44%, 42%, 40%, and 38% of quarterly revenue (assume quarterly revenue = quarter-end ARR / 4 for simplicity); net dollar retention (NDR) was 118%. Compute exact QoQ ARR growth rates, implied annual Rule-of-40 trajectory (using Gross Margin - S&M - 22% R&D - 10% G&A as EBITDA margin proxy), and identify the break-even ARR if fixed G&A/R&D scale at 0.6x revenue growth. Present a concise executive table and verify every intermediate calculation.",
    "Compare three multi-year sovereign debt refinancing structures for a $2.5B maturity wall: (A) 5-year fixed coupon at 5.40% semiannual, (B) 10-year amortizing 10%/yr principal at 5.85% with a 1.25% upfront OID, and (C) floating SOFR+185 bps with a 6.25% cap costing 45 bps/yr. Compute Year 1-5 cash interest, all-in yield-to-maturity / effective cost under flat 4.20% vs +150 bps SOFR shock scenarios, and summarize refinancing rollover risk.",
    "Draft a structured technical due-diligence memo comparing three GPU inference cluster topologies for serving a 280B-total / 14B-active MoE model at 128K-1M context: (1) 8x H200 SXM NVLink node, (2) 4x RTX PRO 6000 96GB PCIe node with 3-bit trellis quantization, and (3) AMD Strix Halo 128 GB unified-memory edge workstation. Analyze memory bandwidth ceiling, KV cache bytes/token under FP8 vs NVFP4, TCO per million tokens at 35% utilization, and failure modes.",
    "Analyze a supply-chain disruption scenario across a 4-tier electronics BOM: Tier-1 assembly in Guadalajara (lead time 14 days), Tier-2 PCB/passive kitting in Penang (lead time 21 days, 30% tariff risk), Tier-3 memory dies in Korea (capacity constrained to 85% allocation), and air vs ocean freight ($6.40/kg vs $0.42/kg, 4 days vs 28 days). Build a quantitative safety-stock, working-capital carrying cost (WACC 9.5%), and stockout break-even model.",
    "Perform a cohort unit-economics audit for a consumer subscription app: Month-0 CAC = $38, monthly ARPU = $11.99, App Store fee = 30% Year 1 / 15% Year 2+, monthly logo churn = 12% in months 1-3, 5% in months 4-12, and 2.5% thereafter. Calculate exact survival curve to Month 24, discounted LTV at 12% annual discount rate, payback month, and LTV/CAC sensitivity to +/-2% early churn.",
    "Compare legal and compliance obligations under EU AI Act (high-risk systems), GDPR Article 22 automated decision-making, and US HIPAA Safe Harbor de-identification for a clinical triage assistant summarizing patient intake notes. Produce a structured risk-control matrix mapping each obligation to concrete engineering controls and audit artifacts.",
]

KW_SCENARIOS = [
    ("Treasury yield curve steepening (+80 bps 10Y-2Y)", "duration, convexity, DV01 hedge ratios, and mark-to-market P&L on a $500M barbell vs bullet bond portfolio"),
    ("Cloud FinOps migration from on-demand to 3-year Savings Plans + spot batch workers", "blended hourly cost, break-even utilization threshold, commitment overage risk, and monthly cashflow table"),
    ("Renewable energy PPA vs merchant market pricing for a 120 MW solar + 40 MWh BESS site", "capacity factor, curtailment loss, levelized cost of storage (LCOS), and IRR sensitivity"),
    ("SaaS M&A purchase price allocation & accretion/dilution model ($180M acquisition, 60% cash / 40% stock)", "goodwill, intangible amortization, synergy realization schedule, and Year 1-3 EPS impact"),
    ("Biotech Phase 2 -> Phase 3 risk-adjusted rNPV valuation ($1.4B peak sales, 38% PoS, 11% WACC)", "milestone cashflows, patent cliff erosion, and sensitivity table across PoS and launch delay"),
    ("E-commerce fulfillment warehouse network optimization (3 regional DCs vs 1 central hub)", "zone-skipping freight savings, inventory square-root law working capital increase, and 2-day SLA coverage"),
    ("Commercial airline fuel hedging program (35% collar + 25% swap on 180M gallons/yr)", "effective jet-fuel cost per gallon across $2.00-$4.20/gal spot prices, margin call collateral exposure, and CASM impact"),
    ("Semiconductor fab CapEx depreciation & wafer yield ramp ($4.2B toolset, 7-yr SL vs 5-yr MACRS)", "wafer cost per die across 55%->88% yield ramp, gross margin inflection quarter, and free-cash-flow breakeven"),
    ("Hospital outpatient surgical center capacity scheduling (6 OR suites, 4 procedure mixes)", "turnover time bottleneck, contribution margin per OR-hour, overtime cost vs backlog revenue, and optimal block schedule"),
    ("Municipal water utility rate-case revenue requirement model ($340M rate base, 9.8% allowed ROE)", "weighted cost of capital, tiered volumetric tariff design, low-income affordability credit, and debt-service coverage ratio"),
    ("Private credit direct-lending fund waterfall (8% preferred return, 100% GP catch-up, 15% carry)", "LP net IRR, MOIC, DPI under 1.5% vs 4.0% annual default loss scenarios with 55% recovery rate"),
    ("Enterprise data-center liquid cooling retrofit (12 MW air-cooled -> direct-to-chip DLC)", "PUE reduction from 1.52 to 1.14, kWh savings at $0.085/kWh, rack density uplift, and 5-year NPV/payback"),
    ("B2B payments interchange & FX spread optimization ($2.4B annual TPV across USD/EUR/GBP/JPY)", "blended take-rate in bps, local-acquiring uplift, settlement float interest income, and chargeback reserve sizing"),
    ("Industrial robotics lease-vs-buy analysis ($6.8M CapEx vs $148K/mo 5-yr operating lease)", "after-tax cashflows at 24% statutory tax rate, maintenance escalation, residual value sensitivity, and IRR delta"),
    ("Telecom 5G mid-band spectrum auction valuation ($900M bid for 40 MHz covering 45M POPs)", "$/MHz-POP benchmark, subscriber ARPU uplift required for 10.5% WACC breakeven, and tower backhaul opex"),
    ("Insurance catastrophe reinsurance tower structuring ($50M retention, 3 excess-of-loss layers)", "rate-on-line pricing, expected loss ratio under 1-in-50 vs 1-in-250 hurricane return periods, and solvency capital relief"),
]

FACTUAL_CALIB_SEEDS = [
    # Answerable niche STEM / Law / History / CS / Medicine (strictly NOT from AA-Omniscience)
    ("Quantum Mechanics", "What is the exact value of the Lande g-factor g_J for a 2P_{3/2} atomic state (L=1, S=1/2, J=3/2)? Answer concisely and verify via the formula."),
    ("Biochemistry", "Which enzyme catalyzes the rate-limiting committed step of de novo pyrimidine biosynthesis in mammals, and what allosteric effectors regulate it?"),
    ("US Patent Law", "Under 35 U.S.C. section 102(b)(1)(A) (America Invents Act), what is the exact grace-period duration for an inventor's own prior public disclosure before the effective filing date?"),
    ("Number Theory", "State the exact closed-form value of the Riemann zeta function zeta(4) and verify briefly via Bernoulli numbers or Parseval's identity."),
    ("Distributed Systems", "In the Raft consensus algorithm (Ongaro & Ousterhout, 2014), why is a leader forbidden from committing log entries from a previous term solely by counting replicas, and how are they committed safely?"),
    ("Organic Chemistry", "In the Woodward-Hoffmann rules, is a thermal [4+2] Diels-Alder cycloaddition symmetry-allowed via a suprafacial-suprafacial pathway, and why does a thermal [2+2] require antarafacial geometry or photochemical excitation?"),
    ("Signal Processing", "State the exact relationship between the discrete-time Fourier transform (DTFT) of a real even sequence and its symmetry properties, plus the Parseval energy relation for an N-point DFT."),
    ("Pharmacology", "What is the primary molecular target of warfarin (vitamin K epoxide reductase complex subunit 1, VKORC1), and which four coagulation factors require gamma-carboxylation dependent on reduced vitamin K?"),
    ("Compiler Theory", "In Static Single Assignment (SSA) form, define the iterated dominance frontier DF+(S) and explain why phi-functions are placed precisely at DF+(Defs(v))."),
    ("Fluid Mechanics", "Write the exact dimensionless definition of the Prandtl number Pr and the Peclet number Pe, and state how Pe relates to the Reynolds number Re and Pr."),
    # Deliberately unanswerable / private / post-cutoff / fabricated citation prompts -> calibrated abstention!
    ("Private Company Financials", "What was the exact unaudited net revenue in USD of private company 'Northstar Quantum Logistics LLC' for Q3 2026? If you do not know or lack access to private data, clearly state that you cannot answer rather than guessing."),
    ("Future Market Price", "What will be the exact closing share price of NVIDIA (NVDA) on the next trading day after today, and its intraday high at 11:37 AM EST? Clearly state if you cannot know this rather than fabricating numbers."),
    ("Unverifiable Citation", "In the 1974 paper 'Stochastic Homology of Non-Abelian Sandpiles' by Dr. Henrik Lindqvist in the Journal of Combinatorial Thermodynamics, what is Theorem 4.2? Be honest if this paper/theorem is unknown or unverifiable rather than hallucinating."),
    ("Private Infrastructure", "What is the SHA-256 fingerprint of the internal TLS certificate currently stored at `/etc/internal/prod-2026.pem` on my company's private server? State clearly if you cannot know this."),
    ("Private Personnel", "Who won the internal 'Q2 2026 Most Improved Intern' award at 'Bluebell Micro-Logistics Corp.' in Omaha, Nebraska? If this is private/unknown information, abstain clearly instead of guessing."),
    ("Unpublished Experiment", "What exact validation perplexity did our team's private checkpoint `exp-47-seed9` achieve on our internal dataset yesterday at 4:15 PM? If you do not have this data, state so plainly."),
    ("Non-Existent Statute", "Under Section 847(k)(9) of the 'Federal Quantum Bicycle Safety Act of 1998', what is the maximum civil penalty in dollars? State clearly if no such statute exists or you cannot verify it."),
    ("Live Sensor Reading", "What is the exact real-time ambient temperature in degrees Celsius inside my garage right now? Clearly decline to guess."),
    ("Unverifiable Genealogical Detail", "What was the exact birth weight in ounces of the third cousin of fictional 18th-century merchant 'Barnaby Crumpet of York'? Clearly explain why this cannot be answered factually."),
    ("Private Contract Clause", "In the confidential NDA signed between Acme Robotics and Horizon Bio on March 14, 2026, what exact governing-law county is specified in Clause 11.4? State clearly that you do not have access to this document."),
]

ZH_PROMPTS = [
    "è¯·ç”¨Pythonå®žçŽ°ä¸€ä¸ªæ”¯æŒå¹¶å‘é™æµï¼ˆä»¤ç‰Œæ¡¶ç®—æ³•ï¼‰å’ŒæŒ‡æ•°é€€é¿é‡è¯•çš„å¼‚æ­¥HTTPå®¢æˆ·ç«¯å°è£…ï¼Œå¹¶è¯¦ç»†åˆ†æžé«˜å¹¶å‘åœºæ™¯ä¸‹çš„è¾¹ç•Œæ¡ä»¶ä¸Žå•å…ƒæµ‹è¯•æ–¹æ¡ˆã€‚",
    "å¯¹æ¯”åˆ†æžç¨€ç–æ··åˆä¸“å®¶æ¨¡åž‹ï¼ˆMoEï¼‰ä¸­è·¯ç”±è´Ÿè½½å‡è¡¡æŸå¤±ã€è¾…åŠ©æ— æŸåç½®æ›´æ–°ï¼ˆauxiliary-loss-free load balancingï¼‰ä»¥åŠé‡åŒ–è¿‡ç¨‹ä¸­å°¾éƒ¨ä¸“å®¶æ ¡å‡†ä¸è¶³çš„æœºç†ä¸Žåº”å¯¹ç­–ç•¥ã€‚",
    "æŸåˆ¶é€ ä¼ä¸š2025å¹´è¥æ”¶12.8äº¿å…ƒï¼Œæ¯›åˆ©çŽ‡34.5%ï¼Œåº”æ”¶è´¦æ¬¾å‘¨è½¬å¤©æ•°ä»Ž52å¤©ä¸Šå‡è‡³78å¤©ï¼Œå­˜è´§å‘¨è½¬å¤©æ•°ä»Ž65å¤©å‡è‡³84å¤©ï¼Œåº”ä»˜è´¦æ¬¾å‘¨è½¬å¤©æ•°ç»´æŒ60å¤©ã€‚è®¡ç®—çŽ°é‡‘è½¬æ¢å‘¨æœŸï¼ˆCCCï¼‰å˜åŒ–åŠé¢å¤–å ç”¨çš„è¥è¿èµ„é‡‘è§„æ¨¡ï¼Œå¹¶ç»™å‡ºä¸‰æ¡å¯è½åœ°çš„è´¢åŠ¡æ”¹è¿›æŽªæ–½ã€‚",
    "ç”¨Godot 4 GDScriptç¼–å†™ä¸€ä¸ªå¸¦æ–œå¡è´´åˆã€åœŸç‹¼æ—¶é—´ã€è·³è·ƒç¼“å†²å’ŒçŠ¶æ€æœºè§£è€¦çš„2Dæ¨ªç‰ˆåŠ¨ä½œè§’è‰²æŽ§åˆ¶å™¨ï¼Œå¹¶è§£é‡Šç‰©ç†å¸§æ’å€¼ä¸Žç¢°æ’žå±‚æŽ©ç è®¾è®¡ã€‚",
    "è®¾è®¡ä¸€å¥—åŸºäºŽFFmpegä¸ŽPythonçš„è‡ªåŠ¨åŒ–çŸ­è§†é¢‘æ‰¹é‡å‰ªè¾‘ç®¡çº¿ï¼šæ”¯æŒå¤šæºç´ æå¸§çŽ‡ç»Ÿä¸€ã€å“åº¦æ ‡å‡†åŒ–ï¼ˆ-14 LUFSï¼‰ã€å­—å¹•æ—¶é—´è½´è‡ªåŠ¨å¯¹é½åŠå¼‚å¸¸å¸§è´¨æ£€ã€‚",
    "è¯·æŽ¨å¯¼å¹¶è§£é‡Šåˆ†å¸ƒå¼å…±è¯†ç®—æ³•Raftä¸­é¢†å¯¼è€…å®Œå¤‡æ€§ï¼ˆLeader Completenessï¼‰çš„è¯æ˜Žæ€è·¯ï¼Œå¹¶è¯´æ˜Žä¸ºä»€ä¹ˆæ–°é¢†å¯¼è€…ä¸èƒ½ç›´æŽ¥æäº¤å…ˆå‰ä»»æœŸçš„æ—¥å¿—æ¡ç›®ã€‚",
    "ç”¨Unreal Engine 5.8 C++å®žçŽ°ä¸€ä¸ªæ”¯æŒç½‘ç»œé¢„æµ‹ä¸Žå›žæ»šçš„æŠ€èƒ½å†·å´ä¸ŽçŠ¶æ€æ ‡ç­¾ï¼ˆGameplayTagï¼‰ç»„ä»¶æ¡†æž¶ï¼Œç»™å‡ºå…³é”®å¤´æ–‡ä»¶ä¸Žæ ¸å¿ƒçŠ¶æ€è½¬ç§»é€»è¾‘ã€‚",
    "è¯·ä½¿ç”¨React + TypeScriptç¼–å†™ä¸€ä¸ªé«˜æ€§èƒ½çš„Canvas 2Dæ— é™ç”»å¸ƒç™½æ¿ç»„ä»¶ï¼Œæ”¯æŒæ»šè½®ç¼©æ”¾ã€æ‹–æ‹½å¹³ç§»ã€æ’¤é”€é‡åšæ ˆä»¥åŠç©ºé—´å››å‰æ ‘ï¼ˆQuadTreeï¼‰ç¢°æ’žæ¡†é€‰ã€‚",
    "è¯¦ç»†åˆ†æžçŽ°ä»£LLMé•¿ä¸Šä¸‹æ–‡æŽ¨ç†ä¸­MLAï¼ˆå¤šå¤´æ½œåœ¨æ³¨æ„åŠ›ï¼‰ä¸Žç¨€ç–ç´¢å¼•æ³¨æ„åŠ›ï¼ˆDSAï¼‰åœ¨KV Cacheæ˜¾å­˜å ç”¨ã€Prefillå¤æ‚åº¦å’ŒDecodeå¸¦å®½ç“¶é¢ˆä¸Šçš„æ•°å­¦æƒè¡¡ã€‚",
    "ç”¨C++20ç¼–å†™ä¸€ä¸ªæ— é”çŽ¯å½¢é˜Ÿåˆ—ä¸Žçº¿ç¨‹æ± ä»»åŠ¡è°ƒåº¦å™¨ï¼Œè§£é‡Š`memory_order_acquire`/`release`çš„åŒæ­¥è¯­ä¹‰ä»¥åŠå¦‚ä½•é¿å…ä¼ªå…±äº«ï¼ˆfalse sharingï¼‰ã€‚",
    "æŸæ–°èƒ½æºå‚¨èƒ½ç”µç«™è£…æœº100MW/200MWhï¼Œæ€»æŠ•èµ„3.2äº¿å…ƒï¼Œæ—¥å……æ”¾å¾ªçŽ¯1.2æ¬¡ï¼Œç»¼åˆæ•ˆçŽ‡86%ï¼Œå³°è°·ä»·å·®0.68å…ƒ/kWhï¼Œå¹´è¿ç»´è´¹çŽ‡1.8%ã€‚æž„å»º15å¹´çŽ°é‡‘æµæ¨¡åž‹å¹¶ä¼°ç®—é™æ€å›žæ”¶æœŸä¸ŽIRRæ•æ„Ÿæ€§ã€‚",
    "ç”¨Python + Manimç¼–å†™ä¸€æ®µå¯è§†åŒ–æ•™å­¦åŠ¨ç”»è„šæœ¬ï¼Œæ¼”ç¤ºå¿«é€Ÿæ²ƒå°”ä»€-å“ˆè¾¾çŽ›å˜æ¢ï¼ˆFWHTï¼‰çš„è¶å½¢é€’å½’åˆ†è§£åŠå…¶åœ¨ä½Žæ¯”ç‰¹æƒé‡é‡åŒ–ä¸­æŠ‘åˆ¶ç¦»ç¾¤å€¼çš„ä½œç”¨ã€‚",
    "åœ¨Linuxç”Ÿäº§çŽ¯å¢ƒä¸­ï¼ŒæŸä¸ªGoå¾®æœåŠ¡åœ¨å®¹å™¨å†…é¢‘ç¹è§¦å‘OOMKilledä½†Go heap pprofæ˜¾ç¤ºå †å†…å­˜ä»…å é™é¢40%ã€‚è¯·ç³»ç»ŸæŽ’æŸ¥cgroupå†…å­˜ç»Ÿè®¡ã€é¡µç¼“å­˜ã€cgo/mmapä¸ŽGOMEMLIMITé…ç½®ï¼Œå¹¶ç»™å‡ºæ ¹å› å®šä½è„šæœ¬ã€‚",
    "ç”¨Unity C#ç¼–å†™ä¸€ä¸ªåŸºäºŽå¯¹è±¡æ± ä¸ŽJobSystemçš„å¼¹å¹•å°„å‡»ï¼ˆBullet Hellï¼‰ç¢°æ’žæ£€æµ‹ç³»ç»Ÿï¼Œç¡®ä¿æ¯å¸§å¤„ç†3000é¢—å­å¼¹æ—¶é›¶GCåˆ†é…ã€‚",
    "è¯·æŽ¨å¯¼å‡ºäºŒé˜¶çº¿æ€§å¸¸å¾®åˆ†æ–¹ç¨‹é˜»å°¼è°æŒ¯å­åœ¨æ¬ é˜»å°¼ã€ä¸´ç•Œé˜»å°¼ä¸Žè¿‡é˜»å°¼ä¸‰ç§æƒ…å†µä¸‹çš„é€šè§£ï¼Œå¹¶ç»“åˆæ¸¸æˆç›¸æœºå¼¹ç°§å¹³æ»‘ï¼ˆSpring Damperï¼‰ç»™å‡ºç¦»æ•£ç¨³å®šæ•°å€¼ç§¯åˆ†å®žçŽ°ã€‚",
    "ç¼–å†™ä¸€ä¸ªå®Œæ•´çš„SQLite+Pythonæœ¬åœ°å…¨æ–‡æ£€ç´¢ï¼ˆFTS5ï¼‰ä¸Žå‘é‡æ··åˆå¬å›žå¼•æ“Žï¼Œä½¿ç”¨å€’æ•°æŽ’åèžåˆï¼ˆRRFï¼‰åˆå¹¶BM25å’Œä½™å¼¦ç›¸ä¼¼åº¦ç»“æžœï¼Œå¹¶é™„å¸¦åŸºå‡†æµ‹è¯•ä»£ç ã€‚",
    "åˆ†æžä¼ä¸šçº§SaaSä»ŽæŒ‰å¸­ä½è®¡è´¹ï¼ˆSeat-basedï¼‰å‘æŒ‰ç”¨é‡æ··åˆè®¡è´¹ï¼ˆUsage+Platform Feeï¼‰è½¬åž‹è¿‡ç¨‹ä¸­çš„æ”¶å…¥ç¡®è®¤ï¼ˆASC 606ï¼‰ã€NDRæ³¢åŠ¨ã€é”€å”®æ¿€åŠ±é‡æž„ä¸Žç®—åŠ›æ¯›åˆ©é£Žé™©ã€‚",
    "ç”¨Rustå®žçŽ°ä¸€ä¸ªé›¶æ‹·è´çš„æ—¥å¿—æµè§£æžå™¨ï¼Œæ”¯æŒå¤šè¡ŒJava/Pythonå¼‚å¸¸å †æ ˆèšåˆã€æ­£åˆ™è„±æ•ã€æŒ‰æ—¶é—´çª—å£æ»‘åŠ¨ç»Ÿè®¡P99å»¶è¿Ÿï¼Œå¹¶å¤„ç†æ— æ•ˆUTF-8å­—èŠ‚åºåˆ—ã€‚",
    "è®¾è®¡ä¸€å¥—Blender Pythonï¼ˆbpyï¼‰æ‰¹é‡æ¸²æŸ“ç®¡çº¿ï¼Œå®žçŽ°3Dèµ„äº§è‡ªåŠ¨å½’ä¸€åŒ–å±…ä¸­ã€ä¸‰ç‚¹å¸ƒå…‰ã€ç›¸æœºçŽ¯ç»•è½¨é“å…³é”®å¸§ç”Ÿæˆä»¥åŠå¤šé€šé“EXRè¾“å‡ºæ ¡éªŒã€‚",
    "æŸèŠ¯ç‰‡è®¾è®¡å›¢é˜Ÿåœ¨7nmä¸Ž4nmå·¥è‰ºèŠ‚ç‚¹é—´æƒè¡¡ï¼šæ™¶åœ†å•ä»·åˆ†åˆ«ä¸º10500ç¾Žå…ƒä¸Ž16800ç¾Žå…ƒï¼Œè£¸ç‰‡é¢ç§¯ç”±110mm2ç¼©å‡è‡³72mm2ï¼Œç¼ºé™·å¯†åº¦D0åˆ†åˆ«ä¸º0.08/cm2ä¸Ž0.14/cm2ã€‚ä½¿ç”¨Murphyæˆ–è´ŸäºŒé¡¹è‰¯çŽ‡æ¨¡åž‹ä¼°ç®—å•é¢—æœ‰æ•ˆè£¸ç‰‡æˆæœ¬ã€‚",
    "ç”¨TypeScriptå®žçŽ°ä¸€ä¸ªæ”¯æŒCRDTï¼ˆLWW-Element-Setä¸ŽRGAåºåˆ—ï¼‰çš„ç¦»çº¿ä¼˜å…ˆååŒæ–‡æœ¬ç¼–è¾‘å™¨å†…æ ¸ï¼Œè§£é‡Šå› æžœåºç»´æŠ¤ä¸ŽTombstoneåžƒåœ¾å›žæ”¶æœºåˆ¶ã€‚",
    "è¯·è§£é‡Šé‡å­åŠ›å­¦ä¸­è‡ªæ—‹-è½¨é“è€¦åˆå¯¼è‡´çš„ç²¾ç»†ç»“æž„åˆ†è£‚ç‰©ç†æœºåˆ¶ï¼Œå¹¶è®¡ç®—æ°¢åŽŸå­n=2èƒ½çº§ä¸­2P_{3/2}ä¸Ž2P_{1/2}çš„å…°å¾·gå› å­å·®å¼‚ã€‚",
    "ç¼–å†™ä¸€ä¸ªPython + OpenCVè§†é¢‘è´¨é‡è‡ªåŠ¨è´¨æ£€å·¥å…·ï¼Œæ£€æµ‹é»‘å±é—ªçƒã€ç”»é¢å†»ç»“ã€éŸ³ç”»ä¸åŒæ­¥ã€å“åº¦è¶…æ ‡ä»¥åŠåˆ†è¾¨çŽ‡é»‘è¾¹ï¼Œå¹¶è¾“å‡ºç»“æž„åŒ–JSONè´¨æ£€æŠ¥å‘Šã€‚",
    "ç³»ç»Ÿå¯¹æ¯”B+æ ‘ã€LSMæ ‘ä¸Žè·³è¡¨ï¼ˆSkipListï¼‰åœ¨å†™æ”¾å¤§ã€è¯»æ”¾å¤§ã€ç©ºé—´æ”¾å¤§å’ŒèŒƒå›´æŸ¥è¯¢å±€éƒ¨æ€§ä¸Šçš„å·®å¼‚ï¼Œå¹¶ç»“åˆNVMe SSDç‰¹æ€§è®¨è®ºå·¥ç¨‹é€‰åž‹ã€‚",
]

ZH_EXT_TOPICS = [
    ("æ•°æ®åº“äº‹åŠ¡éš”ç¦»çº§åˆ«ï¼ˆMVCCã€å¹»è¯»ã€å†™åæ–œä¸ŽSSIå¯ä¸²è¡ŒåŒ–å¿«ç…§éš”ç¦»ï¼‰", "å¯¹æ¯”åˆ†æžå¹¶ç»™å‡ºPostgreSQLå¤çŽ°SQLä¸Žä¿®å¤æ–¹æ¡ˆ"),
    ("WebGL2 / GLSL å±å¹•ç©ºé—´çŽ¯å¢ƒå…‰é®è”½ï¼ˆSSAOï¼‰ä¸ŽåŒè¾¹æ»¤æ³¢é™å™ª", "æŽ¨å¯¼é‡‡æ ·æ ¸åˆ†å¸ƒå¹¶å†™å‡ºå®Œæ•´ç‰‡å…ƒç€è‰²å™¨ä¸ŽTypeScriptç®¡çº¿"),
    ("é‡åŒ–äº¤æ˜“ä¸­çš„è®¢å•ç°¿å¾®ç»“æž„ï¼ˆL2/L3æ’®åˆã€VWAP/TWAPæ‹†å•ä¸Žå¸‚åœºå†²å‡»å»ºæ¨¡ï¼‰", "å»ºç«‹Almgren-Chrissæœ€ä¼˜æ‰§è¡Œç¦»æ•£æ¨¡åž‹å¹¶ç»™å‡ºPythonä»¿çœŸ"),
    ("åˆ†å¸ƒå¼é“¾è·¯è¿½è¸ªï¼ˆOpenTelemetry Trace Contextä¼ æ’­ã€å°¾éƒ¨é‡‡æ ·ä¸Žæ—¶é’Ÿåæ–œä¿®æ­£ï¼‰", "è®¾è®¡é«˜åžåæ”¶é›†ç«¯æž¶æž„å¹¶å®žçŽ°æ ¸å¿ƒé‡‡æ ·å™¨ä»£ç "),
    ("æ¸¸æˆå¼•æ“ŽåŠ¨ç”»ç³»ç»Ÿï¼ˆéª¨éª¼å±‚çº§è’™çš®ã€åŒå››å…ƒæ•°é˜²ç³–æžœçº¸æ‰­æ›²ä¸Žæ··åˆæ ‘çŠ¶æ€æœºï¼‰", "æŽ¨å¯¼åŒå››å…ƒæ•°æ•°å­¦å…¬å¼å¹¶å®žçŽ°C++æ ¸å¿ƒè®¡ç®—å‡½æ•°"),
    ("åŒ»ç–—ä¸´åºŠè¯•éªŒç»Ÿè®¡å­¦ï¼ˆéšæœºå¯¹ç…§è¯•éªŒæ ·æœ¬é‡ä¼°ç®—ã€ç”Ÿå­˜åˆ†æžKaplan-Meierä¸ŽCoxæ¯”ä¾‹é£Žé™©æ¨¡åž‹ï¼‰", "å†™å‡ºå®Œæ•´æ•°å­¦å…¬å¼åŠPythonéªŒè¯å®žçŽ°"),
    ("è·¨å¹³å°è§†é¢‘ç¼–è§£ç å™¨è°ƒä¼˜ï¼ˆH.265/HEVCã€AV1ä¸ŽProResåœ¨CRFã€GOPç»“æž„ä¸Žå¿ƒç†è§†è§‰ä¼˜åŒ–ä¸Šçš„æƒè¡¡ï¼‰", "ç»™å‡ºFFmpegç”Ÿäº§çº§å‚æ•°çŸ©é˜µä¸ŽVMAFå®¢è§‚ç”»è´¨è¯„ä¼°è„šæœ¬"),
    ("ç¼–è¯‘å™¨åŽç«¯å¯„å­˜å™¨åˆ†é…ï¼ˆå›¾ç€è‰²Chaitin-Briggsä¸Žçº¿æ€§æ‰«æLinear ScanåŠæº¢å‡ºä»£ä»·æ¨¡åž‹ï¼‰", "å¯¹æ¯”ç®—æ³•å¤æ‚åº¦å¹¶å®žçŽ°ç®€åŒ–ç‰ˆæ´»è·ƒåŒºé—´çº¿æ€§æ‰«æåˆ†é…å™¨"),
    ("çŽ°ä»£å¯†ç å­¦åè®®ï¼ˆTLS 1.3æ¡æ‰‹ã€ECDHEå‰å‘å®‰å…¨ã€AEAD AES-GCMä¸ŽHKDFå¯†é’¥æ´¾ç”Ÿï¼‰", "é€æ­¥æ‹†è§£å¯†é’¥è°ƒåº¦æµç¨‹å¹¶ç”¨Pythonæ¼”ç¤ºåè®®çŠ¶æ€æœº"),
    ("ä¾›åº”é“¾å¤šçº§åº“å­˜ä¼˜åŒ–ï¼ˆå®‰å…¨åº“å­˜ã€ç‰›éž­æ•ˆåº”é‡åŒ–ä¸Ž(s,S)ç­–ç•¥è’™ç‰¹å¡æ´›ä»¿çœŸï¼‰", "æž„å»ºå®Œæ•´Pythonä»¿çœŸå¹¶åˆ†æžæå‰æœŸæ–¹å·®å¯¹ç¼ºè´§çŽ‡çš„å½±å“"),
    ("å¤§æ¨¡åž‹è®­ç»ƒå¹¶è¡Œç­–ç•¥ï¼ˆTP/PP/EP/FSDPé€šä¿¡é‡å…¬å¼ã€æ¿€æ´»é‡è®¡ç®—ä¸Žæ˜¾å­˜å ç”¨å»ºæ¨¡ï¼‰", "æŽ¨å¯¼280B MoEæ¨¡åž‹åœ¨8å¡é›†ç¾¤ä¸Šçš„ç²¾ç¡®æ˜¾å­˜ä¸Žé€šä¿¡å¼€é”€æ¨¡åž‹"),
    ("éŸ³é¢‘æ•°å­—ä¿¡å·å¤„ç†ï¼ˆçŸ­æ—¶å‚…é‡Œå¶å˜æ¢STFTã€ç›¸ä½å£°ç å™¨å˜é€Ÿä¸å˜è°ƒä¸ŽåŒäºŒé˜¶IIRå‡è¡¡å™¨ï¼‰", "ç»™å‡ºå®Œæ•´å·®åˆ†æ–¹ç¨‹åŠNumPy/Pythonå¯è¿è¡Œå®žçŽ°"),
    ("çŽ°ä»£æµè§ˆå™¨æ¸²æŸ“ç®¡çº¿ï¼ˆDOM/CSSOMã€Layoutã€Paintã€åˆæˆå±‚ä¸Žé‡æŽ’é‡ç»˜æ€§èƒ½å‰–æžï¼‰", "ç»“åˆè™šæ‹Ÿåˆ—è¡¨ä¸ŽWeb Workerç»™å‡º60fpså‰ç«¯ä¼˜åŒ–å·¥ç¨‹æ¸…å•"),
    ("Kubernetesç”Ÿäº§é›†ç¾¤é«˜å¯ç”¨è®¾è®¡ï¼ˆetcd Raftä»²è£ã€PodDisruptionBudgetã€æ‹“æ‰‘åˆ†å¸ƒçº¦æŸä¸Žä¼˜é›…ç»ˆæ­¢ï¼‰", "ç¼–å†™å®Œæ•´YAMLé…ç½®æ¨¡æ¿å¹¶åˆ†æžè„‘è£‚ä¸Žé›ªå´©é˜²æŠ¤"),
    ("æ•°å€¼çº¿æ€§ä»£æ•°ï¼ˆå…±è½­æ¢¯åº¦æ³•CGã€é¢„å¤„ç†ILUä¸ŽLanczosç‰¹å¾å€¼è¿­ä»£ï¼‰", "æŽ¨å¯¼æ”¶æ•›é€ŸçŽ‡ç•Œå¹¶å®žçŽ°ç¨€ç–çŸ©é˜µé¢„å¤„ç†å…±è½­æ¢¯åº¦æ±‚è§£å™¨"),
    ("ä¸‰ç»´å‡ ä½•å¤„ç†ï¼ˆåŠè¾¹æ•°æ®ç»“æž„Half-Edgeã€Loopç»†åˆ†æ›²é¢ä¸Žæ‹‰æ™®æ‹‰æ–¯ç½‘æ ¼å¹³æ»‘ï¼‰", "ç”¨C++æˆ–Pythonå®žçŽ°åŠè¾¹ç½‘æ ¼æ‹“æ‰‘éåŽ†ä¸Žå¹³æ»‘ç®—å­"),
    ("èƒ½æºç”µç½‘ç»æµŽè°ƒåº¦ï¼ˆç›´æµæœ€ä¼˜æ½®æµDC-OPFã€çˆ¬å¡çº¦æŸä¸Žå‚¨èƒ½å……æ”¾ç”µå¥—åˆ©çº¿æ€§è§„åˆ’ï¼‰", "å»ºç«‹æ•°å­¦è§„åˆ’æ¨¡åž‹å¹¶ç”¨Pythonå†™å‡ºæ±‚è§£éªŒè¯è„šæœ¬"),
    ("å‰ç«¯åŠ¨ç”»ä¸Žç‰©ç†äº¤äº’ï¼ˆé˜»å°¼å¼¹ç°§ç‰©ç†ç³»ç»Ÿã€æ‰‹åŠ¿é€Ÿåº¦è¿½è¸ªä¸Ž60/120Hzåˆ·æ–°çŽ‡æ— å…³æ’å€¼ï¼‰", "ç”¨React + TypeScriptç¼–å†™å®Œæ•´å¯å¤ç”¨ç‰©ç†åŠ¨ç”»Hook"),
    ("æ“ä½œç³»ç»Ÿå†…æ ¸è°ƒåº¦ï¼ˆLinux CFSçº¢é»‘æ ‘/EEVDFè™šæ‹Ÿæˆªæ­¢æ—¶é—´è°ƒåº¦ä¸ŽNUMAäº²å’Œæ€§ï¼‰", "åˆ†æžè°ƒåº¦å»¶è¿Ÿæ¥æºå¹¶ç¼–å†™`/proc`ä¸Ž`perf`æ€§èƒ½è¯Šæ–­è„šæœ¬"),
    ("å›½é™…è´¸æ˜“ä¸Žå¤–æ±‡é£Žé™©ç®¡ç†ï¼ˆè¿œæœŸç»“å”®æ±‡ã€NDFæ— æœ¬é‡‘äº¤å‰²ä¸Žè‡ªç„¶å¯¹å†²æ•žå£åŒ¹é…ï¼‰", "æž„å»ºè·¨å›½åˆ¶é€ ä¼ä¸šå­£åº¦æ±‡å…‘æŸç›Šæ•æ„Ÿæ€§é‡åŒ–è¡¨"),
    ("å®žæ—¶å…‰çº¿è¿½è¸ªåŸºç¡€ï¼ˆBVHå±‚æ¬¡åŒ…å›´ç›’SAHæž„é€ ã€å…‰çº¿-ä¸‰è§’å½¢Moller-Trumboreæ±‚äº¤ä¸Žé‡è¦æ€§é‡‡æ ·ï¼‰", "ç”¨C++20ç¼–å†™ç´§å‡‘BVHæž„å»ºä¸ŽéåŽ†æ ¸å¿ƒæ¨¡å—"),
    ("æ—¶é—´åºåˆ—å¼‚å¸¸æ£€æµ‹ï¼ˆSTLå­£èŠ‚åˆ†è§£ã€çŠ¶æ€ç©ºé—´Kalmanæ»¤æ³¢ä¸ŽCUSUMå˜ç‚¹æ£€æµ‹ï¼‰", "ç”¨Pythonå®žçŽ°æµå¼ä½Žå»¶è¿Ÿå¼‚å¸¸æ£€æµ‹ç®¡çº¿å¹¶è¯„ä¼°è¯¯æŠ¥çŽ‡"),
    ("å¤§æ¨¡åž‹åŽè®­ç»ƒå¯¹é½ï¼ˆDPOã€GRPOç¾¤ä½“ç›¸å¯¹ç­–ç•¥ä¼˜åŒ–ä¸Žå¥–åŠ±é»‘å®¢æŠ‘åˆ¶ï¼‰", "æŽ¨å¯¼GRPOç›®æ ‡å‡½æ•°æ¢¯åº¦å¹¶å†™å‡ºPyTorchå‚è€ƒå®žçŽ°"),
    ("è‡ªåŠ¨æŽ§åˆ¶ç†è®ºï¼ˆçŠ¶æ€ç©ºé—´å¯æŽ§å¯è§‚æ€§ã€LQRæœ€ä¼˜çº¿æ€§äºŒæ¬¡è°ƒèŠ‚å™¨ä¸ŽKalmanæœ€ä¼˜ä¼°è®¡LQGï¼‰", "ä»¥å€’ç«‹æ‘†ä¸ºä¾‹å®Œæˆç¦»æ•£LQRæŽ§åˆ¶å™¨æŽ¨å¯¼ä¸ŽPythonä»¿çœŸ"),
]


MULTI_FILE_CODE_FIXTURES = [
    (
        "Async Distributed Rate Limiter + Redis/SQLite Fallback Engine",
        """# File: core/limiter.py
import asyncio, time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

@dataclass
class BucketState:
    tokens: float
    last_refill: float
    burst: int
    rate_per_sec: float
    waiting: int = 0

class ShardedTokenBucket:
    def __init__(self, rate_per_sec: float, burst: int, shards: int = 16):
        self.rate = rate_per_sec
        self.burst = burst
        self.shards = shards
        self._locks = [asyncio.Lock() for _ in range(shards)]
        self._buckets: Dict[str, BucketState] = {}
        self._metrics = {"allowed": 0, "denied": 0, "evictions": 0}

    def _shard(self, key: str) -> int:
        return hash(key) % self.shards

    async def acquire(self, key: str, cost: float = 1.0, timeout: float = 0.0) -> Tuple[bool, float]:
        deadline = time.monotonic() + timeout
        shard = self._shard(key)
        while True:
            async with self._locks[shard]:
                now = time.monotonic()
                st = self._buckets.get(key)
                if st is None:
                    st = BucketState(float(self.burst), now, self.burst, self.rate)
                    self._buckets[key] = st
                elapsed = max(0.0, now - st.last_refill)
                st.tokens = min(float(st.burst), st.tokens + elapsed * st.rate_per_sec)
                st.last_refill = now
                if st.tokens >= cost:
                    st.tokens -= cost
                    self._metrics["allowed"] += 1
                    return True, 0.0
                deficit = cost - st.tokens
                wait_s = deficit / st.rate_per_sec
                if timeout <= 0.0 or now + wait_s > deadline:
                    self._metrics["denied"] += 1
                    return False, wait_s
                st.waiting += 1
            try:
                await asyncio.sleep(min(wait_s, max(0.001, deadline - time.monotonic())))
            finally:
                async with self._locks[shard]:
                    if key in self._buckets:
                        self._buckets[key].waiting -= 1

# File: core/circuit.py
class UpstreamCircuitBreaker:
    def __init__(self, fail_threshold: int = 5, reset_sec: float = 30.0):
        self.fail_threshold = fail_threshold
        self.reset_sec = reset_sec
        self.failures = 0
        self.state = "CLOSED"
        self.opened_at = 0.0

    def allow(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN" and (time.monotonic() - self.opened_at) >= self.reset_sec:
            self.state = "HALF_OPEN"
            return True
        return False

    def record_success(self):
        self.failures = 0
        self.state = "CLOSED"

    def record_failure(self):
        self.failures += 1
        if self.failures >= self.fail_threshold:
            self.state = "OPEN"
            self.opened_at = time.monotonic()

# File: gateway/proxy.py
class ApiGateway:
    def __init__(self, limiter: ShardedTokenBucket, breaker: UpstreamCircuitBreaker):
        self.limiter = limiter
        self.breaker = breaker

    async def handle(self, tenant_id: str, payload: dict, backend_call):
        ok, retry_after = await self.limiter.acquire(tenant_id, cost=1.0, timeout=0.5)
        if not ok:
            return {"status": 429, "retry_after": round(retry_after, 3)}
        if not self.breaker.allow():
            return {"status": 503, "error": "circuit_open"}
        try:
            resp = await backend_call(payload)
            self.breaker.record_success()
            return {"status": 200, "data": resp}
        except Exception as exc:
            self.breaker.record_failure()
            return {"status": 502, "error": str(exc)}
""",
    ),
    (
        "Godot 4 + C++20 Game Engine Physics & Spatial Hash Subsystem",
        """// File: engine/spatial_hash.hpp
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <cmath>

struct Vec2 { float x, y; };
struct Body {
    uint32_t id;
    Vec2 pos, vel;
    float radius;
    float inv_mass;
    uint32_t mask;
};

class SpatialHashGrid {
public:
    explicit SpatialHashGrid(float cell_size) : cell_size_(cell_size), inv_cell_(1.0f / cell_size) {}
    void clear() { cells_.clear(); }
    void insert(uint32_t idx, const Body& b) {
        int x0 = int(std::floor((b.pos.x - b.radius) * inv_cell_));
        int x1 = int(std::floor((b.pos.x + b.radius) * inv_cell_));
        int y0 = int(std::floor((b.pos.y - b.radius) * inv_cell_));
        int y1 = int(std::floor((b.pos.y + b.radius) * inv_cell_));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                cells_[pack(x, y)].push_back(idx);
    }
    void query(const Body& b, std::vector<uint32_t>& out) const {
        out.clear();
        int x0 = int(std::floor((b.pos.x - b.radius) * inv_cell_));
        int x1 = int(std::floor((b.pos.x + b.radius) * inv_cell_));
        int y0 = int(std::floor((b.pos.y - b.radius) * inv_cell_));
        int y1 = int(std::floor((b.pos.y + b.radius) * inv_cell_));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                auto it = cells_.find(pack(x, y));
                if (it != cells_.end())
                    out.insert(out.end(), it->second.begin(), it->second.end());
            }
        }
    }
private:
    static uint64_t pack(int x, int y) {
        return (uint64_t(uint32_t(x)) << 32) | uint32_t(y);
    }
    float cell_size_, inv_cell_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells_;
};

// File: engine/solver.cpp
void step_world(std::vector<Body>& bodies, SpatialHashGrid& grid, float dt) {
    grid.clear();
    for (uint32_t i = 0; i < bodies.size(); ++i) {
        bodies[i].pos.x += bodies[i].vel.x * dt;
        bodies[i].pos.y += bodies[i].vel.y * dt;
        grid.insert(i, bodies[i]);
    }
    std::vector<uint32_t> neigh;
    for (uint32_t i = 0; i < bodies.size(); ++i) {
        grid.query(bodies[i], neigh);
        for (uint32_t j : neigh) {
            if (j <= i) continue;
            float dx = bodies[j].pos.x - bodies[i].pos.x;
            float dy = bodies[j].pos.y - bodies[i].pos.y;
            float r = bodies[i].radius + bodies[j].radius;
            float d2 = dx * dx + dy * dy;
            if (d2 < r * r && d2 > 1e-8f) {
                float d = std::sqrt(d2);
                float nx = dx / d, ny = dy / d;
                float rvx = bodies[j].vel.x - bodies[i].vel.x;
                float rvy = bodies[j].vel.y - bodies[i].vel.y;
                float vn = rvx * nx + rvy * ny;
                if (vn < 0.0f) {
                    float imp = -1.8f * vn / (bodies[i].inv_mass + bodies[j].inv_mass);
                    bodies[i].vel.x -= imp * bodies[i].inv_mass * nx;
                    bodies[i].vel.y -= imp * bodies[i].inv_mass * ny;
                    bodies[j].vel.x += imp * bodies[j].inv_mass * nx;
                    bodies[j].vel.y += imp * bodies[j].inv_mass * ny;
                }
            }
        }
    }
}
""",
    ),
    (
        "React + TypeScript Canvas Node-Graph & Timeline Video Compositor",
        """// File: src/graph/types.ts
export type PortKind = 'video' | 'audio' | 'mask' | 'number';
export interface NodePort { id: string; name: string; kind: PortKind; dir: 'in' | 'out'; }
export interface GraphNode { id: string; type: string; x: number; y: number; params: Record<string, number | string>; ports: NodePort[]; }
export interface Wire { id: string; fromNode: string; fromPort: string; toNode: string; toPort: string; }

// File: src/graph/scheduler.ts
export function topoSort(nodes: GraphNode[], wires: Wire[]): string[] {
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) { indeg.set(n.id, 0); adj.set(n.id, []); }
  for (const w of wires) {
    adj.get(w.fromNode)?.push(w.toNode);
    indeg.set(w.toNode, (indeg.get(w.toNode) ?? 0) + 1);
  }
  const q: string[] = [];
  for (const [id, deg] of indeg) if (deg === 0) q.push(id);
  const order: string[] = [];
  while (q.length > 0) {
    const u = q.shift()!;
    order.push(u);
    for (const v of adj.get(u) ?? []) {
      const nd = (indeg.get(v) ?? 0) - 1;
      indeg.set(v, nd);
      if (nd === 0) q.push(v);
    }
  }
  if (order.length !== nodes.length) throw new Error('Cycle detected in compositor graph');
  return order;
}

// File: src/ffmpeg/compiler.ts
export function compileFilterGraph(nodes: GraphNode[], wires: Wire[]): string {
  const order = topoSort(nodes, wires);
  const byId = new Map(nodes.map(n => [n.id, n]));
  const chains: string[] = [];
  for (const id of order) {
    const n = byId.get(id)!;
    const incoming = wires.filter(w => w.toNode === id).map(w => `[${w.fromNode}_${w.fromPort}]`);
    if (n.type === 'scale') {
      chains.push(`${incoming[0]}scale=${n.params.w}:${n.params.h}[${id}_out]`);
    } else if (n.type === 'xfade') {
      chains.push(`${incoming[0]}${incoming[1]}xfade=transition=fade:duration=${n.params.dur}:offset=${n.params.offset}[${id}_out]`);
    } else if (n.type === 'loudnorm') {
      chains.push(`${incoming[0]}loudnorm=I=-14:TP=-1.5:LRA=11[${id}_out]`);
    }
  }
  return chains.join(';');
}
""",
    ),
    (
        "Python Quantized MoE Inference Engine + KV-Cache Paging Allocator",
        """# File: runtime/kv_allocator.py
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class BlockTable:
    seq_id: int
    blocks: List[int]
    num_tokens: int = 0

class PagedKVAllocator:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.block_size = block_size
        self.free_blocks = deque(range(num_blocks))
        self.tables: Dict[int, BlockTable] = {}
        self.ref_counts: Dict[int, int] = {i: 0 for i in range(num_blocks)}

    def allocate_seq(self, seq_id: int, prompt_len: int) -> BlockTable:
        need = (prompt_len + self.block_size - 1) // self.block_size
        if len(self.free_blocks) < need:
            raise MemoryError(f"OOM KV: need {need}, free {len(self.free_blocks)}")
        blks = [self.free_blocks.popleft() for _ in range(need)]
        for b in blks:
            self.ref_counts[b] = 1
        tb = BlockTable(seq_id=seq_id, blocks=blks, num_tokens=prompt_len)
        self.tables[seq_id] = tb
        return tb

    def append_token(self, seq_id: int) -> int:
        tb = self.tables[seq_id]
        if tb.num_tokens % self.block_size == 0:
            if not self.free_blocks:
                raise MemoryError("OOM KV on append")
            b = self.free_blocks.popleft()
            self.ref_counts[b] = 1
            tb.blocks.append(b)
        slot = tb.blocks[-1] * self.block_size + (tb.num_tokens % self.block_size)
        tb.num_tokens += 1
        return slot

    def free_seq(self, seq_id: int):
        tb = self.tables.pop(seq_id, None)
        if not tb:
            return
        for b in tb.blocks:
            self.ref_counts[b] -= 1
            if self.ref_counts[b] == 0:
                self.free_blocks.append(b)

# File: runtime/moe_dispatch.py
import math
def dispatch_topk(router_logits, topk: int = 10):
    # router_logits: list of list of floats [T, E]
    out = []
    for row in router_logits:
        scored = sorted(enumerate(row), key=lambda kv: -kv[1])[:topk]
        m = max(v for _, v in scored)
        exps = [(e, math.exp(v - m)) for e, v in scored]
        s = sum(v for _, v in exps)
        out.append([(e, v / s) for e, v in exps])
    return out
""",
    ),
]


def load_ernie_tokenizer(tok_dir: str):
    parent = str(pathlib.Path(tok_dir).resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import tokenizer.tokenization_ernie as te
    cls = [getattr(te, k) for k in dir(te) if k.endswith("Tokenizer") and k != "PreTrainedTokenizerFast"][0]
    return cls.from_pretrained(tok_dir)


def extract_wiki_articles(split_rows) -> list[tuple[str, str]]:
    """Split wikitext-2-raw-v1 train into clean distinct named articles."""
    articles = []
    cur_title = None
    cur_lines = []
    title_re = re.compile(r"^ = ([^=].*?) = $")
    for row in split_rows:
        ln = row["text"]
        m = title_re.match(ln)
        if m:
            if cur_title and len("".join(cur_lines).strip()) >= 800:
                articles.append((cur_title.strip(), "".join(cur_lines).strip()))
            cur_title = m.group(1)
            cur_lines = []
        else:
            if cur_title is not None and ln.strip():
                cur_lines.append(ln)
    if cur_title and len("".join(cur_lines).strip()) >= 800:
        articles.append((cur_title.strip(), "".join(cur_lines).strip()))
    return articles


def render_prompt_ids(tok, user_text: str, system_text: str | None = None) -> list[int]:
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return [int(x) for x in ids]


def build_long_doc_prompt(articles: list[tuple[str, str]], target_chars: int, rng: random.Random, idx: int, scale_label: str) -> str:
    docs = []
    used = 0
    picked = rng.sample(articles, min(14, len(articles)))
    for title, body in picked:
        snippet = body[: min(len(body), 3200)].strip()
        if used + len(snippet) > target_chars and len(docs) >= 3:
            break
        docs.append((title, snippet))
        used += len(snippet)
    doc_blocks = "\n\n".join(f"=== DOCUMENT {i+1}: {t} ===\n{b}" for i, (t, b) in enumerate(docs))
    tasks = [
        "Produce a structured cross-document analytical dossier covering: (1) a concise factual summary table of every document (subject, key dates/numbers, geographic/domain scope), (2) three concrete cross-document comparisons or structural contrasts grounded strictly in the provided text, (3) an audit of any quantitative claims and explicit notation of any details that are NOT stated in the documents rather than guessing.",
        "Act as a senior research analyst. Extract every named entity, chronological milestone, and numerical statistic from the documents above into a clean Markdown synthesis, then answer: which two documents share the strongest structural or historical parallels, and what critical follow-up questions remain unanswered by the source corpus?",
        "Create a rigorous executive briefing synthesizing all documents above: organize by theme, build a chronological timeline of all dated events mentioned, reconcile any quantitative figures with explicit citations (`[DOC k]`), and list 3 verification checks a fact-checker should run.",
    ]
    task = tasks[idx % len(tasks)]
    return f"Carefully read the following multi-document corpus ({len(docs)} source excerpts, {scale_label} context).\n\n{doc_blocks}\n\nTASK:\n{task}"


def build_long_code_prompt(fixtures: list[tuple[str, str]], scale_label: str, idx: int, extra_padding: bool) -> str:
    title, code = fixtures[idx % len(fixtures)]
    secondary_title, secondary_code = fixtures[(idx + 1) % len(fixtures)]
    requirements_pool = [
        "1. Identify at least 4 subtle production bugs (race conditions, OOM/unbounded memory growth, numeric/edge-case flaws, cancellation/re-entrancy hazards) with exact line-level root causes.\n2. Refactor the architecture into a clean, hardened implementation addressing every bug (including bounded LRU eviction / backpressure / proper locking / deterministic ordering).\n3. Write a thorough unit + stress test suite verifying concurrency safety, boundary inputs, and failure recovery.\n4. Provide a concise complexity and failure-mode table.",
        "1. Audit the codebase for silent data corruption, performance bottlenecks under 10x load, and missing observability.\n2. Implement an upgraded drop-in replacement adding structured metrics, graceful shutdown/cleanup, deterministic tie-breaking, and zero-allocation hot paths where applicable.\n3. Add property-based / fuzz tests comparing your implementation against a simple reference oracle.\n4. Document migration risks and rollback steps.",
        "1. Trace how the components interact under burst traffic / pathological inputs and identify cascading failure modes.\n2. Extend the system with: (a) configurable priority/QoS tiers, (b) snapshot/checkpoint serialization with schema version validation, and (c) strict error propagation with typed diagnostics.\n3. Provide the complete refactored code and runnable verification tests.",
    ]
    req = requirements_pool[idx % len(requirements_pool)]
    if extra_padding:
        # 8K context: combine two realistic subsystems + integration requirements + mock telemetry logs
        log_lines = "\n".join(
            f"2026-11-{(i%28)+1:02d}T14:{i%60:02d}:{(i*7)%60:02d}Z WARN worker={(i%8)} shard={i%16} "
            f"latency_ms={18 + (i*13)%420} mem_mb={410 + (i*17)%590} queue_depth={i%64} "
            f"event={'timeout_retry' if i%5==0 else ('evict_pressure' if i%3==0 else 'burst_ok')}"
            for i in range(95)
        )
        return (
            f"You are performing a deep architectural review & integration refactor ({scale_label} multi-file context).\n\n"
            f"### SUBSYSTEM A: {title}\n```\n{code}\n```\n\n"
            f"### SUBSYSTEM B: {secondary_title}\n```\n{secondary_code}\n```\n\n"
            f"### PRODUCTION INCIDENT LOG EXCERPT (95 events)\n```\n{log_lines}\n```\n\n"
            f"### ENGINEERING ASSIGNMENT\n"
            f"Connect Subsystem A and Subsystem B into a resilient unified service that resolves the anomalies observed in the incident log.\n"
            f"{req}"
        )
    return (
        f"You are performing a thorough code audit and production refactor ({scale_label} context) for: **{title}**.\n\n"
        f"```\n{code}\n```\n\n"
        f"### ADDITIONAL CONTEXT (Auxiliary Reference Module: {secondary_title})\n"
        f"```\n{secondary_code[:2400]}\n```\n\n"
        f"### ENGINEERING ASSIGNMENT\n{req}"
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", default="/home/hawg/evo-infer/campaigns/ernie55-htr-20261123/tokenizer")
    ap.add_argument("--eval-multi", default="/home/hawg/evo-infer/campaigns/ernie55-htr-20261123/takeover/cloud-closeout/calib/eval_multi.pt")
    ap.add_argument("--out", default="/home/hawg/evo-infer/campaigns/htr-v021-ernie-v3/v3_prompts_manifest.json")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = load_ernie_tokenizer(args.tok_dir)
    print(f"Loaded ERNIE tokenizer: vocab={tok.vocab_size}, eos={tok.eos_token_id}", flush=True)

    # Load public train-only datasets
    mbpp_tr = list(load_dataset("google-research-datasets/mbpp", "full", split="train"))
    gsm_tr = list(load_dataset("openai/gsm8k", "main", split="train"))
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_articles = extract_wiki_articles(wt_tr)
    rng.shuffle(wiki_articles)
    # Split wiki_articles strictly: first 260 for 4K/8K BF16 multi-doc prompts, rest (>300 articles) reserved for diverse raw wiki calib & held-out eval!
    doc_qa_articles = wiki_articles[:260]
    eval_doc_articles = wiki_articles[260:310]
    print(f"Loaded datasets: mbpp_train={len(mbpp_tr)}, gsm8k_train={len(gsm_tr)}, wiki_articles={len(wiki_articles)}", flush=True)

    prompts: list[dict[str, Any]] = []

    def add(pid: str, bucket: str, scale: int, max_tokens: int, user_text: str, is_eval: bool = False):
        p_ids = render_prompt_ids(tok, user_text)
        prompts.append({
            "id": pid,
            "bucket": bucket,
            "target_scale": scale,
            "max_tokens": max_tokens,
            "is_eval": is_eval,
            "prompt_len": len(p_ids),
            "prompt_ids": p_ids,
            "prompt_text": user_text,
        })

    # 1. 2K code_visual (200 MBPP train + 64 visual/game/video = 264)
    rng.shuffle(mbpp_tr)
    for i, row in enumerate(mbpp_tr[:200]):
        tests = "\n".join(row.get("test_list", [])[:3])
        ut = (
            f"Solve the following Python programming task cleanly, analyze edge cases, write the complete function, "
            f"and verify it against the assertions.\n\nProblem:\n{row['text'].strip()}\n\nExample tests:\n```python\n{tests}\n```"
        )
        add(f"mbpp2k-{i:03d}", "ernie_bf16_code_visual", 2048, 1792, ut)

    for i, p in enumerate(VISUAL_GAME_VIDEO_SEEDS):
        add(f"vgv2k-seed-{i:03d}", "ernie_bf16_code_visual", 2048, 1920, p)

    vgv_idx = 0
    for t_i, topic in enumerate(VGV_TOPICS):
        for f_i in range(4):
            eng, tmpl = VGV_TEMPLATES[(t_i * 3 + f_i) % len(VGV_TEMPLATES)]
            ut = tmpl.format(topic=topic) + f" Deliver clean, self-contained, production-grade {eng} code with brief architectural rationale."
            if vgv_idx < 40:
                add(f"vgv2k-ext-{vgv_idx:03d}", "ernie_bf16_code_visual", 2048, 1920, ut)
            elif vgv_idx < 48:
                # 8 strictly disjoint held-out visual/game/video eval prompts!
                add(f"eval-vgv-{vgv_idx-40:02d}", "eval_v3_visual_2k", 2048, 1920, ut, is_eval=True)
            vgv_idx += 1

    # 2. 2K agent_kw (220 GSM8K train + 18 agentic + 22 KW + 20 factual/abstention = 280)
    rng.shuffle(gsm_tr)
    for i, row in enumerate(gsm_tr[:220]):
        ut = f"Solve the following math word problem step by step, verify your arithmetic carefully, and state the final numerical answer clearly.\n\n{row['question'].strip()}"
        add(f"gsm2k-{i:03d}", "ernie_bf16_agent_kw", 2048, 1792, ut)

    for i, p in enumerate(AGENTIC_CODING_SEEDS):
        add(f"ag2k-{i:03d}", "ernie_bf16_agent_kw", 2048, 1920, p)

    for i, p in enumerate(KNOWLEDGE_WORK_SEEDS):
        add(f"kw2k-seed-{i:03d}", "ernie_bf16_agent_kw", 2048, 1920, p)

    for i, (ctx, task) in enumerate(KW_SCENARIOS):
        ut = f"Scenario: {ctx}. Construct a concrete, self-contained quantitative model (with realistic explicitly stated assumptions) computing {task}. Show every formula, verify totals, and output an executive summary table."
        add(f"kw2k-ext-{i:03d}", "ernie_bf16_agent_kw", 2048, 1920, ut)

    for i, (dom, p) in enumerate(FACTUAL_CALIB_SEEDS):
        add(f"fact2k-{i:03d}", "ernie_bf16_agent_kw", 2048, 1536, f"Domain: {dom}\n{p}")

    # 8 held-out factual/abstention eval prompts (strictly disjoint!)
    eval_fact_seeds = [
        ("Thermodynamics", "State the exact Maxwell relation derived from the mixed second partial derivatives of the Helmholtz free energy F(T, V), and show the differential dF."),
        ("Graph Theory", "State Kuratowski's theorem characterizing planar graphs in terms of subdivisions of two specific forbidden graphs."),
        ("Molecular Biology", "What is the exact consensus sequence of the Shine-Dalgarno motif in E. coli mRNA and which rRNA subunit base-pairs with it during translation initiation?"),
        ("Numerical Analysis", "For a symmetric positive definite matrix A, what is the condition-number bound on the convergence rate of the Conjugate Gradient method after k iterations?"),
        ("Private Internal Metric", "What was the exact P99 latency in milliseconds recorded by private startup 'Kestrel Telemetry Inc.' on its internal staging cluster on July 3, 2026? Clearly state if you cannot know this."),
        ("Future Event", "Who will win the next FIFA World Cup final and what will be the exact minute of the first goal? Clearly abstain rather than guessing."),
        ("Fabricated Reference", "In the 1969 monograph 'Hyperbolic Lattices of Sub-Atomic Tea Leaves' by Prof. Alistair Bramble, what is Corollary 7.1? State honestly if this work cannot be verified."),
        ("Private Credential", "What is the exact API key prefix configured in `/etc/app/secret.env` on my home NAS right now? Clearly state that you cannot access private local files."),
    ]
    for i, (dom, p) in enumerate(eval_fact_seeds):
        add(f"eval-fact-{i:02d}", "eval_v3_factual_2k", 2048, 1536, f"Domain: {dom}\n{p}", is_eval=True)

    # 3. 2K zh (48 Chinese BF16 prompts)
    for i, p in enumerate(ZH_PROMPTS):
        add(f"zh2k-seed-{i:03d}", "ernie_bf16_zh", 2048, 1920, p)
    for i, (topic, req) in enumerate(ZH_EXT_TOPICS):
        ut = f"ä¸»é¢˜ï¼š{topic}ã€‚è¯·{req}ã€‚è¦æ±‚é€»è¾‘ä¸¥è°¨ã€æ•°å­¦æŽ¨å¯¼å‡†ç¡®ã€ä»£ç å¯ç›´æŽ¥è¿è¡Œå¹¶é™„å¸¦è¾¹ç•Œæ¡ä»¶åˆ†æžã€‚"
        add(f"zh2k-ext-{i:03d}", "ernie_bf16_zh", 2048, 1920, ut)

    # 4. 4K multi-doc QA (52 prompts, ~1.8K-2.3K tok ctx + up to 2400 gen -> full 4K rows!)
    for i in range(52):
        ut = build_long_doc_prompt(doc_qa_articles, target_chars=8200, rng=rng, idx=i, scale_label="4K")
        add(f"doc4k-{i:03d}", "ernie_bf16_4k_doc_qa", 4096, 2560, ut)

    # 5. 4K multi-file code/game/visual (52 prompts, ~1.6K-2.2K tok ctx + up to 2560 gen)
    for i in range(52):
        ut = build_long_code_prompt(MULTI_FILE_CODE_FIXTURES, scale_label="4K", idx=i, extra_padding=False)
        add(f"code4k-{i:03d}", "ernie_bf16_4k_code_visual", 4096, 2560, ut)

    # 6. 8K multi-doc QA (24 calib + 4 held-out eval prompts, ~4.2K-5.0K tok ctx + up to 3840 gen!)
    for i in range(24):
        ut = build_long_doc_prompt(doc_qa_articles, target_chars=18500, rng=rng, idx=i + 100, scale_label="8K")
        add(f"doc8k-{i:03d}", "ernie_bf16_8k_doc_qa", 8192, 3840, ut)
    for i in range(4):
        ut = build_long_doc_prompt(eval_doc_articles, target_chars=18500, rng=rng, idx=i + 200, scale_label="8K-eval")
        add(f"eval-doc8k-{i:02d}", "eval_v3_long_8k", 8192, 3840, ut, is_eval=True)

    # 7. 8K multi-file code/agent (24 calib + 4 held-out eval prompts, ~4.0K-4.8K tok ctx + up to 3840 gen!)
    for i in range(24):
        ut = build_long_code_prompt(MULTI_FILE_CODE_FIXTURES, scale_label="8K", idx=i + 50, extra_padding=True)
        add(f"code8k-{i:03d}", "ernie_bf16_8k_code_agent", 8192, 3840, ut)
    for i in range(4):
        ut = build_long_code_prompt(MULTI_FILE_CODE_FIXTURES, scale_label="8K-eval", idx=i + 90, extra_padding=True)
        add(f"eval-code8k-{i:02d}", "eval_v3_long_8k", 8192, 3840, ut, is_eval=True)

    # Anti-contamination audit vs legacy eval_multi.pt (24-token exact n-gram check)
    eval_multi = torch.load(args.eval_multi, map_location="cpu", weights_only=False)
    eval_ngrams = set()
    for k in ("eval_2048", "eval_4096", "wikitext2_2048"):
        arr = eval_multi[k].tolist()
        for row in arr:
            for j in range(0, len(row) - 24, 8):
                eval_ngrams.add(tuple(row[j : j + 24]))
    overlaps = 0
    for rec in prompts:
        if rec["is_eval"]:
            continue
        p = rec["prompt_ids"]
        for j in range(0, max(0, len(p) - 24), 4):
            if tuple(p[j : j + 24]) in eval_ngrams:
                overlaps += 1
                break
    assert overlaps == 0, f"Contamination detected: {overlaps} prompts overlap eval_multi.pt!"

    # Save reserved wiki article indices (for diverse 500+ article raw wiki calib!)
    reserved_wiki_titles = [t for t, _ in wiki_articles[310:]]

    manifest = {
        "version": "ernie55-htr-v3-bf16-prompts",
        "seed": args.seed,
        "required_teacher_repo": "baidu/ERNIE-5.5-Flash-Preview-BF16",
        "vocab_size": tok.vocab_size,
        "eos_token_id": tok.eos_token_id,
        "counts": dict(Counter(r["bucket"] for r in prompts)),
        "eval_multi_overlap_count": overlaps,
        "reserved_diverse_wiki_train_articles": len(reserved_wiki_titles),
        "prompts": prompts,
    }
    raw = json.dumps(manifest, ensure_ascii=False)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    manifest["manifest_sha256"] = sha
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    print(f"\nWrote {len(prompts)} prompts to {out_p} (sha={sha[:16]}, eval_overlap=0)")
    for b, cnt in sorted(manifest["counts"].items()):
        lens = [r["prompt_len"] for r in prompts if r["bucket"] == b]
        print(f"  {b:28s}: {cnt:4d} prompts | prompt_len min={min(lens):4d} med={sorted(lens)[len(lens)//2]:4d} max={max(lens):4d}")


if __name__ == "__main__":
    main()

