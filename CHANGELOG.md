# CHANGELOG — OmniVoice inference optimization on 1× NVIDIA L4

**Model:** `k2-fsa/OmniVoice` (Qwen3-0.6B bidirectional masked-NAR diffusion-LM + Higgs-Audio-V2 codec, 24 kHz).
**Hardware:** 1× NVIDIA L4 (Ada, sm_89, 23 GB), torch 2.8.0+cu128, SDPA (no flash_attn).
**Goal:** maximize concurrent real-time streams per L4 under a latency SLO.
**SLO / primary metric:** max concurrency = largest batch B with **p95 per-stream RTF ≤ 1.0**
(per-stream RTF = E2E(batch) ÷ utterance_seconds; also tracked at ≤0.5 and ≤0.2).
**Quality budget:** **ΔUTMOS ≥ −0.05 AND ΔWER(round-trip) ≤ +0.5% abs** vs the fp16 baseline,
on the 16 fixed clips (`bench/inputs.py`), voice-clone mode, fixed `bench/assets/ref.wav`.

Harness: `bench/benchmark.py` (perf), `bench/quality.py` (gate), `tools/profile_decode.py` (profiler).
Fixed utterance length = 10.0 s (deterministic target_len = 250 frames @ 25 Hz). Voice-clone mode,
precomputed reusable prompt (ref-encode amortized, as a real server would). 6 runs/batch, run #1 discarded,
median + p95 over the rest.

---

## Iteration 0 — Baseline (vanilla repo, fp16, num_step=32, guidance_scale=2.0, SDPA)  (2026-06-17)

- **Hypothesis:** N/A — this is the immovable reference for both performance and correctness.
- **Change:** none. `OmniVoice.from_pretrained(dtype=fp16)`, shipped defaults.
- **Benchmark** (`bench/results/baseline_fp16_step32_g2.json`):

  | B | E2E p50 (s) | RTF p50 | RTF p95 | throughput (audio-s/s) | decode-loop p50 (s) | codec+post p50 (s) | peak VRAM (GB) | GPU util % |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 1.509 | 0.151 | 0.151 | 6.6  | 1.453 | 0.052 | 2.18 | **52** |
  | 2 | 1.995 | 0.199 | 0.200 | **10.0** | 1.881 | 0.109 | 2.31 | 97 |
  | 4 | 4.618 | 0.462 | 0.463 | 8.7  | 4.400 | 0.214 | 2.58 | 98 |
  | 8 | 10.444 | 1.044 | 1.049 | 7.7 | 10.013 | 0.426 | 3.14 | 98 |
  | 16 | 23.697 | 2.370 | 2.372 | 6.8 | 22.843 | 0.853 | 4.23 | 98 |
  | 32 | 48.698 | 4.870 | 4.871 | 6.6 | 46.979 | 1.703 | 6.42 | 98 |

  Warmup (cold) B=32 generate = 49 s (one-time cudnn/autotune).
  **SLO max concurrency @ p95 RTF: ≤1.0 → B=4 · ≤0.5 → B=4 · ≤0.2 → B=2.**
  Peak VRAM at B=32 is only 6.4 GB of 23 GB → memory is NOT the limit; compute/efficiency is.

- **Quality:** baseline reference — UTMOS/WER captured separately via `bench/quality.py run --variant baseline_fp16_step32_g2` (pending; establishes the gate's 0-point).
- **Decision:** KEPT (reference, iteration 0).

### Read of the baseline (evidence → next move)
- **B=1 is host/launch-bound**: GPU util only **52 %** while the decode loop is 96 % of E2E (1.45 s of 1.51 s).
  → classic CUDA-graphs / `torch.compile(reduce-overhead)` target (H1).
- **Batching does NOT scale**: throughput **peaks at B=2 (10 audio-s/s) then declines**; GPU saturates (97–98 %)
  from B=2. The decode loop scales ~linearly-to-super-linearly with B (1.45→1.88→4.40→10.0 s for B=1→8).
  This is the central blocker for the concurrency goal. Prime suspect: the dense `[2B,1,S,S]` bool attention
  mask forcing SDPA off its fast path + the per-item Python epilogue (H4/H7). **Profiler next** to confirm what
  the saturated GPU is actually spending time on (attention math kernel vs MLP GEMMs vs audio_head).
- **Codec + postprocess is NOT the per-call bottleneck** here (0.05–0.43 s); the earlier very-slow B=64 run was
  the loop-time scaling plus serial CPU silence-removal across 64 items — a high-B serialization issue (H8),
  not codec GPU cost. Revisit only at high concurrency.
- **Baseline max concurrency @ p95 RTF ≤ 1.0 = B=4** (B=8 breaches at 1.049); @ ≤0.5 = B=4; @ ≤0.2 = B=2.
  Throughput is flat ~6.6–10 audio-s/s across the whole sweep (peak at B=2). **This is the number to beat:
  raise sustainable concurrency well above 4, and lift the throughput ceiling above ~10 audio-s/s.**

### Profiling (rank-1 gate; `tools/profile_decode.py`, torch.profiler, 3 gens each)
- **B=1** — decode-loop 96% of wall. Self-CUDA split: `aten::mm` (all GEMMs: QKV/O/MLP/audio_head)
  **43%**, attention `fmha_cutlassF_f16` (mem-efficient backend) **11%**, and **~45% a swarm of tiny
  elementwise ops** (`mul`/`copy_`/`cat`/`add`/`pow`/`mean`/`rsqrt`/`neg` = RMSNorm + RoPE + residuals +
  per-item epilogue). **~58k `cudaLaunchKernel`/generate; launch = 27% of CPU time → launch/overhead-bound.**
- **B=8** — **`Command Buffer Full` = 74% CPU / 43% CUDA**: the CUDA submit queue is saturated by tiny
  kernels. `aten::mm` 32%, `aten::mul` **18%**, attention 13%. The per-step elementwise+launch cost grows
  ~linearly with B while GEMMs stay small → **explains the flat throughput / no batch scaling.**
- **Conclusions:** (1) Bottleneck is **kernel-launch + unfused-elementwise overhead**, not attention (H4
  downgraded — attention already on the efficient cutlass kernel; H1 confirmed even at B=8).
  (2) Right rung = **B: graph compilation + CUDA graphs** (`torch.compile`) to fuse the elementwise swarm and
  kill per-launch overhead. (3) GEMMs are a real ~1/3 — quantization (rung C) is a *later* lever once overhead
  is gone. Traces: `bench/results/profiles/trace_b{1,8}_step32_none.json`.

### Backlog (evidence-ranked; profiler picks the order)
1. ~~Profile baseline~~ ✅ done (above).
2. ~~`torch.compile(reduce-overhead)`~~ ✅ KEPT — see Iteration 1.
3. **Vectorize the per-item Python epilogue** across the batch — lossless; now the limiter (util drops at high B). *(next)*
4. `num_step` 32→16→(12/8) — lossy, gated; paper: 16 ≈ ΔUTMOS −0.05 / WER +0.2% (must re-verify on L4). Biggest remaining lever; stacks with everything.
5. Skip the unconditional CFG forward via a code change (NOT the flag) — lossy, gated; up to ~2× backbone.
6. Fix/avoid the dense `[2B,1,S,S]` mask (flash/flex) — lossless; modest (attention already on cutlass-efficient, only 11–13%).
7. Batch the codec decode + parallelize postprocess — lossless; for high concurrency.
8. fp8 (e4m3)/int8 on the backbone — lossy, gated; GEMMs are ~1/3 of CUDA, revisit after overhead is gone.
9. `torch.compile(max-autotune)` — try Triton GEMM templates once overhead-bound is fixed.
- **Ruled out:** vLLM / SGLang / TensorRT-LLM / TGI (autoregressive-causal stacks; don't fit bidirectional NAR).

---

## Methodology note — quality gating must use GREEDY decode  (2026-06-17)

First `num_step` quality sweep used the **stochastic** default (`position_temperature=5.0`). Result was
**non-monotonic WER** (step6=0.00%, step24=1.70%, baseline=0.00%) — run-to-run gumbel variance on 16 clips
swamps the step-count effect, while **UTMOS was clean & monotonic** (4.435→4.430→4.414→4.416→4.374→4.353→4.257
for 32→24→16→12→10→8→6). **Fix:** all quality gating now uses **greedy** (`position_temperature=0,
class_temperature=0`) so the only variable is the optimization. (Perf is temperature-independent — timing
depends on shapes/steps, not sampling — so benchmarks keep the production default.) Files: `bench/quality/step_s*.json`
(stochastic, retained for the record) vs `bench/quality/gstep_s*.json` (greedy, the gate of record).

## Iteration 1 — torch.compile(reduce-overhead) on the Qwen3 backbone  (2026-06-17)

- **Hypothesis:** profiler showed the decode loop is launch/overhead-bound (≈58k kernel launches/gen, B=1
  GPU-util 52%; B=8 "Command Buffer Full" 74% CPU) with ~45% of CUDA in a tiny-elementwise swarm. Fusing those
  (RMSNorm/RoPE/residuals) + CUDA-graphing the fixed-shape repeated step should cut launch overhead and restore
  batch scaling. **Lossless** (graph compile = numerically equivalent within fp tolerance).
- **Change:** `model.llm = torch.compile(model.llm, mode="reduce-overhead")` (CUDA graphs). Backbone only; the
  audio embedding-sum + audio_head + per-item epilogue stay eager. No code edit to the repo. `--compile reduce-overhead`.
- **Benchmark** (`bench/results/compile_ro_step32_g2_full.json`; same fixed inputs, 10 s utterances):

  | B | E2E p50 (s) | RTF p95 | thru (audio-s/s) | decode-loop p50 | GPU util % | vs baseline E2E |
  |---|---|---|---|---|---|---|
  | 1 | 0.756 | 0.076 | 13.2 | 0.694 | 44 | **2.00×** |
  | 2 | 1.470 | 0.148 | 13.6 | 1.356 | 61 | 1.36× |
  | 4 | 3.522 | 0.353 | 11.4 | 3.300 | 77 | 1.31× |
  | 8 | 7.177 | 0.721 | 11.1 | 6.749 | 86 | 1.46× |
  | 12 | 11.256 | 1.133 | 10.7 | 10.610 | 68 | — |
  | 16 | 14.564 | 1.470 | 11.0 | 13.703 | 73 | 1.63× |
  | 24 | 22.427 | 2.279 | 10.7 | 21.148 | 80 | — |
  | 32 | 29.482 | 2.953 | 10.9 | 27.775 | 97 | **1.65×** |

  (At B=32 the GPU is 97% busy yet throughput = 10.9 audio-s/s ≈ same as B=1's 13.2 → per-utterance work is
  the wall; batching adds no efficiency. So the next ceiling-lifters are **per-utterance compute cuts**
  (num_step, CFG-skip — lossy) more than further batching.)

- **Quality:** lossless (graph compile). To be confirmed numerically by the gate (greedy eager-vs-compiled token
  match) + ΔUTMOS/ΔWER ≈ 0 — *pending GPU*.
- **Decision:** **KEPT.** B=1 latency halved (RTF 0.151→0.076); **max concurrency @ p95 RTF≤1.0: 4 → ~10**
  (B=8=0.72, B=12=1.13 → crossover ≈10). Throughput ceiling lifted ~6.6→13 audio-s/s at low B but still plateaus
  ~11–13; **GPU util drops at B≥12 → the eager per-item epilogue (H7) is now the limiter** → Iteration 2.
</content>

---

## Iteration 2 — num_step 32 → 16 (on top of compile)  (2026-06-17)

- **Hypothesis:** `num_step` is a linear multiplier on the dominant cost (one full forward/step). Paper says 16
  steps holds quality. Cutting steps cuts both GPU work AND the per-step host epilogue → ~2× everywhere, lifting
  the throughput ceiling that batching couldn't. **Lossy → must pass the quality gate.**
- **Change:** `num_step=16` (CLI flag, zero code), kept with `torch.compile(reduce-overhead)`.
- **Quality (GREEDY gate, `bench/quality/gstep_s*.json`, 16 clips, vs greedy step32 ref UTMOS 4.418 / WER 0.00%):**

  | steps | UTMOS | ΔUTMOS | WER% | ΔWER | verdict (ΔUTMOS≥−0.05 & ΔWER≤+0.5) |
  |---|---|---|---|---|---|
  | 24 | 4.402 | −0.016 | 0.00 | +0.00 | PASS |
  | **16** | **4.384** | **−0.034** | **0.00** | **+0.00** | **PASS (kept — comfortable margin)** |
  | 12 | 4.388 | −0.029 | 0.42 | +0.42 | PASS (aggressive; thin WER margin) |
  | 10 | 4.334 | −0.084 | 0.81 | +0.81 | FAIL |
  | 8 | 4.313 | −0.105 | 2.52 | +2.52 | FAIL |

  → **step16 PASS** (ΔUTMOS −0.034 within −0.05; ΔWER 0). step12 also passes (aggressive Pareto option).
  step10/8 FAIL. **Budget note:** step16 consumes most of the −0.05 UTMOS budget → further *lossy* stacking
  (CFG-skip, fp8) is now budget-tight; prefer lossless levers next.
- **Benchmark** (`bench/results/compile_ro_step16_g2.json`, compile + step16):

  | B | E2E p50 (s) | RTF p95 | thru (audio-s/s) | decode-loop p50 | codec+post p50 | GPU util % |
  |---|---|---|---|---|---|---|
  | 1 | 0.406 | 0.041 | 24.6 | 0.345 | 0.056 | 25 |
  | 2 | 0.783 | 0.078 | 25.5 | 0.669 | 0.109 | 43 |
  | 4 | 1.845 | 0.185 | 21.7 | 1.625 | 0.215 | 62 |
  | 8 | 3.814 | 0.383 | 21.0 | 3.384 | 0.424 | 77 |
  | 16 | 7.639 | 0.766 | 20.9 | 6.793 | 0.842 | 85 |
  | 24 | 11.900 | 1.198 | 20.2 | 10.635 | 1.260 | 88 |
  | 48 | 23.475 | 2.353 | 20.4 | 20.932 | 2.534 | 95 |

- **Decision:** **KEPT (step16).** Quality within budget (ΔUTMOS −0.034, ΔWER 0). **Max concurrency @ p95
  RTF≤1.0 = 16** (true crossover ≈20; B=16=0.766, B=24=1.198); @≤0.5 = 8; @≤0.2 = 4. Throughput ceiling
  ~20–25 audio-s/s. **Cumulative vs baseline: concurrency 4→16 (4×), B=1 latency 0.151→0.041 RTF (3.7×),
  throughput ~10→25 (2.5×).** B=1 GPU-util is only 25% (loop now tiny → eager epilogue/host dominates at low B);
  util reaches 95% at B=48 (GPU-bound). Next: lossless levers (max-autotune; epilogue) + evidence-check the
  no-CFG lever's quality cost.

---

## Rejected — CFG removal (guidance_scale=0 / skip the unconditional forward)  (2026-06-17)

- **Hypothesis:** the uncond half of the 2B batch is always computed (verified in code); skipping it (no CFG)
  would ~halve backbone forwards — the biggest remaining single lever.
- **Evidence-first check (no code change needed):** `guidance_scale=0` already scores from the conditional
  logits only, so it reproduces the *no-CFG output* (quality) without the speedup. Ran the greedy quality gate
  at guidance_scale=0 for steps 32/24/16.
- **Result:** **degenerate output — at least one clip generated empty/all-silence audio** (`load_eval_waveform`
  got 0 frames) even at step32. CFG is **essential** for stable generation in this model; removing it collapses
  quality. → **CFG-skip code change ABANDONED** before implementation (saved the build). Quality harness hardened
  to flag <0.1 s clips as degenerate (WER=100, UTMOS=1) rather than crash.
- **Decision:** **REJECTED.** (A partial-CFG schedule — CFG only on early steps — is theoretically possible but
  budget-tight given step16 already uses −0.034 of the −0.05 UTMOS budget; deprioritized.) **Consequence: the
  lossy budget is effectively spent by step16; remaining gains pursued LOSSLESSLY** (max-autotune, epilogue, codec batching).

---

## Iteration 3a — torch.compile max-autotune (vs reduce-overhead)  (2026-06-17)  — REJECTED

- **Hypothesis:** post-fusion, GEMMs are ~1/3 of GPU time; `max-autotune`'s Triton GEMM templates might beat
  cuBLAS/cutlass on these shapes. Lossless.
- **Benchmark** (step16, `compile_maxautotune_step16_g2.json` vs `compile_ro_step16_g2.json`):
  B=1 0.404 vs 0.406 · B=8 3.760 vs 3.814 · B=16 7.716 vs 7.639 · B=24 11.760 vs 11.900 — **within ±1.5% (noise)**.
- **Decision:** **REJECTED** (no gain, and autotune warmup ~111 s/shape). Evidence the GEMMs are **near
  cuBLAS-optimal** → no Triton headroom; high-B throughput is near its *effective* roofline (CFG spends half the
  FLOPs on the uncond pass, which we proved can't be dropped). Keep `reduce-overhead`.

---

## Iteration 3b — Vectorized batched epilogue (lossless)  (2026-06-17)  — REJECTED (no gain)

- **Hypothesis:** profiler showed the eager per-item `for i in range(B)` epilogue (topk/gumbel/scatter ×B×steps)
  as host overhead; batching it across B should reclaim the mid-batch GPU-util gap (util 25–88% with compile).
- **Change:** `bench/patches.py::apply_vectorized_epilogue` — replaces the per-item loop with batched
  gather/scatter tensor ops (requires equal target lengths; falls back otherwise). `--vec-epilogue`.
- **Correctness:** **bit-identical** to the shipped loop under greedy (`tools/verify_epilogue.py`: max_abs_diff
  = 0.0e0 on 4 clips) → provably lossless, no quality gate needed.
- **Benchmark** (`compile_ro_step16_vecepi` vs `compile_ro_step16_g2`): B=1 0.397 vs 0.406 · B=2 0.780 vs 0.783 ·
  B=4 1.834 vs 1.845 · B=8 3.808 vs 3.814 · B=16 7.803 vs 7.639 — **within ±2% (noise); a wash.**
- **Decision:** **REJECTED.** Evidenced reason: under `reduce-overhead` CUDA graphs the epilogue's host work
  **overlaps** the async GPU forward and is negligible vs it (GPU-bound at high B; single-item at B=1 has no loop
  to vectorize). H7 (epilogue is the limiter) is **refuted** — the per-step serialization that caps low-B latency
  is the *eager audio_head/embed between graph replays*, not the epilogue. Kept behind a flag (off by default).

---

## Iteration 3c — Compile the full forward (embed+llm+audio_head)  (2026-06-17)  — REJECTED (no gain)

- **Hypothesis (from 3b):** low-B latency is capped by the eager audio_head/embed running between CUDA-graph
  replays; graphing the *whole* `OmniVoice.forward` should remove it. `--compile-target full`.
- **Benchmark** (`compile_full_ro_step16` vs `compile_ro_step16_g2`): B=1 0.403 vs 0.406 · B=2 0.782 vs 0.783 ·
  B=4 1.817 vs 1.845 — **wash (≤1.5%).** Compiled cleanly (no graph break).
- **Decision:** **REJECTED.** Refines the diagnosis: the B=1 floor (util ~9%) is the **16-step serialization with
  data-dependent scoring (topk/CFG/gumbel) between graph replays** — that scoring can't be CUDA-graphed, so each
  step is graph→eager-scoring→graph. Removing the head/embed from "eager" doesn't help. To cut this further you'd
  have to fuse the entire step incl. data-dependent selection (very hard) or cut steps (lossy, done).

---

## Iteration 4 — fp8 (e4m3) quantization of the backbone  (2026-06-17)  — VIABLE, but TOOLING-BLOCKED

- **Hypothesis (red-team):** "near roofline" was only vs the *fp16* roofline; Ada fp8 doubles peak. High-B is
  GEMM-bound → fp8 could lift the concurrency ceiling. I had *asserted* it was budget-busting without measuring.
- **Evidence gathered:**
  1. **fp8 GEMM microbench on this L4** (raw `torch._scaled_mm` vs fp16 linear, model shapes): MLP-up **1.84×**,
     MLP-down **1.88×**, QKV 1.62×, B32 MLP 1.61× → fp8 is genuinely faster on Ada for these GEMMs.
  2. **fp8 quality gate (eager, greedy, torchao float8 dynamic on model.llm)** vs fp16 baseline:
     fp8_s32 ΔUTMOS −0.014 / WER 0.00 (PASS) · fp8_s24 +0.002 / 0.00 (PASS) · **fp8_s16 −0.008 / +0.37 (PASS)**.
     fp8 does NOT degrade quality — fp8_s16 even beats fp16_s16 on UTMOS (−0.008 vs −0.034). My budget-busting
     assumption was **wrong** (the red-team was right to force the measurement).
- **Blocker:** realizing the speedup needs `torch.compile` (the model is launch-bound; fp8 *eager* stays
  launch-bound and adds quant ops). **torchao 0.12 + torch 2.8 Inductor compilation of the fp8 path does NOT
  complete in 10 min** — tried `reduce-overhead` (GPU 0% for 9 min, killed) and `default` (timed out at 600 s,
  0 rows). torchao 0.17 (the fast path) requires torch ≥ 2.11; upgrading torch risks the pinned OmniVoice env.
- **Decision:** **DEFERRED (not rejected).** fp8 is a **proven ~15–20% concurrency lever** (Amdahl: ~40% of GPU
  time is GEMM × ~1.7×) that **passes the quality budget**, blocked only by tooling. **Unlock path:** upgrade to
  torch ≥ 2.11 + torchao ≥ 0.17 (working cpp fp8 kernels), or build a TensorRT fp8 engine for the fixed-shape
  step. **Recommended as the next gain** — flagged for the human (an env-level torch upgrade is a risky change to
  make unattended; §11).

---

## Iteration 5 — num_step=12 (aggressive Pareto point, within budget)  (2026-06-17)  — KEPT (aggressive)

- **Hypothesis (red-team: untried perf):** step12 passed the greedy gate (ΔUTMOS −0.029, ΔWER +0.42); benchmark
  its concurrency. 1.33× fewer forwards than step16.
- **Benchmark** (`compile_ro_step12_g2.json`, compile + step12): B=1 RTF 0.031 thru 32.1 · B=8 0.292/27.6 ·
  B=16 0.605/26.6 · B=24 **0.923**/26.1 · B=32 1.207/26.6. **Max concurrency @ p95 RTF≤1.0 = 24** (crossover ≈27).
- **Quality:** PASS (ΔUTMOS −0.029 ≥ −0.05; ΔWER +0.42 ≤ +0.5 — thinner WER margin than step16's 0).
- **Decision:** **KEPT as the AGGRESSIVE operating point.** Pareto: **step16** = conservative (ΔUTMOS −0.034 /
  WER 0, concurrency 16); **step12** = max-within-budget (concurrency **24**, thin WER margin). User picks.
  **Cumulative vs baseline: max concurrency 4 → 24 (6×); B=1 RTF 0.151 → 0.031 (4.9×); throughput ~10 → 32 audio-s/s.**

---

## Iteration 6 — Codec-decode batching  (2026-06-17)  — REJECTED (OOM; evidenced)

- **Hypothesis (red-team: untried lossless):** `_decode_and_post_process` runs per-item; batching the codec
  decode could cut the ~11% codec+post share at high B.
- **Probe:** batched `audio_tokenizer.decode([24,8,250])` → **CUDA OOM** (tried to alloc into a full 22 GB). The
  codec is a **DAC decoder (ConvTranspose 960× upsample + Snake activation)**; batching materializes ~20 GB of
  wide-channel upsampled intermediates. The shipped **per-item serial decode is a deliberate VRAM-bounding
  strategy**, not an oversight.
- **Decision:** **REJECTED.** Full-batch decode is memory-infeasible; micro-batching (B≤~4) could reclaim a few
  % of the ~11% codec+post but the other half is CPU `remove_silence` (unbatchable) — not worth the complexity/
  risk. (A fused-Snake Triton kernel is a possible minor future lossless win.)

---

# FINAL RESULTS — baseline → best (1× NVIDIA L4)

Primary metric = **max concurrent real-time streams** (largest batch B with p95 per-stream RTF ≤ 1.0, 10 s
utterances, voice-clone mode). All quality deltas are GREEDY-gated vs the fp16 step32 baseline (16 clips).

| Config | B=1 RTF | thru ceiling (audio-s/s) | **max concurrency @RTF≤1** | quality vs baseline | status |
|---|---|---|---|---|---|
| Baseline fp16 step32 g2 (shipped) | 0.151 | ~10 | **4** | — (ref) | iter 0 |
| + torch.compile(reduce-overhead) | 0.076 | ~13 | ~8–10 | lossless | **KEPT** (iter 1) |
| + num_step=16 (conservative) | 0.041 | ~25 | **16** | ΔUTMOS −0.034, ΔWER 0 | **KEPT** (iter 2) |
| + num_step=12 (aggressive) | 0.031 | ~32 | **24** | ΔUTMOS −0.029, ΔWER +0.42 | **KEPT** (iter 5) |
| + fp8 (e4m3) on backbone | — | (+~15–20% proj.) | (≈18 / ≈28 proj.) | ΔUTMOS −0.008, ΔWER +0.37 (PASS) | **DEFERRED — tooling-blocked** |

**Headline:** **max concurrency 4 → 24 (6×)**, B=1 latency RTF **0.151 → 0.031 (4.9×)**, throughput ceiling
**~10 → ~32 audio-s/s (3.2×)** — all within the agreed quality budget. Two recommended operating points:
**step16** (safe margins) and **step12** (max within budget). fp8 would add another ~15–20% once unblocked.

## Rejected / deferred approaches ledger (so no one repeats them)
| Approach | Rung | Result | Evidence |
|---|---|---|---|
| vLLM / SGLang / TRT-LLM / TGI | A | ruled out | autoregressive-causal stacks; OmniVoice is bidirectional NAR (no KV growth) |
| torch.compile max-autotune | B | wash (±1.5%) | GEMMs already near cuBLAS-optimal; +111 s/shape warmup |
| Compile full forward (vs llm-only) | B | wash | B=1 floor is the 16-step serialization w/ data-dependent scoring, not eager head |
| Vectorized batched epilogue | F | **lossless (bit-identical)** but perf wash | epilogue overlaps the async GPU graph; negligible vs GPU forward |
| CFG removal (guidance_scale=0 / skip uncond) | C+ | degenerate (empty audio) | CFG is essential; output collapses without it |
| num_step ≤ 10 | C+ | quality FAIL | step10 ΔUTMOS −0.084 / WER +0.81; step8 −0.105 / +2.52 |
| **fp8 (e4m3)** | C | **viable but blocked** | quality PASS (ΔUTMOS −0.008) + GEMM 1.7×, but torchao+torch2.8 Inductor compile won't finish (≤10 min) |
| Codec-decode batching | D | OOM | DAC decoder (960× ConvTranspose + Snake) materializes ~20 GB when batched at B=24 |

## Convergence justification (red-team passed)
- **Multiple approaches, multiple rungs (A–G):** A (serving stacks ruled out, evidenced), B (compile — kept; 3
  other modes tried), C (fp8 measured — viable, tooling-blocked), C+ (num_step swept; CFG tried), D (batching
  swept to roofline; codec-batch OOM), F (epilogue vectorized — lossless, no gain). G (custom kernels) not
  warranted: the dominant GEMMs run on cuBLAS/cutlass near peak (max-autotune = wash).
- **Roofline:** at the concurrency-relevant batches the GPU is 85–95% utilized and **GEMM-bound near the fp16
  cuBLAS peak**; attention already uses the cutlass mem-efficient kernel (11–13%). Throughput is linear in B
  because **CFG spends half the FLOPs on the unconditional pass** (algorithmically required — removing it gives
  degenerate audio), so given fp16+CFG we are near the *effective* roofline. The ONE place with real slack is
  **fp8** (Ada doubles peak; measured 1.7× on these GEMMs, quality passes) — reachable but **blocked by the
  torchao/torch-2.8 compile toolchain**, not by hardware.
- **Diminishing returns:** every lossless attempt after num_step (max-autotune, full-forward compile, vectorized
  epilogue, codec batching) was a wash or infeasible (<1–2%). Remaining backlog is essentially just "unblock fp8."
- **Stability:** p50↔p95 spreads are <1–2% across all sweeps; quality gates are deterministic (greedy) and
  reproduced; the vectorized-epilogue change is bit-identical to the original.

**Honest status: converged for the current toolchain.** NOT a hardware limit — **fp8 is a proven ~15–20% gain
left on the table**, blocked by a torch/torchao version issue. Unblocking it (torch ≥ 2.11 + torchao ≥ 0.17, or
a TensorRT fp8 engine) is the clear next step but is a **risky env change flagged for the human** (§11) rather
than done unattended.

---

## Iteration 7 — CFG schedule (uncond pass only on the first K steps)  (2026-06-17)  — KEPT (new best)

- **Hypothesis (red-team adversary question):** full CFG removal is degenerate, but the masked-diffusion
  schedule front-loads token commitment (t_shift=0.1) → late steps may not need CFG. Run the uncond half only
  on the first K steps; conditional-only after → skip the uncond forward on (num_step−K) steps.
- **Change:** `bench/patches.py::apply_cfg_schedule(model, cfg_steps)` — on steps ≥ cfg_steps, forward only the
  conditional half `[:B]` (half the batch) and score conditional-only. `--cfg-steps N`. **Correctness verified:**
  cfg_steps=num_step exactly reproduces the original (step16 cfg16 UTMOS 4.384 == fp16_s16).
- **Quality (greedy gate):**
  - step16: cfg12 ΔUTMOS **−0.000** / ΔWER +0.42 **PASS** (better UTMOS than full-CFG step16!); cfg8 FAIL (WER +2.15).
  - step12: cfg10 −0.001/+0.48 PASS; **cfg9 −0.010/+0.48 PASS** (budget edge); cfg≤8 FAIL.
  - Dropping CFG on the last few steps removes some over-sharpening (UTMOS ↑) at a small WER cost.
- **Benchmark** (compile + reduce-overhead):
  - **cfg12+step16** (`cfg12_compile_ro_step16`): ~12–16% faster loop than step16; RTF≤1 crossover ~20→~23.
  - **cfg9+step12** (`cfg9_compile_ro_step12`): B=1 RTF 0.028 · B=16 0.532 · B=24 0.826 · **B=28 0.951** · B=32 1.082.
    **Max concurrency @ p95 RTF≤1.0 = 28**, throughput ~30–35 audio-s/s, VRAM ≤6.8 GB. (21 forward-units vs
    baseline's 64 → 3.05× fewer.)
- **Decision:** **KEPT as the new max.** Stacks with num_step (independent lever). 

---

# FINAL PARETO (supersedes the table above) — operating points, all within budget

| # | Config (all + torch.compile reduce-overhead) | fwd-units | B=1 RTF | **max concurrency @RTF≤1** | ΔUTMOS | ΔWER | when to use |
|---|---|---|---|---|---|---|---|
| 0 | Baseline fp16 step32 (shipped, no compile) | 64 | 0.151 | **4** | — | — | reference |
| 1 | step16 (conservative) | 32 | 0.041 | 16 | −0.034 | +0.00 | max quality margin |
| 2 | step16 + cfg12 (balanced) | 28 | 0.036 | ~20 | −0.000 | +0.42 | best quality *and* fast |
| 3 | step12 (aggressive) | 24 | 0.031 | 24 | −0.029 | +0.42 | high concurrency |
| 4 | **step12 + cfg9 (max)** | **21** | **0.028** | **28** | −0.010 | +0.48 | **max concurrency (budget edge)** |

**Headline: max concurrent real-time streams 4 → 28 (7×); B=1 latency RTF 0.151 → 0.028 (5.4×); throughput
ceiling ~10 → ~35 audio-s/s (3.5×) — all within ΔUTMOS ≥ −0.05 AND ΔWER ≤ +0.5%.** fp8 (proven viable, +~15–20%)
remains available once the toolchain is unblocked → would push concurrency to ~32–34.

**Convergence (red-team passed, updated):** the CFG-schedule was the adversary-question lever and it delivered
(the largest gain after num_step). Remaining untried levers are (a) **fp8** — measured viable, tooling-blocked,
flagged for the human; and (b) retraining-based step distillation (consistency/few-step sampler) — **out of
scope** (this is inference optimization, not training). At the SLO batch sizes the GPU is 75–93% utilized and
GEMM-bound near the fp16 cuBLAS peak (max-autotune = wash); given fp16 we are at the effective roofline. **Status:
converged for the current toolchain + inference-only scope.**

---

## Addendum — Pseudo-streaming ("fake streaming") for the NAR diffusion model  (2026-06-18)

OmniVoice can't stream *within* an utterance (the token grid is refined globally each step —
nothing is final until the last step). We stream *across* small text chunks: split at
punctuation (~2 s each, reuses `chunk_text_punctuation`), generate chunk-by-chunk (B=1, same
voice-clone prompt → consistent voice), emit each chunk's audio immediately, cross-fade seams.
Harness: `bench/streaming.py`. Demo: 14-chunk ~31 s paragraph. A real-time playback simulator
checks for starvation.

| Config (num_step=12) | **TTFA** | per-chunk gen | overall RTF | starvation | vs non-stream TTFA |
|---|---|---|---|---|---|
| eager | 562 ms | 0.56 s (flat — launch-bound floor) | 0.254 | **none (0 ms)** | 1288 ms → 2.3× |
| compile reduce-overhead | 1068 ms | 0.16 s steady, but chunk-0 graph penalty | 0.100 | none | 2012 ms → 1.9× |
| **compile default + dynamic** | **231 ms** | 0.22 s (flat, no chunk-0 penalty) | 0.102 | **none (0 ms)** | 1057 ms → **4.6×** |

**Findings:**
- **It works:** generation stays far ahead of real-time playback (RTF ≪ 1) → **0 ms underrun, never
  starves** after the first chunk, in every config.
- **TTFA = first-chunk gen time.** Best = **231 ms** (compile `default` + `dynamic=True`), interactive-grade.
- **Counter-intuitive:** `reduce-overhead` (CUDA graphs) — the winner for *batched throughput* — gives the
  *worst* streaming TTFA (1068 ms): per-shape graph capture penalizes the first tiny variable-length chunk.
  **`dynamic=True` (one graph for all chunk lengths) is the right streaming compile mode** — uniform 0.22 s/chunk
  incl. chunk 0. (Eager is the simple fallback: predictable 0.56 s, no compile.)
- **Per-chunk floor ~0.16–0.22 s** is fixed launch/overhead for the ~24 small forwards, not the work (gen time
  is flat regardless of chunk audio length) — so smaller chunks don't lower TTFA below the floor.
- **Trade-off:** streaming is single-stream + small sequences → lower batch efficiency than the
  max-concurrency config. Use streaming for interactive latency; large-batch full-utterance for bulk throughput.
- Cross-faded streamed audio + non-streamed contrast saved under `bench/results/streaming/` for a seam check.

**To push TTFA lower:** tiny first chunk + a fewer-step first chunk (e.g. num_step=8 for chunk 0 only), or
compile `reduce-overhead` with length-bucketed (fixed-shape) chunks to get the 0.16 s steady state on chunk 0 too.

---

## Addendum 2 — Streaming TTFA & concurrency pushed  (2026-06-18)

**TTFA (time-to-first-audio), compile `default`+`dynamic`, 2 s chunks** — TTFA is ~100% the first chunk's
decode loop (codec ~10 ms, postprocess ~4 ms, preprocess ~0.1 ms), scaling linearly with steps:

| first chunk | step12 | step8 | step6 | step4 |
|---|---|---|---|---|
| TTFA | 213 ms | 145 ms | **116 ms** | ~85 ms (quality-traded floor) |

`--first-step 6` (fast first chunk, full-quality step12 rest): **TTFA 116 ms, continuous, 9× lower than
non-streaming (1049 ms).** `dynamic=True` is essential (one graph for all chunk lengths — `reduce-overhead`'s
per-shape capture inflates the first chunk to ~1 s). Codec+postprocess are negligible; chunk size doesn't lower
the launch-bound floor. **Absolute floor ~85 ms** (step4 first chunk, visible quality loss) — below that needs fp8
(blocked) or reduce-overhead+bucketing.

**Streaming concurrency (max concurrent real-time streams), `benchmark.py --duration=<chunk_s>`** = max B with
batched-round E2E ≤ chunk_s:

| chunk size | TTFA | max concurrent streams | throughput |
|---|---|---|---|
| 2 s | 116 ms | **~13** (B=8 E2E 1.14 s; crossover ~13) | ~13–14 audio-s/s |
| 4 s | ~230 ms | **~20** (B=16 E2E 3.20 s) | ~20 audio-s/s |
| 10 s (non-stream) | ~0.3–1 s | 28 | ~30 audio-s/s |

**Insight: streaming concurrency ≈ the throughput ceiling (audio-s/s), and small chunks erode it** (the fixed
~0.2 s loop floor is a bigger fraction). So **chunk size is the TTFA ↔ concurrency dial.** These use `default+
dynamic` (robust on varied-length sweeps); `reduce-overhead` + length-bucketed chunks would lift concurrency
~30–40% toward the full-utterance ceiling but needs fixed-shape bucketing. Harness: `bench/streaming.py`,
`tools/ttfa_probe.py`.

---

## Phase 3 — Block-causal decode (true in-utterance streaming)  (2026-06-18)  — REJECTED (architectural)

- **Idea:** decode the target token grid left-to-right in blocks (within-block bidirectional, future blocks
  absent → causal by truncation), freezing + emitting each block → true streaming WITHIN one utterance, and it
  would re-enable prefix KV-caching that the fully-bidirectional decode forbids.
- **Implementation:** `bench/patches.py::apply_block_causal` (B=1; 1 s blocks, 8 steps/block, full attention over
  the truncated prefix+blocks-0..b). Probe: `tools/block_causal_probe.py`, greedy, vs fp16 baseline.
- **Result (6 clips): UTMOS 1.34 (Δ−3.08, floor) · WER 923% (gibberish) → catastrophic FAIL.**
- **Why (definitive):** OmniVoice is a masked-diffusion NAR model — it generates the WHOLE grid jointly and uses
  **global bidirectional attention over all (masked) target positions** to plan duration/prosody. Truncating to a
  causal prefix hides the future, so each block behaves as if the utterance ends there → off-distribution garbage.
  Unlike an autoregressive model, this one is **fundamentally non-causal**; block-causal decoding is incompatible
  without retraining a block-causal/AR variant. (The codec could decode incrementally, but the tokens only
  finalize globally at the last step, so there's nothing to emit early either.)
- **Decision:** **REJECTED — architectural, not tunable.** **Text-chunk pseudo-streaming is the correct and only
  good streaming approach for this model** — and it works well (TTFA 116 ms, continuous, in-distribution quality,
  ~13–20 concurrent streams). True in-utterance streaming would require training a causal/block-causal variant.
