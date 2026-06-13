---
name: profile-bottleneck
description: Use before any optimization, to decide what to do next — picks the right profiler (nsys/ncu/torch.profiler/py-spy/framework metrics), reads the result, classifies the dominant cost, and maps it to the ladder rung that addresses it. Profile before you optimize.
---

# Profile the Bottleneck

## Overview

**Never optimize an op you haven't proven is the bottleneck.** Optimizing something that
isn't dominant is wasted effort and a lie about progress. This skill turns "where does
time go?" into the right profiler, then maps the answer to the rung that helps. The
profile — not a hunch — chooses the next move.

## When to use

- Before picking any optimization rung.
- After every accepted change — the bottleneck **moves**; re-profile the new best config
  and find the NEW dominant cost. Never assume where it went; measure.

## Pick the profiler by the question

| Question | Tool |
|----------|------|
| Where does wall-time go? host vs device, gaps, serialization, launch overhead? | `nsys` (system timeline) |
| Is this one kernel compute- or memory-bound? occupancy? roofline? | `ncu` (Nsight Compute) |
| Which PyTorch op dominates? | `torch.profiler` |
| Is the bottleneck actually Python on the host? | `py-spy` |
| Utilization / memory / power / clocks over time? | `nvidia-smi dmon` / DCGM |
| Did batching/scheduling engage? | the framework's own profiler/metrics |

Start at the **system level** (`nsys`) to find *where* time goes, then drill into a
specific kernel (`ncu`) only once you know which one matters.

## Classify the dominant cost → rung that helps

| Bottleneck (from the profile) | Symptom | Ladder rung |
|-------------------------------|---------|-------------|
| Memory-bandwidth-bound | kernel below roofline, high memory traffic | quantization, fusion, data layout (C, B) |
| Compute-bound near roofline | high util, near peak FLOPs | tensor cores / lower precision; may be near-optimal (C) |
| Kernel-launch-overhead-bound | many tiny kernels, gaps between them | CUDA graphs, fusion, `torch.compile` (B) |
| Host-bound | GPU idle waiting on CPU/Python | async, overlap, move work off critical path, batching (F, D) |
| Communication-bound (multi-GPU) | time in NCCL/collectives | parallelism strategy, NCCL tuning, overlap (E) |

## Procedure

1. Profile the **current best** config with the tool matching your question.
2. Name the **single dominant cost** and **why** it's expensive (big GEMM, attention,
   conv, autoregressive loop, Python on the hot path…). State it as fact + the artifact.
3. Map it to a rung above. If the next ladder rung you were about to try doesn't address
   the measured bottleneck, **skip it and say so**.
4. Form a testable hypothesis ("fusing the snake activation should cut Y ms because nsys
   shows it's Z% of GPU time") and hand off to implement → `run-benchmark`.

## Common mistakes

- **Optimizing by reputation** ("quantization always helps") instead of by profile.
- **Stopping at `nsys`** when the real question was per-kernel (need `ncu`), or drilling
  into `ncu` before knowing which kernel matters.
- **Not re-profiling after a win** — the bottleneck has moved; the old profile is stale.
- **Calling something the bottleneck without the artifact** — hypothesis ≠ fact until a
  trace shows it (`CLAUDE.md` §9).
