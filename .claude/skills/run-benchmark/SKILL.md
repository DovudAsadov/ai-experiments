---
name: run-benchmark
description: Use when producing ANY inference performance number — baseline, an optimization variant, or a framework candidate. Enforces the fixed-input, warmed-GPU, multi-run, batch-swept measurement protocol so numbers are reproducible and comparable.
---

# Run Benchmark

## Overview

A performance number is only real if it is **reproducible and apples-to-apples**. This
skill is the §5 protocol from `CLAUDE.md` made mandatory: same inputs, warm GPU, discard
the cold run, report tails not just averages. A one-off number is a hypothesis, not a
result.

## When to use

- Capturing the baseline (iteration 0).
- Measuring any optimization variant before keeping or reverting it.
- Any framework candidate in a `framework-bakeoff`.

If you're about to report a speed number you didn't generate this way, stop and use this.

## The protocol (non-negotiable)

1. **Fixed input set** — one representative set, held **identical** across every batch
   size, every variant, every framework. Change the inputs and the comparison is void.
2. **Warm the GPU** before timing; lock clocks if possible (`nvidia-smi -lgc`). Record
   driver/CUDA/framework versions and the seed.
3. **Sweep batch / concurrency** `B ∈ {1, 2, 4, 8, 16, 32, …}`, submitting `B` requests
   **concurrently as one batch**. Increase until OOM, a latency-SLO breach, or a
   throughput plateau.
4. **Per batch size: run the full batch 6 times, DISCARD run #1** (cold start lies), and
   report the **median and p95** over the remaining 5.
5. **Record per run:** TTFT, time-to-first-packet/audio, E2E latency (p50/p95 per
   request), total/inference time, throughput (aggregated over the batch), RTF (for
   audio/video), GPU utilization, peak VRAM, and achieved-vs-requested batch size.
6. **Emit a results table** — rows = batch sizes, columns = metrics.
7. **Sanity-check correctness** end-to-end *before* trusting any timing (right output, no
   silent errors).

## Reproducibility checklist

- [ ] Same fixed input set as the baseline
- [ ] GPU warmed; clocks locked if supported
- [ ] Seed fixed; versions pinned and recorded
- [ ] 6 runs per batch size, run #1 discarded
- [ ] Median **and** p95 reported (not just average)
- [ ] Latency (per request) and throughput (aggregate) reported separately
- [ ] Correctness verified against the reference output
- [ ] The whole thing is a committed, re-runnable script

## Metric definitions (use exactly these)

- **TTFT** — submit → first generated unit.
- **Time-to-first-packet/audio** — submit → first streamed chunk.
- **E2E latency** — submit → last unit; report p50/p95.
- **Throughput** — total output units ÷ wall-clock, aggregated over the batch.
- **RTF** — compute time ÷ produced-media seconds (`<1` = faster than real-time).
- **Goodput** — throughput counting only requests that met the SLO.
- **Batch efficiency** — achieved batch size vs requested.

## Common mistakes

- **Reporting the average only** — tails matter; report median + p95.
- **Keeping the cold run** — run #1 inflates everything; discard it.
- **Letting inputs drift between variants** — the #1 way to produce a fake speedup.
- **Timing before checking correctness** — a fast wrong answer is not a result.
- **Eyeballing a single run** — reproduce surprising results ≥2× under a stated variance.
