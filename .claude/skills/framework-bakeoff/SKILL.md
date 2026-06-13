---
name: framework-bakeoff
description: Use when choosing or comparing serving runtimes for a model (vLLM, SGLang, TensorRT-LLM, TGI, LMDeploy, ONNX Runtime, Triton, the repo's own path) — runs the candidates in parallel and picks a winner on evidence, not reputation.
---

# Framework Bake-Off

## Overview

Rung A of the optimization ladder says: **try several serving runtimes, don't marry the
first.** Candidates are independent of each other, so benchmark them concurrently and
decide on numbers. One framework being "the popular choice" is a hypothesis, not a result.

## When to use

- Starting Phase 2 and choosing a serving stack.
- A current stack has plateaued and a different runtime might fit the model better.
- Someone asserts "framework X is fastest" without a measurement on *this* hardware.

**Do not** force an LLM-serving stack (vLLM/SGLang) onto an audio/diffusion pipeline, or
vice versa. Match candidates to the modality first (see `CLAUDE.md` §6-A).

## Procedure

1. **List candidates** that actually fit the model's modality and the GPU's features
   (e.g. fp8 needs Hopper/Ada). Reject ill-fitting ones in writing, with the reason.
2. **Dispatch one subagent per candidate, in parallel** (use
   `superpowers:dispatching-parallel-agents` or the `Workflow` tool). Each subagent works
   in an **isolated git worktree** so installs/builds don't collide.
3. Each subagent must:
   - deploy that runtime at its sane defaults (no per-framework hand-tuning yet — that's
     a later rung);
   - run the **exact same** `run-benchmark` protocol on the **same fixed input set**;
   - verify correctness against the reference output before reporting any timing;
   - return its results table + peak VRAM + any setup caveats.
4. **Compare apples-to-apples** on the metrics that match the goal (TTFT, RTF,
   throughput, p95, VRAM). Same inputs, same batch sweep, or the comparison is void.
5. **Pick the winner**, record the full table for *every* candidate in `CHANGELOG.md`
   (including losers — so no one re-runs them), and carry the winner forward.

## Quick reference

| Modality | Candidates to consider |
|----------|------------------------|
| LLM / text-gen | vLLM, SGLang, TensorRT-LLM, TGI, LMDeploy, Triton+backend |
| TTS / ASR / audio | TensorRT engine, ONNX Runtime, Triton, the repo's own optimized path |
| Vision / other | ONNX Runtime, TensorRT, Triton, native PyTorch + compile |

## Common mistakes

- **Comparing on different inputs or batch sweeps** — the result is meaningless. Hold the
  input set constant across every candidate.
- **Hand-tuning one candidate but not the others** in the bake-off — that's a later rung;
  keep this round at defaults so the comparison is fair.
- **Skipping the correctness check** — a fast runtime that emits wrong output is a
  rejection, not a win. Gate on quality (`CLAUDE.md` §7) before trusting the speed.
- **Discarding the losers' numbers** — record them so the rejected-approaches log is real.
