# Autonomous Inference Optimization Workspace

A self-driving workspace for deploying a model and pushing its inference performance to
the practical limit of the target GPU — **without degrading output quality past an agreed
budget**. The operating contract lives in [`CLAUDE.md`](./CLAUDE.md); read it first.

## How it runs

The agent works one loop, continuously:

```
RESEARCH → PLAN → VALIDATE → IMPLEMENT → BENCHMARK → RECORD → REPEAT
```

It is meant to run **unattended in a disposable GPU VM** with permission prompts off.
Two things keep that honest:

- **Evidence over assertion** — every number traces to a command/profile the agent ran.
- **Convergence is earned, not felt** — it may only declare "done" after the
  `convergence-redteam` gate finds nothing (see `CLAUDE.md` §10).

## Layout

| Path | What it is |
|------|------------|
| `CLAUDE.md` | The full operating contract (role, prime directives, the ladder, quality gate). |
| `ARCHITECTURE.md` | Phase-0 model understanding + ranked bottleneck hypotheses. *(agent-generated)* |
| `CHANGELOG.md` | One entry per optimization iteration: hypothesis → change → numbers → decision. *(agent-generated)* |
| `.claude/skills/` | Reusable procedures the agent invokes (see below). |

## Skills

Invoke with the `Skill` tool; each codifies a step of the contract so it can't be shortcut.

| Skill | Use when |
|-------|----------|
| `framework-bakeoff` | Comparing serving runtimes (vLLM / SGLang / TensorRT-LLM / …) — runs them in parallel. |
| `run-benchmark` | Producing any performance number — enforces the §5 measurement protocol. |
| `profile-bottleneck` | Deciding the next optimization — picks the profiler and reads the result. |
| `convergence-redteam` | About to declare the model optimized — adversarially tries to prove it isn't. |

## First run

1. Fill the `{{...}}` placeholders at the top of `CLAUDE.md` (model, hardware, goal,
   constraints, **quality budget**). Without a quality budget the agent treats every
   change as lossless-only.
2. Start the loop. The agent begins at Phase 0 and writes `ARCHITECTURE.md` before
   touching anything.
3. Commit `CHANGELOG.md`, the benchmark harness, and results as you go — a VM teardown
   wipes everything not in git.
