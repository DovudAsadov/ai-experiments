---
name: convergence-redteam
description: Use when about to declare inference optimization done, finished, converged, optimal, or "can't go faster" — before stopping. Adversarially tries to prove you are NOT done; you may only stop after it surfaces nothing.
---

# Convergence Red-Team

## Overview

Declaring "done" is a privilege **earned with evidence**, never a feeling. An LLM's
certainty is unreliable in both directions: it quits early when tired, and it falsely
insists it's maxed out when there's 3× left (the classic "hit a wall, said it was
impossible," then someone found 3× anyway). **"I think it's optimal" is worth nothing
here.** This skill is the §10 gate: actively try to prove yourself wrong first.

## When to use

Trigger on any urge to stop: "this is optimal", "no further gains", "we've converged",
"can't go faster on this hardware", or simply running out of ideas. Run this **before**
writing any final justification.

## The three criteria (all must hold, with evidence)

1. You worked the applicable ladder rungs (A–G) and genuinely tried **multiple** serving
   options/approaches — not just one.
2. The top GPU cost (per profiler) is a **vendor-optimized primitive running near
   roofline** at high utilization — further gains need new hardware or break
   correctness/quality.
3. The last several iterations show **diminishing returns** (< ~1% over the last N) and
   the backlog of untried, plausible approaches is **empty**.

## The red-team (you may NOT stop until this finds nothing)

Answer each in writing:

- **Approaches ledger** — list every option tried *or* rejected, each with a result/number
  or a **concrete, evidenced** rejection reason. "Seemed hard" / "probably won't help" is
  **not valid** — only a profile, a benchmark, or a hardware limit is. Any plausible
  approach rejected without evidence ⇒ **not done**; go try it.
- **The adversary question** — *"If a world-class engineer doubled this throughput
  tomorrow, what did they do that I didn't?"* Name the most credible answer, then go
  attempt it. Genuinely can't name one? That itself is evidence.
- **Roofline argument** — for the dominant kernel, state whether it is *truly*
  compute-bound at the GPU's peak, or whether there's slack: low occupancy, memory
  stalls, kernel-launch gaps, host idle. **Slack ⇒ not done.**
- **Stability** — re-confirm the best result is reproduced (variance under a stated
  threshold) and passed its quality gate — not a measurement artifact.

## Decision

- Red-team surfaced a real, untried approach → **not done.** Go do it; re-run this later.
- Red-team genuinely found nothing **and** all three criteria hold → **done.** Now write
  the final "why this is optimal" justification: the roofline argument + the exhausted,
  evidenced approaches ledger.

Do not stop before this. Do not loop forever either: if the red-team keeps finding real
work, keep going; if it truly finds nothing and the criteria hold, declare it and present
the proof.

## Red flags — you are rationalizing, STOP

- "I'm pretty sure it's optimal" — feeling, not a roofline. Not evidence.
- "The remaining op is probably irreducible" — *probably* ≠ measured. Profile it.
- "I rejected X because it seemed hard" — invalid reason; go try X or evidence the rejection.
- "We've done a lot already" — sunk effort isn't convergence.
- "Out of ideas" — run the adversary question; that generates the next idea.

All of these mean: the red-team isn't done. Keep going.
