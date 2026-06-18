# OmniVoice on 1× NVIDIA L4 — optimized deployment recipe

Reproduces the best config from `CHANGELOG.md`: **`torch.compile(reduce-overhead)` on the
Qwen3 backbone + reduced `num_step` + a CFG schedule** (uncond pass only on the first K
steps). Lossless compile + two budgeted-lossy levers.
**Result: max concurrent real-time streams 4 → 28 (7×), B=1 latency 5.4×, throughput
ceiling ~10 → ~35 audio-s/s, all within ΔUTMOS ≥ −0.05 AND ΔWER ≤ +0.5%.**

## Operating points (pick one — all within budget; see CHANGELOG "FINAL PARETO")
| Config | max concurrency @RTF≤1 | ΔUTMOS | ΔWER | use |
|---|---|---|---|---|
| step16 | 16 | −0.034 | +0.00 | safest |
| step16 + cfg_steps=12 | ~20 | −0.000 | +0.42 | best quality+speed |
| step12 | 24 | −0.029 | +0.42 | high concurrency |
| **step12 + cfg_steps=9** | **28** | −0.010 | +0.48 | **max (budget edge)** |

## Environment
```bash
# torch 2.8.0+cu128 on Ada (sm_89); see OmniVoice/uv.lock
cd OmniVoice && uv sync --extra eval        # + nvidia-ml-py for the bench
export HF_HOME="$PWD/../.hf-cache"           # keep weights in-folder
```

## Serving code (the optimized path)
```python
import torch
from omnivoice.models.omnivoice import OmniVoice

model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
model.eval()

# Iteration 7 (BUDGETED-LOSSY, biggest concurrency lever): CFG schedule — run the
# unconditional pass only on the first K steps. Lives in bench/patches.py. For num_step=12
# use cfg_steps=9 (max); for num_step=16 use cfg_steps=12 (balanced). Apply BEFORE compile.
import sys; sys.path.insert(0, "bench")
from patches import apply_cfg_schedule
apply_cfg_schedule(model, cfg_steps=9)        # CFG on first 9 of 12 steps

# Iteration 1 (LOSSLESS): CUDA-graph + fuse the repeated fixed-shape decode step.
model.llm = torch.compile(model.llm, mode="reduce-overhead")

# Precompute the voice-clone prompt ONCE per speaker (amortize codec encode):
prompt = model.create_voice_clone_prompt(ref_audio="ref.wav", ref_text="...")

# Iteration 2/5 (BUDGETED-LOSSY): fewer iterative unmask steps.
audios = model.generate(
    text=[...],                 # batch many requests together (static/length-bucketed)
    voice_clone_prompt=prompt,  # single prompt broadcasts across the batch
    num_step=12,                # 16 conservative / 12 aggressive
    guidance_scale=2.0,         # KEEP — CFG is essential (0 => degenerate audio)
)
# NOTE: the CFG schedule makes the decode forward alternate batch shapes (2B early, B late)
# => torch.compile captures 2 graphs (one extra warmup per batch size). Pre-warm both.
```

### Notes / gotchas
- **First call per batch-shape is slow** (CUDA-graph capture + autotune, ~10–50 s); it's a
  one-time warmup. Pre-warm each batch size you serve before taking traffic.
- **Batch for throughput, length-bucket for efficiency.** Throughput is ~flat per stream
  (the model is GEMM-bound and CFG doubles the work), so concurrency comes from running a
  large batch through one decode pass. VRAM is tiny (~6 GB at B=32 of 23 GB).
- **Do NOT** set `guidance_scale=0` to "save compute" — it doesn't (the uncond pass is
  always computed) and it produces degenerate/empty audio.
- The repo's own eval (`omnivoice/eval/`) backs the quality gate (UTMOS + Whisper WER).

## Reproduce the numbers
```bash
# Baseline + best variants (writes bench/results/<variant>.json):
python bench/benchmark.py --variant baseline_fp16_step32_g2 --batch-sizes 1,2,4,8,16,32
python bench/benchmark.py --variant compile_ro_step16_g2 --num-step 16 --compile reduce-overhead \
       --batch-sizes 1,2,4,8,16,24,32,48
python bench/benchmark.py --variant compile_ro_step12_g2 --num-step 12 --compile reduce-overhead \
       --batch-sizes 1,8,16,24,32

# Quality gate (greedy; writes bench/quality/<variant>.json):
python bench/quality.py multi --prefix gstep --num-steps 32,24,16,12,10,8 \
       --position-temperature 0 --class-temperature 0
```

## Recommended next gain (flagged for the human)
**fp8 (e4m3) on the backbone** is a *proven* ~15–20% concurrency lever that **passes the
quality budget** (ΔUTMOS −0.008 at step16; raw GEMM 1.7× on this L4) — but the
torchao-0.12 + torch-2.8 Inductor compile of the fp8 path does not complete (≤10 min, GPU
idle). **To unlock:** upgrade to `torch ≥ 2.11` + `torchao ≥ 0.17` (working cpp fp8 kernels),
or build a TensorRT fp8 engine for the fixed-shape decode step. This is an env-level change
(risks the pinned OmniVoice stack) — do it deliberately, then re-run the benchmark + gate.
```python
# Once unblocked (torch>=2.11, torchao>=0.17):
from torchao.quantization import quantize_, float8_dynamic_activation_float8_weight
quantize_(model.llm, float8_dynamic_activation_float8_weight())
model.llm = torch.compile(model.llm, mode="reduce-overhead")
```
