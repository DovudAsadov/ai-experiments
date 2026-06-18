"""Reproducible OmniVoice inference benchmark (CLAUDE.md §5).

ONE harness for the baseline AND every optimization variant, so all numbers are
apples-to-apples. Holds the input set fixed (bench/inputs.py + bench/assets/ref.wav),
warms the GPU, sweeps batch size, runs each batch `--runs` times discarding run #1,
and reports median + p95 of: E2E latency, per-stream RTF, aggregate throughput,
per-phase time (preprocess / decode-loop / codec+post), peak VRAM, GPU util, and the
achieved batch size. Emits a markdown table + a JSON artifact under bench/results/.

Goal metric: MAX CONCURRENCY @ SLO = largest batch B with p95 per-stream RTF <= target
(targets 1.0 / 0.5 / 0.2 reported). Per-stream RTF = E2E(batch) / utterance_seconds,
because all B utterances are produced together in one batched pass.

Usage (baseline):
  HF_HOME=$PWD/.hf-cache OmniVoice/.venv/bin/python bench/benchmark.py \
      --variant baseline_fp16_step32_g2 --batch-sizes 1,2,4,8,16,32

Every knob below is held constant across variants unless that knob IS the variable
under test. Defaults reproduce the model's shipped configuration.
"""
import argparse, json, os, sys, time, math, statistics, threading, subprocess, pathlib
from contextlib import contextmanager

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import get_batch, REF_TEXT, TEXTS  # noqa: E402

RESULTS = HERE / "results"
AUDIO_OUT = RESULTS / "audio"
ASSET_REF = HERE / "assets" / "ref.wav"


# ----------------------------- GPU util sampler -----------------------------
class GpuSampler:
    """Best-effort background GPU-util/clock sampler via pynvml; no-op if absent."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.utils, self.clocks = [], []
        self._stop = threading.Event()
        self._h = None
        try:
            import pynvml  # nvidia-ml-py
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._pynvml = None

    def _run(self):
        p = self._pynvml
        while not self._stop.is_set():
            try:
                self.utils.append(p.nvmlDeviceGetUtilizationRates(self._h).gpu)
                self.clocks.append(p.nvmlDeviceGetClockInfo(self._h, p.NVML_CLOCK_SM))
            except Exception:
                pass
            time.sleep(self.interval)

    @contextmanager
    def record(self):
        if self._pynvml is None:
            yield
            return
        self.utils, self.clocks = [], []
        self._stop.clear()
        t = threading.Thread(target=self._run, daemon=True)
        t.start()
        try:
            yield
        finally:
            self._stop.set()
            t.join(timeout=1.0)

    def summary(self):
        if not self.utils:
            return {"gpu_util_mean": None, "gpu_util_max": None, "sm_clock_mean": None}
        return {
            "gpu_util_mean": round(statistics.mean(self.utils), 1),
            "gpu_util_max": max(self.utils),
            "sm_clock_mean": round(statistics.mean(self.clocks), 1) if self.clocks else None,
        }


# ----------------------------- phase timing ---------------------------------
PHASES = {"preprocess": 0.0, "decode_loop": 0.0, "codec_post": 0.0}


def _install_phase_timers(model):
    """Wrap internal methods to accumulate per-call phase time (CUDA-synced).

    `orig` is the already-bound method; we set a PLAIN function as an instance
    attribute (instance attrs that are functions are NOT re-bound), so `self`
    is already captured inside `orig` and must not be re-injected.
    """

    def wrap(obj, name, key):
        orig = getattr(obj, name)  # bound method

        def w(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = orig(*a, **k)
            torch.cuda.synchronize()
            PHASES[key] += time.perf_counter() - t
            return r

        setattr(obj, name, w)

    wrap(model, "_preprocess_all", "preprocess")
    wrap(model, "_generate_iterative", "decode_loop")
    wrap(model, "_decode_and_post_process", "codec_post")


def _reset_phases():
    for k in PHASES:
        PHASES[k] = 0.0


# ----------------------------- model loading --------------------------------
def load_model(args):
    from omnivoice.models.omnivoice import OmniVoice

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    kwargs = dict(device_map="cuda:0", dtype=dtype)
    if args.attn:
        kwargs["attn_implementation"] = args.attn
    model = OmniVoice.from_pretrained(args.model, **kwargs)
    model.eval()

    if args.cfg_steps > 0:
        from patches import apply_cfg_schedule
        apply_cfg_schedule(model, args.cfg_steps)
        print(f"[cfg-schedule] CFG only on first {args.cfg_steps} steps")
    if args.fp8:
        from torchao.quantization import quantize_, float8_dynamic_activation_float8_weight
        quantize_(model.llm, float8_dynamic_activation_float8_weight())
        print("[fp8] torchao float8 dynamic (e4m3, per-tensor) applied to model.llm")
    if args.compile != "none":
        torch._dynamo.config.cache_size_limit = 64
        if args.compile_target == "full":
            # Capture embed-sum + llm + audio_head in one graph (removes eager work
            # between CUDA-graph replays).
            model.forward = torch.compile(model.forward, mode=args.compile, dynamic=args.compile_dynamic)
            print(f"[compile] model.forward (full) compiled mode={args.compile}")
        else:
            model.llm = torch.compile(model.llm, mode=args.compile, dynamic=args.compile_dynamic)
            print(f"[compile] model.llm compiled mode={args.compile} dynamic={args.compile_dynamic}")
    if args.vec_epilogue:
        from patches import apply_vectorized_epilogue
        apply_vectorized_epilogue(model)
        print("[patch] vectorized batched epilogue applied (lossless)")
    return model


def build_prompt(model, mode):
    if mode != "clone":
        return None
    return model.create_voice_clone_prompt(
        ref_audio=str(ASSET_REF), ref_text=REF_TEXT, preprocess_prompt=True
    )


def run_once(model, args, prompt, batch):
    """One generation of `batch` (list of texts). Returns (wall_s, produced_s, phase_copy)."""
    _reset_phases()
    torch.cuda.synchronize()
    t = time.perf_counter()
    kw = dict(
        text=batch,
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
        duration=args.duration,
        position_temperature=args.position_temperature,
        class_temperature=args.class_temperature,
        t_shift=args.t_shift,
        postprocess_output=args.postprocess,
    )
    if args.mode == "clone":
        kw["voice_clone_prompt"] = prompt
    elif args.mode == "design":
        kw["instruct"] = "female, american accent"
    audios = model.generate(**kw)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    produced = sum(len(a) for a in audios) / model.sampling_rate
    return wall, produced, dict(PHASES), audios


def pctl(xs, p):
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="k2-fsa/OmniVoice")
    ap.add_argument("--variant", required=True, help="name for the results artifact")
    ap.add_argument("--mode", default="clone", choices=["clone", "design", "auto"])
    ap.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    ap.add_argument("--runs", type=int, default=6, help="runs per batch; run #1 discarded")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--duration", type=float, default=10.0, help="fixed utterance seconds")
    # model/decode knobs (defaults = shipped config)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--guidance-scale", type=float, default=2.0)
    ap.add_argument("--t-shift", type=float, default=0.1)
    ap.add_argument("--position-temperature", type=float, default=5.0)
    ap.add_argument("--class-temperature", type=float, default=0.0)
    ap.add_argument("--postprocess", type=lambda s: s.lower() != "false", default=True)
    ap.add_argument("--attn", default=None, choices=[None, "sdpa", "eager", "flash_attention_2", "flex_attention"])
    ap.add_argument("--compile", default="none", choices=["none", "default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--compile-dynamic", action="store_true")
    ap.add_argument("--compile-target", default="llm", choices=["llm", "full"], help="compile model.llm only or the whole forward")
    ap.add_argument("--vec-epilogue", action="store_true", help="apply the lossless vectorized batched epilogue")
    ap.add_argument("--fp8", action="store_true", help="apply torchao float8 dynamic quant to model.llm (lossy)")
    ap.add_argument("--cfg-steps", type=int, default=0, help="run CFG (uncond pass) only on the first N steps (0=all; lossy)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== variant={args.variant} | dtype={args.dtype} step={args.num_step} "
          f"g={args.guidance_scale} attn={args.attn} compile={args.compile} mode={args.mode} ===")
    model = load_model(args)
    _install_phase_timers(model)
    prompt = build_prompt(model, args.mode)
    sampler = GpuSampler()

    # warmup at the largest batch (covers all shapes after dynamic padding)
    warm_b = max(batch_sizes)
    for i in range(args.warmup):
        w, _, _, _ = run_once(model, args, prompt, get_batch(warm_b))
        print(f"[warmup {i}] B={warm_b} wall={w:.2f}s")

    env = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cap": list(torch.cuda.get_device_capability(0)),
        "omnivoice_commit": _git_commit(HERE.parent / "OmniVoice"),
    }
    art = RESULTS / f"{args.variant}.json"

    def _write(rows, slo=None):
        out = {"variant": args.variant, "args": vars(args), "env": env, "rows": rows,
               "slo": slo or {}, "complete": slo is not None}
        art.write_text(json.dumps(out, indent=2))
        return out

    rows = []
    for B in batch_sizes:
        batch = get_batch(B)
        try:
            torch.cuda.reset_peak_memory_stats()
            walls, produced_list, ph = [], [], {k: [] for k in PHASES}
            last_audios = None
            with sampler.record():
                for r in range(args.runs):
                    wall, produced, phases, audios = run_once(model, args, prompt, batch)
                    if r == 0:
                        continue  # discard cold run
                    walls.append(wall)
                    produced_list.append(produced)
                    for k in PHASES:
                        ph[k].append(phases[k])
                    last_audios = audios
            peak_vram = torch.cuda.max_memory_allocated() / 1e9
            util = sampler.summary()

            e2e_p50, e2e_p95 = pctl(walls, 0.5), pctl(walls, 0.95)
            utter_s = args.duration
            rtf_p50, rtf_p95 = e2e_p50 / utter_s, e2e_p95 / utter_s
            thru = (B * utter_s) / e2e_p50  # audio-seconds produced per wall-second
            row = {
                "batch": B,
                "e2e_p50_s": round(e2e_p50, 4),
                "e2e_p95_s": round(e2e_p95, 4),
                "rtf_p50": round(rtf_p50, 4),
                "rtf_p95": round(rtf_p95, 4),
                "throughput_audio_s_per_s": round(thru, 2),
                "decode_loop_s_p50": round(pctl(ph["decode_loop"], 0.5), 4),
                "codec_post_s_p50": round(pctl(ph["codec_post"], 0.5), 4),
                "preprocess_s_p50": round(pctl(ph["preprocess"], 0.5), 4),
                "peak_vram_gb": round(peak_vram, 3),
                "produced_s_p50": round(pctl(produced_list, 0.5), 2),
                **util,
            }
            rows.append(row)
            _write(rows)  # incremental: survive interruption
            print(f"B={B:>3} | E2E p50={e2e_p50:6.3f}s p95={e2e_p95:6.3f}s | RTF p50={rtf_p50:6.3f} "
                  f"p95={rtf_p95:6.3f} | thru={thru:7.1f} as/s | loop={row['decode_loop_s_p50']:.3f} "
                  f"codec={row['codec_post_s_p50']:.3f} | VRAM={peak_vram:.2f}GB util={util['gpu_util_mean']}",
                  flush=True)

            # save one audio sample (first item) at this batch for the quality gate
            if B == 1 and last_audios is not None:
                import soundfile as sf
                sf.write(str(AUDIO_OUT / f"{args.variant}_b1_item0.wav"),
                         last_audios[0], model.sampling_rate)
        except torch.cuda.OutOfMemoryError:
            print(f"B={B} -> OOM, stopping sweep")
            torch.cuda.empty_cache()
            break

    # SLO overlay: max concurrency at RTF targets
    slo = {}
    for target in (1.0, 0.5, 0.2):
        ok = [r["batch"] for r in rows if r["rtf_p95"] <= target]
        slo[f"max_concurrency_rtf_p95<={target}"] = max(ok) if ok else 0

    out = _write(rows, slo)
    print("\n" + render_md(out))
    print(f"\n[saved] {art}", flush=True)


def _git_commit(repo):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def render_md(out):
    cols = ["batch", "e2e_p50_s", "e2e_p95_s", "rtf_p50", "rtf_p95",
            "throughput_audio_s_per_s", "decode_loop_s_p50", "codec_post_s_p50",
            "peak_vram_gb", "gpu_util_mean"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [f"### {out['variant']}", "", head, sep]
    for r in out["rows"]:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines.append("")
    lines.append("**SLO (max concurrency):** " + ", ".join(f"{k}={v}" for k, v in out["slo"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
