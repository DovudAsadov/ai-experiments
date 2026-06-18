"""Profile the OmniVoice decode to classify the bottleneck (CLAUDE.md §6 / profile-bottleneck).

Answers: of the per-utterance wall time, how much is (a) the 32-step transformer
decode loop vs (b) the codec decode + CPU postprocess; and within the decode loop,
is it HOST/launch-bound (GPU idle waiting on Python) or GPU-compute-bound, and which
ops dominate (attention vs MLP GEMMs vs the audio_head GEMM).

Outputs: torch.profiler op table (self CUDA + self CPU), the GPU-busy fraction
(sum kernel time / wall) as the host-bound signal, and a chrome trace.

Usage:
  HF_HOME=$PWD/.hf-cache OmniVoice/.venv/bin/python -u tools/profile_decode.py --batch 1
  HF_HOME=$PWD/.hf-cache OmniVoice/.venv/bin/python -u tools/profile_decode.py --batch 16
"""
import argparse, sys, pathlib, time
import torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from inputs import get_batch, REF_TEXT  # noqa: E402
ASSET_REF = HERE / "bench" / "assets" / "ref.wav"
OUT = HERE / "bench" / "results" / "profiles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--guidance-scale", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--iters", type=int, default=3, help="generate calls under the profiler")
    ap.add_argument("--compile", default="none")
    ap.add_argument("--attn", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from omnivoice.models.omnivoice import OmniVoice
    kw = dict(device_map="cuda:0", dtype=torch.float16)
    if args.attn:
        kw["attn_implementation"] = args.attn
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", **kw)
    m.eval()
    if args.compile != "none":
        m.llm = torch.compile(m.llm, mode=args.compile)
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)
    batch = get_batch(args.batch)

    def one():
        return m.generate(text=batch, voice_clone_prompt=prompt, num_step=args.num_step,
                          guidance_scale=args.guidance_scale, duration=args.duration,
                          position_temperature=5.0, class_temperature=0.0)

    # warmup
    for _ in range(2):
        one()
    torch.cuda.synchronize()

    # wall-clock + phase split (re-time generate vs internal _generate_iterative)
    loop_t = {"v": 0.0}
    orig = m._generate_iterative
    def timed_loop(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = orig(*a, **k)
        torch.cuda.synchronize(); loop_t["v"] += time.perf_counter() - t
        return r
    m._generate_iterative = timed_loop

    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(args.iters):
        one()
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    print(f"\n[phase] over {args.iters} gens @B={args.batch}: total_wall={wall:.3f}s  "
          f"decode_loop={loop_t['v']:.3f}s ({100*loop_t['v']/wall:.1f}%)  "
          f"rest(codec+pre+post)={wall-loop_t['v']:.3f}s ({100*(wall-loop_t['v'])/wall:.1f}%)")

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, with_stack=False) as prof:
        for _ in range(args.iters):
            one()
        torch.cuda.synchronize()

    ka = prof.key_averages()
    # GPU-busy fraction
    tot_cuda = sum(k.self_device_time_total for k in ka) / 1e6  # s
    print(f"[host-bound signal] sum(self CUDA kernel time)={tot_cuda:.3f}s over wall≈{wall:.3f}s "
          f"-> GPU-busy ≈ {100*tot_cuda/wall:.1f}%  (low % => host/launch-bound)")

    print("\n=== TOP 25 ops by self CUDA time ===")
    print(ka.table(sort_by="self_cuda_time_total", row_limit=25))
    print("\n=== TOP 15 ops by self CPU time ===")
    print(ka.table(sort_by="self_cpu_time_total", row_limit=15))

    trace = OUT / f"trace_b{args.batch}_step{args.num_step}_{args.compile}.json"
    prof.export_chrome_trace(str(trace))
    print(f"[trace] {trace}")


if __name__ == "__main__":
    main()
