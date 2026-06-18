"""Quality + latency probe for BLOCK-CAUSAL decoding (true in-utterance streaming).

Decodes the target grid left-to-right in blocks instead of globally. This is OFF-DISTRIBUTION
(model trained fully bidirectional), so the question is: does the audio quality survive?
Generates a few fixed texts greedily, scores UTMOS + round-trip WER vs the fp16 baseline,
and reports per-block emit latency. Eager (block shapes vary; compile would thrash)."""
import argparse, sys, time, json, pathlib
import numpy as np, torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from inputs import TEXTS, REF_TEXT  # noqa: E402
from quality import get_utmos, get_whisper, norm_text  # noqa: E402
from patches import apply_block_causal  # noqa: E402
ASSET_REF = HERE / "bench" / "assets" / "ref.wav"
QBASE = HERE / "bench" / "quality" / "gstep_s32.json"
OUT = HERE / "bench" / "results" / "streaming"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-frames", type=int, default=25)   # 25 = 1.0 s blocks @25Hz
    ap.add_argument("--steps-per-block", type=int, default=8)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from omnivoice.models.omnivoice import OmniVoice
    import jiwer, soundfile as sf
    from omnivoice.eval.utils import load_eval_waveform

    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    m.eval()

    # capture per-block emit times (true streaming TTFA = first block)
    emit_times = []
    t0 = [0.0]
    def emit_cb(b, toks):
        torch.cuda.synchronize(); emit_times.append(time.perf_counter() - t0[0])
    apply_block_causal(m, args.block_frames, args.steps_per_block, emit_cb=emit_cb)

    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)
    base = json.loads(QBASE.read_text())
    utmos_model = get_utmos(); asr = get_whisper()

    utmos, wers, first_block_ms = [], [], []
    print(f"block-causal: block_frames={args.block_frames} ({args.block_frames/25:.1f}s) steps/block={args.steps_per_block}")
    print(f"{'i':>2} {'gen_s':>6} {'1st-blk_ms':>10} {'blocks':>6} {'UTMOS':>6} {'WER%':>6}")
    for i, text in enumerate(TEXTS[:args.n]):
        torch.manual_seed(0)
        emit_times.clear()
        torch.cuda.synchronize(); t0[0] = time.perf_counter()
        a = m.generate(text=text, voice_clone_prompt=prompt, num_step=32, guidance_scale=2.0,
                       position_temperature=0.0, class_temperature=0.0, postprocess_output=True)
        torch.cuda.synchronize(); gt = time.perf_counter() - t0[0]
        wav = a[0]
        p = OUT / f"blockcausal_{i}.wav"; sf.write(str(p), wav, m.sampling_rate)
        with torch.no_grad():
            u = utmos_model(load_eval_waveform(str(p), 16000, device="cuda:0").unsqueeze(0), 16000).item()
        hyp = asr(str(p), generate_kwargs={"language": "english"})["text"]
        w = jiwer.wer(norm_text(text), norm_text(hyp)) * 100.0
        fb = emit_times[0] * 1000 if emit_times else float("nan")
        utmos.append(u); wers.append(w); first_block_ms.append(fb)
        print(f"{i:>2} {gt:6.2f} {fb:10.0f} {len(emit_times):>6} {u:6.3f} {w:6.2f}")

    du = float(np.mean(utmos)) - base["utmos_mean"]
    dw = float(np.mean(wers)) - base["wer_mean"]
    v = "PASS" if (du >= -0.05 and dw <= 0.5) else "FAIL"
    print(f"\nMEAN: UTMOS {np.mean(utmos):.3f} (Δ{du:+.3f})  WER {np.mean(wers):.2f}% (Δ{dw:+.2f})  -> {v}")
    print(f"first-block latency (true streaming TTFA): median {np.median(first_block_ms):.0f} ms")
    print(f"baseline (gstep_s32): UTMOS {base['utmos_mean']:.3f}  WER {base['wer_mean']:.2f}%")


if __name__ == "__main__":
    main()
