"""Verify the vectorized epilogue (bench/patches.py) is numerically equivalent to the
shipped per-item loop, under greedy (deterministic) decoding. Lossless ⇒ identical tokens
⇒ identical audio. Prints max abs diff per clip."""
import sys, pathlib
import numpy as np, torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from inputs import get_batch, REF_TEXT  # noqa: E402
from patches import apply_vectorized_epilogue  # noqa: E402
ASSET_REF = HERE / "bench" / "assets" / "ref.wav"


def gen(m, prompt, texts):
    torch.manual_seed(0)
    return m.generate(text=texts, voice_clone_prompt=prompt, num_step=16, guidance_scale=2.0,
                      duration=10.0, position_temperature=0.0, class_temperature=0.0,
                      postprocess_output=True)


def main():
    from omnivoice.models.omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    m.eval()
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)
    texts = get_batch(4)

    a_orig = gen(m, prompt, texts)
    apply_vectorized_epilogue(m)
    a_vec = gen(m, prompt, texts)

    print("clip | len_orig len_vec | max_abs_diff | mean_abs")
    ok = True
    for i, (o, v) in enumerate(zip(a_orig, a_vec)):
        n = min(len(o), len(v))
        if len(o) != len(v):
            ok = False
        d = np.abs(o[:n] - v[:n])
        md = float(d.max()) if n else float("nan")
        print(f"{i:>4} | {len(o):>8} {len(v):>7} | {md:.6e} | {d.mean():.2e}")
        if len(o) == len(v) and md > 1e-3:
            ok = False
    print("VERDICT:", "LOSSLESS (identical within fp tol)" if ok else "DIFFERS — investigate")


if __name__ == "__main__":
    main()
