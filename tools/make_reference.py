"""Generate the FIXED reference clip used by the voice-cloning benchmark.

Deterministic (greedy: position_temperature=0, class_temperature=0, fixed seed) so
the reference is reproducible and committed. The spoken content matches
bench.inputs.REF_TEXT so ref_text transcribes the ref_audio for clean cloning.

Run once:  HF_HOME=$PWD/.hf-cache OmniVoice/.venv/bin/python tools/make_reference.py
"""
import os, sys, pathlib
import torch, numpy as np, soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[0].parent / "bench"))
from inputs import REF_TEXT  # noqa: E402
from omnivoice.models.omnivoice import OmniVoice  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "bench" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    torch.manual_seed(1234)
    np.random.seed(1234)
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    audio = m.generate(
        text=REF_TEXT,
        instruct="female, american accent, young adult, moderate pitch",
        duration=5.0,
        num_step=32,
        guidance_scale=2.0,
        position_temperature=0.0,  # greedy -> deterministic
        class_temperature=0.0,
        postprocess_output=True,
    )
    wav = audio[0]
    path = OUT / "ref.wav"
    sf.write(str(path), wav, m.sampling_rate)
    print(f"wrote {path}  ({len(wav)} samples = {len(wav)/m.sampling_rate:.2f}s @ {m.sampling_rate} Hz)")
    print(f"REF_TEXT = {REF_TEXT!r}")


if __name__ == "__main__":
    main()
