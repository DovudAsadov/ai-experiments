"""Break down the first-chunk TTFA (decode loop vs codec vs postprocess) and sweep
first-chunk configs (steps, postprocess on/off, chunk size) to drive TTFA to the floor.
The first chunk's gen time IS the streaming time-to-first-audio."""
import sys, time, pathlib
import torch, numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from inputs import REF_TEXT  # noqa: E402
ASSET_REF = HERE / "bench" / "assets" / "ref.wav"

PH = {"pre": 0.0, "loop": 0.0, "dp": 0.0, "codec": 0.0}


def instrument(m):
    def wrap(obj, name, key):
        o = getattr(obj, name)
        def f(*a, **k):
            torch.cuda.synchronize(); t = time.perf_counter()
            r = o(*a, **k); torch.cuda.synchronize(); PH[key] += time.perf_counter() - t
            return r
        setattr(obj, name, f)
    wrap(m, "_preprocess_all", "pre")
    wrap(m, "_generate_iterative", "loop")
    wrap(m, "_decode_and_post_process", "dp")
    wrap(m.audio_tokenizer, "decode", "codec")


def main():
    from omnivoice.models.omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    m.eval()
    torch._dynamo.config.cache_size_limit = 128
    m.llm = torch.compile(m.llm, mode="default", dynamic=True)
    instrument(m)
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)

    # candidate first chunks: a short opener vs a tiny opener
    chunks = {"short(~1s)": "Welcome aboard,", "tiny(~0.4s)": "Hello."}
    print(f"{'first-chunk':<14} {'step':>4} {'post':>5} | {'pre':>6} {'loop':>7} {'codec':>6} {'post_ms':>7} | {'TTFA_ms':>8} {'audio_s':>7}")
    for label, text in chunks.items():
        for step in [12, 8, 6, 4]:
            for post in [True, False]:
                # warm
                for _ in range(3):
                    m.generate(text=text, voice_clone_prompt=prompt, num_step=step,
                               guidance_scale=2.0, position_temperature=5.0, postprocess_output=post)
                # measure
                for k in PH: PH[k] = 0.0
                torch.cuda.synchronize(); t = time.perf_counter()
                a = m.generate(text=text, voice_clone_prompt=prompt, num_step=step,
                               guidance_scale=2.0, position_temperature=5.0, postprocess_output=post)
                torch.cuda.synchronize(); ttfa = time.perf_counter() - t
                postms = (PH["dp"] - PH["codec"]) * 1000
                print(f"{label:<14} {step:>4} {str(post):>5} | {PH['pre']*1000:6.1f} {PH['loop']*1000:7.1f} "
                      f"{PH['codec']*1000:6.1f} {postms:7.1f} | {ttfa*1000:8.0f} {len(a[0])/m.sampling_rate:7.2f}")


if __name__ == "__main__":
    main()
