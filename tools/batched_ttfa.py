"""Batched TTFA: if B concurrent requests are batched together, what's the time-to-first-audio
for ALL of them? (They're generated in one batched pass, so they finish together → identical
TTFA = the batched first-chunk gen time.) Measures the realistic first chunk (short opener,
voice-clone), warm, dynamic compile, median of 5."""
import sys, time, pathlib, statistics
import torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from inputs import REF_TEXT  # noqa: E402
ASSET_REF = HERE / "bench" / "assets" / "ref.wav"

# distinct short first-chunk openers (different concurrent streams have different text)
OPENERS = ["Welcome aboard,", "Hello there,", "Good morning,", "Thank you for calling,",
           "Let me explain,", "First of all,", "In summary,", "As you can see,"]


def main():
    from omnivoice.models.omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    m.eval()
    torch._dynamo.config.cache_size_limit = 256
    m.llm = torch.compile(m.llm, mode="default", dynamic=True)
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)

    print(f"{'first-chunk step':>16} | " + " ".join(f"B={b:<6}" for b in (1, 2, 4, 8)))
    for step in (6, 8, 12):
        row = []
        for B in (1, 2, 4, 8):
            texts = [OPENERS[i % len(OPENERS)] for i in range(B)]
            kw = dict(num_step=step, guidance_scale=2.0, position_temperature=5.0,
                      class_temperature=0.0, postprocess_output=True)
            for _ in range(3):  # warm (compile + caches)
                m.generate(text=texts, voice_clone_prompt=prompt, **kw)
            ts = []
            for _ in range(5):
                torch.cuda.synchronize(); t = time.perf_counter()
                m.generate(text=texts, voice_clone_prompt=prompt, **kw)
                torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            row.append(f"{statistics.median(ts) * 1000:5.0f}ms")
        print(f"{('step' + str(step)):>16} | " + " ".join(f"{c:<8}" for c in row))
    print("\n(TTFA is identical for all B in a batch — they finish together. "
          "Compare to running them sequentially: 1st gets the B=1 number, the LAST waits B× that.)")


if __name__ == "__main__":
    main()
