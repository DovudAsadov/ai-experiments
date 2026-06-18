"""Pseudo-streaming ("fake streaming") for OmniVoice — a non-streaming masked-diffusion
NAR model.

Since the whole token grid is refined globally each diffusion step (nothing is final until
the last step), we can't stream WITHIN an utterance. Instead we stream ACROSS small text
chunks: split text at punctuation into ~chunk_s-second pieces, generate chunk-by-chunk
(each a B=1 generation conditioned on the SAME voice-clone prompt → consistent voice),
emit each chunk's audio the instant it's ready, and cross-fade boundaries.

This measures the two things that matter for streaming:
  - TTFA  = time-to-first-audio (latency before playback can start) = gen time of chunk 0
  - starvation = does the producer stay ahead of a real-time player? (simulated playback)
vs. the non-streaming baseline (TTFA = time to generate the WHOLE utterance).

Usage:
  HF_HOME=$PWD/.hf-cache OmniVoice/.venv/bin/python -u bench/streaming.py \
      --num-step 12 --compile reduce-overhead --chunk-s 2.0
"""
import argparse, sys, time, pathlib
import numpy as np, torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import REF_TEXT  # noqa: E402
ASSET_REF = HERE / "assets" / "ref.wav"
OUT = HERE / "results" / "streaming"

# ~30 s demo paragraph (multi-sentence, varied punctuation for clean chunk boundaries).
PARA = (
    "Welcome aboard, and thank you for choosing to travel with us today. "
    "Our journey will take us along the coast, past the old lighthouse, and through the "
    "rolling hills before we reach the city center. "
    "If you look to your left, you will see the harbor, where fishing boats have docked "
    "for centuries. "
    "Please keep your belongings close, and do not hesitate to ask our staff if you need "
    "anything at all. "
    "We expect clear skies for most of the afternoon, so it should be a comfortable ride. "
    "Sit back, relax, and enjoy the scenery as we get underway."
)


def load(args):
    from omnivoice.models.omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    m.eval()
    if args.cfg_steps > 0:
        from patches import apply_cfg_schedule
        apply_cfg_schedule(m, args.cfg_steps)
    if args.compile != "none":
        torch._dynamo.config.cache_size_limit = 128
        m.llm = torch.compile(m.llm, mode=args.compile, dynamic=(args.dynamic or None))
        if args.dynamic:
            print("[compile] dynamic=True (one graph for all chunk lengths)")
    return m


def _subsplit(text, chunk_len):
    """Fallback when punctuation can't break a run-on span. Prefer WORD boundaries; if the
    script has no spaces (CJK/Thai/...), fall back to CHARACTER count."""
    text = text.strip()
    if " " in text:
        out, cur = [], ""
        for w in text.split():
            if cur and len(cur) + 1 + len(w) > chunk_len:
                out.append(cur); cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        if cur:
            out.append(cur)
        return out
    return [text[i:i + chunk_len] for i in range(0, len(text), chunk_len)] or [text]


def split(model, prompt, text, chunk_s):
    from omnivoice.utils.text import chunk_text_punctuation
    fr = model.audio_tokenizer.config.frame_rate
    est = model._estimate_target_tokens(text, prompt.ref_text, prompt.ref_audio_tokens.size(-1))
    avg_tok_per_char = est / len(text)
    chunk_len = max(8, int(chunk_s * fr / avg_tok_per_char))
    chunks = chunk_text_punctuation(text=text, chunk_len=chunk_len, min_chunk_len=3)
    # Punctuation-only splitting leaves any unpunctuated run-on as ONE oversized chunk.
    # Sub-split those at word (or character) boundaries so streaming still works.
    out = []
    for c in chunks:
        out.extend([c] if len(c) <= int(chunk_len * 1.5) else _subsplit(c, chunk_len))
    return out


def stream(model, prompt, chunks, kw, first_step=None):
    """Yield (chunk_text, audio, gen_time_s) as each chunk finishes. The first chunk may use
    fewer steps (`first_step`) to minimize TTFA — only its ~1 s is slightly lower quality."""
    for i, ct in enumerate(chunks):
        step = first_step if (i == 0 and first_step) else kw["num_step"]
        torch.cuda.synchronize(); t = time.perf_counter()
        audio = model.generate(text=ct, voice_clone_prompt=prompt,
                               **{**kw, "num_step": step})
        torch.cuda.synchronize(); gt = time.perf_counter() - t
        yield ct, audio[0], gt


def simulate_playback(gen_times, durations):
    """Sequential producer vs real-time player. Returns (ttfa, gaps, max_gap, continuous)."""
    ready = np.cumsum(gen_times)               # chunk i available at this wall time
    ttfa = ready[0]
    play_end = ttfa + durations[0]
    gaps = []
    for i in range(1, len(gen_times)):
        underrun = max(0.0, ready[i] - play_end)   # player idle waiting for chunk i
        gaps.append(underrun)
        play_end = max(play_end, ready[i]) + durations[i]
    return ttfa, gaps, (max(gaps) if gaps else 0.0), (all(g <= 1e-3 for g in gaps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-step", type=int, default=12)
    ap.add_argument("--cfg-steps", type=int, default=0)
    ap.add_argument("--compile", default="none")
    ap.add_argument("--chunk-s", type=float, default=2.0)
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--first-step", type=int, default=0, help="fewer steps for chunk 0 (TTFA); 0=same as --num-step")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m = load(args)
    sr = m.sampling_rate
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT)
    chunks = split(m, prompt, PARA, args.chunk_s)
    kw = dict(num_step=args.num_step, guidance_scale=2.0, t_shift=0.1,
              position_temperature=5.0, class_temperature=0.0, postprocess_output=True)
    tag = f"step{args.num_step}_cfg{args.cfg_steps}_{args.compile}_chunk{args.chunk_s}"
    print(f"=== STREAMING {tag} | {len(chunks)} chunks ===")
    for i, c in enumerate(chunks):
        print(f"  chunk {i}: {c!r}")

    fs = args.first_step or None
    # warm up (compiles all chunk shapes; represents a pre-warmed server)
    for _ in stream(m, prompt, chunks, kw, first_step=fs):
        pass

    # measured streaming pass
    res = list(stream(m, prompt, chunks, kw, first_step=fs))
    gts = np.array([r[2] for r in res])
    durs = np.array([len(r[1]) / sr for r in res])
    audios = [r[1] for r in res]
    ttfa, gaps, max_gap, cont = simulate_playback(gts, durs)

    print("\n  chunk | gen_s  audio_s  RTF")
    for i in range(len(res)):
        print(f"  {i:>5} | {gts[i]:.3f}  {durs[i]:5.2f}   {gts[i]/durs[i]:.3f}")
    print(f"\n  >>> TTFA (time to first audio)      = {ttfa*1000:.0f} ms")
    print(f"  >>> total audio                     = {durs.sum():.1f} s")
    print(f"  >>> total generation               = {gts.sum():.2f} s   (overall RTF {gts.sum()/durs.sum():.3f})")
    print(f"  >>> real-time playback continuous?  = {cont}  (max underrun {max_gap*1000:.0f} ms, total {sum(gaps)*1000:.0f} ms)")

    # non-streaming contrast: whole paragraph at once
    torch.cuda.synchronize(); t = time.perf_counter()
    whole = m.generate(text=PARA, voice_clone_prompt=prompt, **kw)
    torch.cuda.synchronize(); whole_t = time.perf_counter() - t
    print(f"  >>> non-streaming TTFA (whole utterance) = {whole_t*1000:.0f} ms   "
          f"(streaming is {whole_t/ttfa:.1f}x lower first-audio latency)")

    # save the cross-faded streamed audio for a seam quality check
    from omnivoice.utils.audio import cross_fade_chunks
    import soundfile as sf
    full = cross_fade_chunks([a.reshape(1, -1) for a in audios], sr)
    sf.write(str(OUT / f"{tag}.wav"), np.asarray(full).squeeze(), sr)
    sf.write(str(OUT / f"{tag}_nonstream.wav"), whole[0], sr)
    print(f"  [saved] {OUT}/{tag}.wav (streamed, cross-faded) + _nonstream.wav")


if __name__ == "__main__":
    main()
