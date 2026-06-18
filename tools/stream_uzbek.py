"""Generate STREAMING audio for Uzbek (lang 'uz').

Streaming needs a FIXED voice across chunks, so we (1) generate a short Uzbek reference clip
once (auto-voice, fixed seed), (2) clone that voice for every chunk → consistent voice +
in-language pronunciation, (3) stream an Uzbek paragraph (robust word-boundary splitter),
(4) cross-fade + save, and verify intelligibility with a Whisper Uzbek round-trip.
"""
import sys, pathlib, numpy as np, torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))
from streaming import load, split, stream, simulate_playback  # noqa: E402
OUT = HERE / "bench" / "results" / "streaming"

# Uzbek (Latin). Reference sentence + the paragraph to stream.
UZ_REF = "Assalomu alaykum, bizning ovozli yordamchimizga xush kelibsiz."
UZ_PARA = (
    "Assalomu alaykum, va bizning xizmatimizni tanlaganingiz uchun rahmat. "
    "Bugun ob-havo ochiq va iliq bo'ladi. "
    "Bizning sayohatimiz qirg'oq bo'ylab, eski mayoq yonidan o'tadi. "
    "Iltimos, joyingizda qulay o'tiring va go'zal manzaradan zavqlaning. "
    "Agar savollaringiz bo'lsa, xodimlarimizdan bemalol so'rang."
)


class A:
    cfg_steps = 0; compile = "default"; dynamic = True; num_step = 12; first_step = 6; chunk_s = 2.0


def main():
    import soundfile as sf
    from omnivoice.utils.audio import cross_fade_chunks
    OUT.mkdir(parents=True, exist_ok=True)
    m = load(A())
    sr = m.sampling_rate

    # 1) Make a fixed Uzbek reference voice (auto-voice, in-language), save it.
    torch.manual_seed(7); np.random.seed(7)
    ref_audio = m.generate(text=UZ_REF, language="uz", duration=5.0, num_step=32,
                           guidance_scale=2.0, position_temperature=5.0)[0]
    ref_path = OUT / "uzbek_ref.wav"
    sf.write(str(ref_path), ref_audio, sr)
    print(f"[ref] Uzbek reference voice -> {ref_path} ({len(ref_audio)/sr:.1f}s)")

    # 2) Clone that voice for streaming (consistent voice across chunks)
    prompt = m.create_voice_clone_prompt(ref_audio=str(ref_path), ref_text=UZ_REF)

    # 3) Stream the Uzbek paragraph
    chunks = split(m, prompt, UZ_PARA, A.chunk_s)
    print(f"[split] {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f"   {i}: {c!r}")
    kw = dict(num_step=12, guidance_scale=2.0, t_shift=0.1, position_temperature=5.0,
              class_temperature=0.0, postprocess_output=True, language="uz")
    torch.manual_seed(0)
    for _ in stream(m, prompt, chunks, kw, first_step=6):   # warm
        pass
    torch.manual_seed(0)
    res = list(stream(m, prompt, chunks, kw, first_step=6))
    gts = np.array([r[2] for r in res]); durs = np.array([len(r[1]) / sr for r in res])
    ttfa, gaps, mg, cont = simulate_playback(gts, durs)

    # 4) Save cross-faded streamed audio
    full = cross_fade_chunks([r[1].reshape(1, -1) for r in res], sr)
    out_path = OUT / "uzbek_stream.wav"
    sf.write(str(out_path), np.asarray(full).squeeze(), sr)
    print(f"\n[stream] TTFA {ttfa*1000:.0f} ms · continuous={cont} (underrun {mg*1000:.0f} ms) · "
          f"audio {durs.sum():.1f}s · overall RTF {gts.sum()/durs.sum():.3f}")
    print(f"[saved] {out_path}")

    # 5) Intelligibility: Whisper Uzbek round-trip
    try:
        from quality import get_whisper, norm_text
        import jiwer
        hyp = get_whisper()(str(out_path), generate_kwargs={"language": "uzbek"})["text"]
        print(f"[ASR uz] heard: {hyp.strip()!r}")
        print(f"[WER vs text] {jiwer.wer(norm_text(UZ_PARA), norm_text(hyp))*100:.1f}%")
    except Exception as e:
        print(f"[ASR] skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
