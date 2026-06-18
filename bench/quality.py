"""Quality gate for OmniVoice optimizations (CLAUDE.md §7).

Budget (set by the human): a change PASSES iff
    ΔUTMOS  >= -0.05   AND   ΔWER(round-trip) <= +0.5% absolute
measured vs the fp16 baseline on the SAME fixed text set (bench/inputs.TEXTS),
generated in voice-clone mode with the fixed reference (bench/assets/ref.wav).

Reuses the model's OWN UTMOS (omnivoice.eval.models.utmos.UTMOS22Strong + the
k2-fsa/TTS_eval_models checkpoint) so naturalness deltas are comparable to the
paper. Round-trip WER = WER(Whisper(generated), input_text), normalized identically
for baseline and variant so the delta is robust to the normalizer choice.

Modes:
  run    --variant V [--num-step .. --guidance-scale .. --dtype .. --compile ..]
         generate clips for ONE config, score, write bench/quality/V.json
  multi  --prefix P --num-steps 16,12,8 [--guidance-scale .. --compile ..]
         load OmniVoice+UTMOS+Whisper ONCE, sweep num_step (or guidance), write P_s<N>.json each
  compare --baseline B --variant V          print PASS/FAIL vs budget
"""
import argparse, json, sys, pathlib, re
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import TEXTS, REF_TEXT  # noqa: E402

QDIR = HERE / "quality"
ASSET_REF = HERE / "assets" / "ref.wav"
UTMOS_CKPT = "mos/utmos22_strong_step7459_v1.pt"
BUDGET = {"d_utmos_min": -0.05, "d_wer_max": 0.5}  # WER in % absolute

_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)
_CACHE = {}


def norm_text(t: str) -> str:
    t = t.lower().strip()
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------- loaders (cached) ---------------------------
def get_omnivoice(model_id, dtype, attn, compile_mode, fp8=False, cfg_steps=0):
    key = ("ov", model_id, dtype, attn, compile_mode, fp8, cfg_steps)
    if key in _CACHE:
        return _CACHE[key]
    from omnivoice.models.omnivoice import OmniVoice
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    kw = dict(device_map="cuda:0", dtype=dt)
    if attn:
        kw["attn_implementation"] = attn
    m = OmniVoice.from_pretrained(model_id, **kw)
    m.eval()
    if cfg_steps and cfg_steps > 0:
        from patches import apply_cfg_schedule
        apply_cfg_schedule(m, cfg_steps)
        print(f"[cfg-schedule] CFG only on first {cfg_steps} steps")
    if fp8:
        from torchao.quantization import quantize_, float8_dynamic_activation_float8_weight
        quantize_(m.llm, float8_dynamic_activation_float8_weight())
        print("[fp8] torchao float8 dynamic applied to model.llm")
    if compile_mode and compile_mode != "none":
        m.llm = torch.compile(m.llm, mode=compile_mode)
    prompt = m.create_voice_clone_prompt(ref_audio=str(ASSET_REF), ref_text=REF_TEXT,
                                         preprocess_prompt=True)
    _CACHE[key] = (m, prompt)
    return m, prompt


def get_utmos():
    if "utmos" in _CACHE:
        return _CACHE["utmos"]
    from omnivoice.eval.models.utmos import UTMOS22Strong
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download("k2-fsa/TTS_eval_models", UTMOS_CKPT)
    model = UTMOS22Strong()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to("cuda:0").eval()
    _CACHE["utmos"] = model
    return model


def get_whisper():
    if "whisper" in _CACHE:
        return _CACHE["whisper"]
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   dtype=torch.float16, device="cuda:0")
    _CACHE["whisper"] = asr
    return asr


# ------------------------------- gen + score --------------------------------
def gen_clips(m, prompt, outdir, num_step, guidance_scale, t_shift,
              position_temperature, class_temperature, seed):
    import soundfile as sf
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    torch.manual_seed(seed)
    np.random.seed(seed)
    for i, text in enumerate(TEXTS):
        audio = m.generate(text=text, voice_clone_prompt=prompt, num_step=num_step,
                           guidance_scale=guidance_scale, t_shift=t_shift,
                           position_temperature=position_temperature,
                           class_temperature=class_temperature, postprocess_output=True)
        wid = f"clip_{i:02d}"
        sf.write(str(outdir / f"{wid}.wav"), audio[0], m.sampling_rate)
        manifest.append({"id": wid, "text": text})
    (outdir / "manifest.jsonl").write_text("\n".join(json.dumps(x) for x in manifest))
    return manifest


def score(outdir, manifest):
    from omnivoice.eval.utils import load_eval_waveform
    utmos_model = get_utmos()
    asr = get_whisper()
    import jiwer
    utmos, wers = [], []
    with torch.no_grad():
        for mf in manifest:
            import soundfile as _sf
            info = _sf.info(str(outdir / f"{mf['id']}.wav"))
            if info.frames < 1600:  # < 0.1 s @16k => degenerate/empty generation
                utmos.append(1.0)
                wers.append({"id": mf["id"], "wer": 100.0, "ref": norm_text(mf["text"]),
                             "hyp": "<EMPTY/DEGENERATE OUTPUT>"})
                continue
            wav = load_eval_waveform(str(outdir / f"{mf['id']}.wav"), 16000, device="cuda:0")
            utmos.append(utmos_model(wav.unsqueeze(0), 16000).item())
            hyp = asr(str(outdir / f"{mf['id']}.wav"),
                      generate_kwargs={"language": "english"})["text"]
            ref_n, hyp_n = norm_text(mf["text"]), norm_text(hyp)
            wers.append({"id": mf["id"], "wer": jiwer.wer(ref_n, hyp_n) * 100.0,
                         "ref": ref_n, "hyp": hyp_n})
    return utmos, wers


def write_result(variant, cfg, utmos, wers, manifest):
    res = {"variant": variant, "config": cfg,
           "utmos_mean": round(float(np.mean(utmos)), 4),
           "utmos_per": [round(x, 3) for x in utmos],
           "wer_mean": round(float(np.mean([w["wer"] for w in wers])), 4),
           "wer_per": wers, "n": len(manifest)}
    QDIR.mkdir(parents=True, exist_ok=True)
    (QDIR / f"{variant}.json").write_text(json.dumps(res, indent=2))
    print(f"[{variant}] UTMOS={res['utmos_mean']:.3f}  WER={res['wer_mean']:.2f}%  (n={res['n']})", flush=True)
    return res


def verdict(base, var):
    d_utmos = var["utmos_mean"] - base["utmos_mean"]
    d_wer = var["wer_mean"] - base["wer_mean"]
    ok = (d_utmos >= BUDGET["d_utmos_min"]) and (d_wer <= BUDGET["d_wer_max"])
    return d_utmos, d_wer, ("PASS" if ok else "FAIL")


def cmd_run(a):
    m, prompt = get_omnivoice(a.model, a.dtype, a.attn, a.compile, a.fp8, a.cfg_steps)
    outdir = QDIR / a.variant
    mani = gen_clips(m, prompt, outdir, a.num_step, a.guidance_scale, a.t_shift,
                     a.position_temperature, a.class_temperature, a.seed)
    utmos, wers = score(outdir, mani)
    write_result(a.variant, {"num_step": a.num_step, "guidance_scale": a.guidance_scale,
                             "dtype": a.dtype, "compile": a.compile}, utmos, wers, mani)


def cmd_multi(a):
    m, prompt = get_omnivoice(a.model, a.dtype, a.attn, a.compile, a.fp8, a.cfg_steps)
    ref = json.loads((QDIR / f"{a.ref}.json").read_text()) if a.ref else None
    steps = [int(x) for x in a.num_steps.split(",")]
    print(f"{'variant':<24} {'UTMOS':>7} {'dUTMOS':>7} {'WER%':>6} {'dWER':>6} {'verdict':>7}")
    for n in steps:
        variant = f"{a.prefix}_s{n}"
        outdir = QDIR / variant
        mani = gen_clips(m, prompt, outdir, n, a.guidance_scale, a.t_shift,
                         a.position_temperature, a.class_temperature, a.seed)
        utmos, wers = score(outdir, mani)
        res = write_result(variant, {"num_step": n, "guidance_scale": a.guidance_scale,
                                     "dtype": a.dtype, "compile": a.compile}, utmos, wers, mani)
        if ref:
            du, dw, v = verdict(ref, res)
            print(f"{variant:<24} {res['utmos_mean']:>7.3f} {du:>+7.3f} {res['wer_mean']:>6.2f} {dw:>+6.2f} {v:>7}", flush=True)


def cmd_compare(a):
    base = json.loads((QDIR / f"{a.baseline}.json").read_text())
    var = json.loads((QDIR / f"{a.variant}.json").read_text())
    du, dw, v = verdict(base, var)
    print(f"=== Quality gate: {a.variant} vs {a.baseline} ===")
    print(f"UTMOS: {base['utmos_mean']:.3f} -> {var['utmos_mean']:.3f}  (Δ={du:+.3f}, budget ≥ {BUDGET['d_utmos_min']:+.2f})")
    print(f"WER  : {base['wer_mean']:.2f}% -> {var['wer_mean']:.2f}%  (Δ={dw:+.2f} abs, budget ≤ +{BUDGET['d_wer_max']:.2f})")
    print(f"VERDICT: {v}")


def add_gen_args(p):
    p.add_argument("--model", default="k2-fsa/OmniVoice")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--t-shift", type=float, default=0.1)
    p.add_argument("--position-temperature", type=float, default=5.0)
    p.add_argument("--class-temperature", type=float, default=0.0)
    p.add_argument("--attn", default=None)
    p.add_argument("--compile", default="none")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--cfg-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--variant", required=True); r.add_argument("--num-step", type=int, default=32); add_gen_args(r)
    mu = sub.add_parser("multi"); mu.add_argument("--prefix", required=True); mu.add_argument("--num-steps", required=True); mu.add_argument("--ref", default=None); add_gen_args(mu)
    c = sub.add_parser("compare"); c.add_argument("--baseline", required=True); c.add_argument("--variant", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "multi": cmd_multi, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
