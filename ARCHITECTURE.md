# ARCHITECTURE.md — OmniVoice TTS (Phase 0 understanding)

> Target model: **OmniVoice** (`k2-fsa/OmniVoice`, Apache-2.0) — massively-multilingual
> zero-shot TTS, "diffusion language model" style (masked discrete NAR).
> Paper: arXiv:2604.00688. Repo cloned to `./OmniVoice` (v0.1.5).
> Target HW: **1× NVIDIA L4** (Ada Lovelace, sm_89, 23 GB, fp8-capable), torch 2.8.0+cu128.
> Goal: **maximize concurrent real-time streams per L4 under a latency SLO.**
> Quality budget: **ΔUTMOS ≥ −0.05 AND ASR round-trip WER ≤ +0.5% abs** (lossy ops allowed within this).

Everything below is **FACT** (read directly from the cloned source / HF config / runtime
probe) unless explicitly marked **HYPOTHESIS**. File refs are `OmniVoice/omnivoice/...`.

---

## 1. What the model is (FACT)

OmniVoice maps text → multi-codebook acoustic tokens **non-autoregressively** via
**iterative masked unmasking** (MaskGIT / discrete-diffusion-LM style), then a neural
codec decodes tokens → 24 kHz waveform. There is **no autoregressive token loop** and
**no KV-cache-grows-per-step** decode; instead a fixed-length masked token grid is
refined over `num_step` full-sequence forward passes.

### Backbone (FACT — `config.json`, `models/omnivoice.py`)
- LLM backbone = **`Qwen3ForCausalLM`** (i.e. **Qwen3-0.6B**), used via `AutoModel`,
  run **bidirectionally / non-causally** (full attention, all layers):
  - hidden_size **1024**, **28** layers, **16** attention heads, **8** KV heads (**GQA**),
    **head_dim 128** (Qwen3 decouples head_dim from hidden/num_heads → q proj = 16·128),
    intermediate_size **3072**, RoPE θ=1e6, vocab 151676, max_pos 40960.
  - config `torch_dtype: float32` (weights ship fp32, 3.1 GB on disk); **loaded as fp16**
    by all CLI paths (`infer.py`, `demo.py`). Total **812.9 M params** (runtime probe).
  - **No KV cache** (FACT, verified): `_generate_iterative` passes no `past_key_values`;
    bidirectional embeddings change as tokens commit, so every step re-attends the full
    sequence. (Prefix reuse is therefore not free — see §6.)
- Audio I/O heads bolted on (`OmniVoice.__init__`, omnivoice.py:205):
  - `audio_embeddings = nn.Embedding(8 * 1025, 1024)` — 8 codebooks × vocab 1025.
    Per position, the 8 codebook IDs are offset by `codebook_layer_offsets` and **summed**
    into one hidden vector (`_prepare_embed_inputs`, omnivoice.py:360).
  - `audio_heads = nn.Linear(1024, 8 * 1025, bias=False)` → logits `[B,S,8,1025]`.
- `num_audio_codebook=8`, `audio_vocab_size=1025`, `audio_mask_id=1024`,
  `audio_codebook_weights=[8,8,6,6,4,4,2,2]`.
- **Total ≈ 0.6 B params** → tiny relative to 23 GB. **Implication:** at low batch the
  model is almost certainly **launch-overhead / host-bound**, not compute-bound; VRAM is
  not the constraint, so we have large room to push concurrency (the stated goal).

### Audio codec (FACT — omnivoice.py:264–283, 690–741 + runtime probe)
- `HiggsAudioV2TokenizerModel` from **`eustlb/higgs-audio-v2-tokenizer`**: DAC-style neural
  codec, **ConvTranspose decoder with 960× upsample** (8·5·4·2·3) + HuBERT semantic branch.
  Codec has 9 codebooks; the LLM models **8**. **24 kHz, frame_rate = 25 Hz**, hop 960 (FACT).
  - `encode(wav)` → `audio_codes (C=8, T)` for the reference (voice-clone) audio.
  - `decode(tokens)` → `audio_values` waveform @ 24 kHz.
- Encode runs once per request (ref audio); decode runs once per request.
- **PER-ITEM, not batched (FACT — `_decode_and_post_process` called in a `for i` loop in
  `generate`):** codec decode + CPU silence-removal/postprocess run sequentially per
  utterance → expected to scale ~linearly with B and become a real cost at high batch.
  Batching the decode + parallelizing postprocess is a concurrency lever (see §4 H8).

### Attention implementation (FACT — runtime probe)
- `flash_attn` is **NOT installed** → model runs on **SDPA**. Inference passes an explicit
  dense bool mask `attention_mask [2B,1,S,S]` (omnivoice.py:1199), so SDPA cannot use its
  fast flash kernel and falls to the mem-efficient/math path. `flex_attention` is only used
  on the training/packed path (`document_ids`), not in `_generate_iterative`.
- `flex_attention` IS available in this env; `torch._scaled_mm` + `torch.float8_e4m3fn`
  present → **fp8 GEMM is possible on Ada**. Triton 3.4 present → `torch.compile` works.

---

## 2. End-to-end inference path (FACT — `generate` → `_generate_iterative`)

For a single utterance (`model.generate`, omnivoice.py:476):

1. **Preprocess** (`_preprocess_all`, CPU): resolve language; build voice-clone prompt
   (`create_voice_clone_prompt`) — load/resample ref wav, silence-trim, **codec.encode** →
   `ref_audio_tokens (8,Tref)`; estimate target length via **`RuleDurationEstimator`**
   (rule-based, CPU, cheap) → `target_lens` (audio frames).
2. **Route by length**: items with est. audio ≤ `audio_chunk_threshold` (30 s) → single
   pass; longer → `_generate_chunked` (~15 s chunks, sequential, cross-faded).
3. **Build inputs** (`_prepare_inference_inputs`, per item): token sequence =
   `[<|denoise|> <|lang|> <|instruct|>] + [<|text_start|> ref_text+text <|text_end|>] +
   [ref_audio_tokens] + [target = all MASK ×num_target]`. Text tokens are repeated across
   all 8 codebook rows; audio rows carry the codebook IDs.
4. **CFG batch assembly** (`_generate_iterative`, omnivoice.py:1190): stack a **`2B`** batch
   = B **conditional** (full prefix+target) + B **unconditional** (target-only, length
   `u_len`), padded to `max_c_len`, with a dense bool `attention_mask [2B,1,S,S]`.
   → **CFG is already fused into one forward** (no separate uncond pass).
5. **Iterative decode** — `for step in range(num_step=32)`:
   a. **One full forward** `self(input_ids, audio_mask, attention_mask)` over the whole
      `[2B,8,max_c_len]` sequence → `audio_logits [2B,8,S,1025]`, **cast to float32**.
   b. **Per-item Python loop** (`for i in range(B)`): slice cond/uncond target logits →
      **CFG combine** (`_predict_tokens_with_scoring`: `c + scale·(c−u)` in log-prob space)
      → confidence scores − `layer_penalty·layer_id` → **Gumbel position noise**
      (`position_temperature=5.0`, **stochastic**) → **top-k unmask** `k=schedule[i][step]`
      tokens → scatter predicted tokens into `tokens` and **write back into BOTH** the cond
      and uncond slices of `batch_input_ids`.
   - Unmask schedule (`_get_time_steps`, t_shift=0.1) front-loads tokens; total unmasked
     over 32 steps = `target_len × 8`.
6. **Codec decode + post** (`_decode_and_post_process`): `codec.decode(tokens)` → waveform
   → silence-removal / volume / fade-pad (CPU). Returns `np.ndarray (T,)` @ 24 kHz.

**Compute accounting per utterance (FACT/derived):**
`num_step (32) × 1 forward` of a 0.6 B Qwen3 over a **short** sequence (≈ text + ref_frames
+ target_frames; e.g. ~10 s target @ ~25 Hz ≈ 250 frames + ~125 ref + ~30 text ≈ **~400
positions**) at batch `2B`, **plus** the per-step host-side scatter loop, **plus** one codec
encode + one codec decode. CFG already doubles the effective batch (2B).

---

## 3. Optimization knobs that already exist (FACT — `OmniVoiceGenerationConfig`)

| Knob | Default | Lever |
|---|---|---|
| `num_step` | **32** | iterative steps; doc says **16** is fine → ~2× fewer forwards (LOSSY, gated) |
| `guidance_scale` | **2.0** | CFG; 0 disables uncond stream → halves batch (LOSSY, gated) |
| `t_shift` | 0.1 | noise schedule (quality-neutral-ish) |
| `position_temperature` | **5.0** | Gumbel position noise → **non-deterministic**; 0 = greedy/deterministic |
| `class_temperature` | 0.0 | token sampling; 0 = greedy argmax (deterministic) |
| `layer_penalty_factor` | 5.0 | unmask lower codebooks first |
| `duration` / `speed` | None | fixes target_len (controls seq length) |

**Reproducibility note (FACT):** with `position_temperature>0` the decode is **stochastic**
(`_gumbel_sample` uses `torch.rand_like`). For the benchmark's fixed comparison and for any
*lossless* numerical-equivalence check, we must **fix the torch seed** and/or set
`position_temperature=0` (greedy). The quality gate will compare on fixed seeds and on
several inputs.

---

## 4. Ranked bottleneck hypotheses (HYPOTHESIS — to be confirmed by profiling next)

Ordered by expected payoff for the **max-concurrency-under-SLO** goal. The profiler, not
this list, picks the next rung (CLAUDE.md §6).

1. **Kernel-launch / host overhead dominates at low batch (H1).** A 0.6 B model over ~400
   positions is far below the L4's roofline; 32 steps × (1 forward + a Python per-item loop
   of topk/gumbel/masked_fill/scatter) means hundreds of tiny kernel launches + host sync
   per utterance. **Fix:** `torch.compile` the forward; **CUDA graphs** (`mode="reduce-
   overhead"`) for the fixed-shape repeated step; move/curtail the host scatter loop. Mostly
   **lossless**. *Evidence needed:* nsys timeline showing GPU gaps + py-spy on the host loop.
2. **Fewer decode steps `num_step` 32→16→(8) (H2).** Directly linear on the #1 cost (forward
   passes). Doc claims 16 is fine. **LOSSY**, gated by ΔUTMOS/WER. Likely the single biggest
   single-knob win. *Evidence needed:* quality-gate sweep over num_step.
3. **LM head computed over the whole sequence (H3).** `audio_heads` (1024→8200) runs on
   **all S positions** every step but only target positions are used. **Restrict head to
   target positions** → smaller GEMM each step. **Lossless.** *(Correction from research:
   the subsequent `.to(float32)` is on the AUDIO logits `[2B,8,S,1025]` — vocab 1025, not
   the 151676 text vocab — so the upcast itself is modest memory traffic, not a top cost.
   The wasted-head-GEMM-over-prefix is the real, but likely small, item here.)* *Evidence:*
   torch.profiler op share of `audio_heads`.
4. **Dense `[2B,1,S,S]` bool mask defeats fast attention (H4).** Forces SDPA off the flash
   path and materializes O((2B·S)²) mask; hurts most at **high batch** (the regime we care
   about). **Fix:** install/serve with FlashAttention-2 or flex/varlen packed attention,
   eliminate padding via length bucketing. Mostly **lossless**. *Evidence:* ncu/nsys on the
   attention kernels at B≥8.
5. **CFG doubles the batch (H5) — needs a CODE CHANGE, not the flag.** The `2B` batch
   (cond+uncond) is **unconditionally allocated (omnivoice.py:1191) and always run (1255)**;
   `guidance_scale` only gates the post-forward logit math (1300–1308). So
   `--guidance_scale 0` does **NOT** save compute (VERIFIED by research, adversarial verdict
   confirmed in code). To reclaim the ~2× on backbone forwards we must edit the loop to skip
   the uncond half (or run CFG only every Nth step / on a codebook subset). **LOSSY**, gated.
6. **Precision: fp16 → fp8 (e4m3) / int8 on Ada (H6).** Tiny model → quantization helps
   bandwidth & enables bigger batches; Ada has fp8 tensor cores (`_scaled_mm` available).
   **LOSSY**, gated; revisit only if profiling shows the backbone GEMMs/attention are the
   cost after H1–H4. *Evidence:* roofline + quality gate.
7. **Batching/scheduling for concurrency (H7).** Static batch is supported via the 2B path;
   for serving we want **dynamic batching + length bucketing** so the dense mask/padding
   doesn't waste compute. Directly serves the goal. **Lossless.**
8. **Codec encode/decode share (H8).** One encode + one decode per request; could matter at
   high throughput. Profile its share before touching. **Lossless** if optimized.

**Serving-stack note:** vLLM / SGLang / TensorRT-LLM target **autoregressive causal** LLM
decode (paged KV, continuous batching of growing sequences). OmniVoice is **bidirectional,
fixed-length, NAR** — those stacks do **not** fit its decode loop. The relevant runtimes are
the repo's own PyTorch path + `torch.compile`/CUDA graphs, and possibly ONNX Runtime /
TensorRT (static engine) for the fixed-shape step. (To be validated in the framework bakeoff.)

---

## 5. Phase-0 gate — can I explain the full path? (YES)

text+lang+instruct+ref-text tokens & codec-encoded ref-audio tokens form a prefix; a
fixed-length all-MASK target grid is appended; a 0.6 B Qwen3 bidirectional backbone refines
the masked acoustic tokens over 32 full-sequence forward passes (CFG batched as 2B,
confidence-ordered top-k unmasking with a per-codebook penalty), then the Higgs-Audio-V2
codec decodes the 8-codebook tokens to a 24 kHz waveform. Dominant expected cost: the
**repeated short forward passes** (launch/host-bound at low batch) — to be confirmed by
`profile-bottleneck` against the baseline.

## 6. Open questions to resolve from runtime (tracked)
- Exact codec `frame_rate`/`hop_length` (→ frames-per-second, real seq lengths).
- Which SDPA backend HF selects for the 4D bool mask; does `torch.compile` graph-break on
  the forward; does CUDA-graph capture work with the per-step write-back.
- Whether prefix (text/ref) hidden states can be cached across steps given **bidirectional**
  attention (prefix attends to changing target → likely NOT without an attention-structure
  change; revisit as a budgeted-lossy option).
</content>
</invoke>
