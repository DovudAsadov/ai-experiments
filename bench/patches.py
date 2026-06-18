"""Lossless optimization: vectorize the per-item Python epilogue in OmniVoice's
masked-NAR decode loop (`_generate_iterative`).

The shipped loop does, per decode step, a Python `for i in range(B)` over batch items
running topk/gumbel/masked_fill/scatter as many tiny ops — host overhead that leaves the
GPU idle at low/mid batch (profiler: util 25–88% with compile). This replaces that inner
loop with **batched** gather/scatter tensor ops, identical math, applied across all B at
once. Requires equal target lengths across the batch (true for fixed-duration or
length-bucketed serving); falls back to the original method otherwise.

Apply with `apply_vectorized_epilogue(model)`. Numerically identical to the original under
greedy decoding (verified by tools/verify_epilogue.py). Behind a flag in the harness.
"""
import math
import torch

import omnivoice.models.omnivoice as M
from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample


def _vectorized_generate_iterative(self, task, gen_config):
    B = task.batch_size
    target_lens = task.target_lens
    # Vectorized path needs equal target lengths; else fall back to the original.
    if len(set(target_lens)) != 1:
        return self._orig_generate_iterative(task, gen_config)
    T = target_lens[0]

    inputs_list = [
        self._prepare_inference_inputs(
            task.texts[i], target_lens[i], task.ref_texts[i], task.ref_audio_tokens[i],
            task.langs[i], task.instructs[i], gen_config.denoise,
        )
        for i in range(B)
    ]
    C = self.config.num_audio_codebook
    mask_id = self.config.audio_mask_id
    dev = self.device

    c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
    max_c_len = max(c_lens)

    batch_input_ids = torch.full((2 * B, C, max_c_len), mask_id, dtype=torch.long, device=dev)
    batch_audio_mask = torch.zeros((2 * B, max_c_len), dtype=torch.bool, device=dev)
    batch_attention_mask = torch.zeros((2 * B, 1, max_c_len, max_c_len), dtype=torch.bool, device=dev)
    for i, inp in enumerate(inputs_list):
        c_len, u_len = c_lens[i], T
        batch_input_ids[i, :, :c_len] = inp["input_ids"]
        batch_audio_mask[i, :c_len] = inp["audio_mask"]
        batch_attention_mask[i, :, :c_len, :c_len] = True
        batch_input_ids[B + i, :, :u_len] = inp["input_ids"][..., -u_len:]
        batch_audio_mask[B + i, :u_len] = inp["audio_mask"][..., -u_len:]
        batch_attention_mask[B + i, :, :u_len, :u_len] = True
        if max_c_len > u_len:
            pad_diag = torch.arange(u_len, max_c_len, device=dev)
            batch_attention_mask[B + i, :, pad_diag, pad_diag] = True

    tokens = torch.full((B, C, T), mask_id, dtype=torch.long, device=dev)

    timesteps = _get_time_steps(0.0, 1.0, gen_config.num_step, gen_config.t_shift).tolist()
    total_mask = T * C
    sched = []  # same for all items (equal T)
    rem = total_mask
    for step in range(gen_config.num_step):
        num = rem if step == gen_config.num_step - 1 else min(
            math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
        sched.append(int(num)); rem -= int(num)

    layer_ids = torch.arange(C, device=dev).view(1, -1, 1)
    c_lens_t = torch.tensor(c_lens, device=dev)  # [B]

    # cond target positions per item: [c_len_i - T, ..., c_len_i - 1]  -> [B, T]
    cond_pos = (c_lens_t - T).view(B, 1) + torch.arange(T, device=dev).view(1, T)  # [B,T]
    cond_idx_CTV = None  # built lazily per V at first use

    for step in range(gen_config.num_step):
        batch_logits = self(
            input_ids=batch_input_ids, audio_mask=batch_audio_mask,
            attention_mask=batch_attention_mask,
        ).logits.to(torch.float32)  # [2B, C, S, V]
        k = sched[step]
        if k <= 0:
            continue
        V = batch_logits.size(-1)

        # cond target logits via gather along seq dim: [B,C,T,V]
        if cond_idx_CTV is None or cond_idx_CTV.size(-1) != V:
            cond_idx_CTV = cond_pos.view(B, 1, T, 1).expand(B, C, T, V)
        c_logits = torch.gather(batch_logits[:B], 2, cond_idx_CTV)
        u_logits = batch_logits[B:2 * B, :, :T, :]

        pred_tokens, scores = self._predict_tokens_with_scoring(c_logits, u_logits, gen_config)  # [B,C,T]
        scores = scores - (layer_ids * gen_config.layer_penalty_factor)
        if gen_config.position_temperature > 0.0:
            scores = _gumbel_sample(scores, gen_config.position_temperature)

        # don't re-pick already-decoded positions
        scores = scores.masked_fill(tokens != mask_id, -float("inf"))

        # top-k positions per item over the flattened (C*T) grid
        scores_flat = scores.reshape(B, C * T)
        pred_flat = pred_tokens.reshape(B, C * T)
        tok_flat = tokens.reshape(B, C * T)
        topk_idx = torch.topk(scores_flat, k, dim=1).indices  # [B,k]
        tok_flat.scatter_(1, topk_idx, pred_flat.gather(1, topk_idx))
        tokens = tok_flat.view(B, C, T)

        # write committed tokens back into BOTH cond (gathered positions) and uncond slices
        batch_input_ids[:B].scatter_(2, cond_pos.view(B, 1, T).expand(B, C, T), tokens)
        batch_input_ids[B:2 * B, :, :T] = tokens

    return [tokens[i, :, :T] for i in range(B)]


def make_cfg_schedule_generate(cfg_steps):
    """Patched `_generate_iterative` that runs the unconditional (CFG) forward only on the
    first `cfg_steps` steps, then conditional-only — saving the uncond half of the batch on
    late steps (the schedule front-loads token commitment, so late CFG may be unnecessary).
    Budgeted-lossy: gated by the quality harness. Original per-item epilogue kept."""
    from dataclasses import replace

    def _gen(self, task, gen_config):
        B = task.batch_size
        inputs_list = [
            self._prepare_inference_inputs(
                task.texts[i], task.target_lens[i], task.ref_texts[i], task.ref_audio_tokens[i],
                task.langs[i], task.instructs[i], gen_config.denoise,
            ) for i in range(B)
        ]
        C = self.config.num_audio_codebook
        mask_id = self.config.audio_mask_id
        dev = self.device
        c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
        max_c_len = max(c_lens)
        gcfg0 = replace(gen_config, guidance_scale=0.0)

        batch_input_ids = torch.full((2 * B, C, max_c_len), mask_id, dtype=torch.long, device=dev)
        batch_audio_mask = torch.zeros((2 * B, max_c_len), dtype=torch.bool, device=dev)
        batch_attention_mask = torch.zeros((2 * B, 1, max_c_len, max_c_len), dtype=torch.bool, device=dev)
        for i, inp in enumerate(inputs_list):
            c_len, u_len = c_lens[i], task.target_lens[i]
            batch_input_ids[i, :, :c_len] = inp["input_ids"]
            batch_audio_mask[i, :c_len] = inp["audio_mask"]
            batch_attention_mask[i, :, :c_len, :c_len] = True
            batch_input_ids[B + i, :, :u_len] = inp["input_ids"][..., -u_len:]
            batch_audio_mask[B + i, :u_len] = inp["audio_mask"][..., -u_len:]
            batch_attention_mask[B + i, :, :u_len, :u_len] = True
            if max_c_len > u_len:
                pad_diag = torch.arange(u_len, max_c_len, device=dev)
                batch_attention_mask[B + i, :, pad_diag, pad_diag] = True

        tokens = torch.full((B, C, max(task.target_lens)), mask_id, dtype=torch.long, device=dev)
        timesteps = _get_time_steps(0.0, 1.0, gen_config.num_step, gen_config.t_shift).tolist()
        schedules = []
        for t_len in task.target_lens:
            total = t_len * C; rem = total; s = []
            for step in range(gen_config.num_step):
                num = rem if step == gen_config.num_step - 1 else min(
                    math.ceil(total * (timesteps[step + 1] - timesteps[step])), rem)
                s.append(int(num)); rem -= int(num)
            schedules.append(s)
        layer_ids = torch.arange(C, device=dev).view(1, -1, 1)

        for step in range(gen_config.num_step):
            use_cfg = step < cfg_steps
            if use_cfg:
                logits = self(input_ids=batch_input_ids, audio_mask=batch_audio_mask,
                              attention_mask=batch_attention_mask).logits.to(torch.float32)
            else:  # conditional half only -> half the forward batch
                logits = self(input_ids=batch_input_ids[:B], audio_mask=batch_audio_mask[:B],
                              attention_mask=batch_attention_mask[:B]).logits.to(torch.float32)
            for i in range(B):
                k = schedules[i][step]
                if k <= 0:
                    continue
                c_len, t_len = c_lens[i], task.target_lens[i]
                c_logits = logits[i:i + 1, :, c_len - t_len:c_len, :]
                if use_cfg:
                    u_logits = logits[B + i:B + i + 1, :, :t_len, :]
                    pred, scores = self._predict_tokens_with_scoring(c_logits, u_logits, gen_config)
                else:
                    pred, scores = self._predict_tokens_with_scoring(c_logits, c_logits, gcfg0)
                scores = scores - (layer_ids * gen_config.layer_penalty_factor)
                if gen_config.position_temperature > 0.0:
                    scores = _gumbel_sample(scores, gen_config.position_temperature)
                samp = tokens[i:i + 1, :, :t_len]
                scores.masked_fill_(samp != mask_id, -float("inf"))
                _, topk_idx = torch.topk(scores.flatten(), k)
                ft = samp.flatten(); ft[topk_idx] = pred.flatten()[topk_idx]
                samp.copy_(ft.view_as(samp))
                tokens[i:i + 1, :, :t_len] = samp
                batch_input_ids[i:i + 1, :, c_len - t_len:c_len] = samp
                batch_input_ids[B + i:B + i + 1, :, :t_len] = samp
        return [tokens[i, :, : task.target_lens[i]] for i in range(B)]
    return _gen


def apply_cfg_schedule(model, cfg_steps):
    if not hasattr(model, "_orig_generate_iterative"):
        model._orig_generate_iterative = model._generate_iterative
    import types
    model._generate_iterative = types.MethodType(make_cfg_schedule_generate(cfg_steps), model)
    return model


def apply_vectorized_epilogue(model):
    if not hasattr(model, "_orig_generate_iterative"):
        model._orig_generate_iterative = model._generate_iterative
    import types
    model._generate_iterative = types.MethodType(_vectorized_generate_iterative, model)
    return model


# ---------------------------------------------------------------------------
# Block-causal decode (true incremental streaming WITHIN one utterance)
# ---------------------------------------------------------------------------
def make_block_causal_generate(block_frames=25, steps_per_block=8, emit_cb=None):
    """Decode the target token grid LEFT-TO-RIGHT in blocks instead of refining the whole
    grid globally. Block b is decoded (full diffusion refinement, bidirectional) attending to
    [prefix + blocks 0..b]; future blocks are absent (causal by truncation). Once a block is
    finalized it is frozen and (via emit_cb) can be vocoded+streamed immediately — true
    in-utterance streaming, and prosody flows over the full preceding context.

    OFF-DISTRIBUTION (the model was trained fully bidirectional over the target) → quality must
    be gated. This variant recomputes earlier blocks each step (no KV cache) — it is a QUALITY
    PROBE; the efficient version caches prefix+earlier K/V (block-causal mask). B=1 only.
    """
    def _gen(self, task, gen_config):
        if task.batch_size != 1:
            return self._orig_generate_iterative(task, gen_config)
        C = self.config.num_audio_codebook
        mask_id = self.config.audio_mask_id
        dev = self.device
        spb = steps_per_block

        inp = self._prepare_inference_inputs(
            task.texts[0], task.target_lens[0], task.ref_texts[0], task.ref_audio_tokens[0],
            task.langs[0], task.instructs[0], gen_config.denoise)
        full_ids = inp["input_ids"]            # [1, C, c_len]
        T = task.target_lens[0]
        c_len = full_ids.size(2)
        prefix_len = c_len - T
        prefix_ids = full_ids[:, :, :prefix_len]
        tokens = torch.full((1, C, T), mask_id, dtype=torch.long, device=dev)
        layer_ids = torch.arange(C, device=dev).view(1, -1, 1)
        n_blocks = math.ceil(T / block_frames)

        def fwd_full(ids, audio_start):
            """Bidirectional forward over a truncated seq; audio_start = first target position."""
            L = ids.size(2)
            amask = torch.zeros(1, L, dtype=torch.bool, device=dev)
            amask[0, audio_start:] = True
            attn = torch.ones(1, 1, L, L, dtype=torch.bool, device=dev)
            return self(input_ids=ids, audio_mask=amask, attention_mask=attn).logits.to(torch.float32)

        for b in range(n_blocks):
            bs, be = b * block_frames, min((b + 1) * block_frames, T)
            blk = be - bs
            total_blk = blk * C
            ts = _get_time_steps(0.0, 1.0, spb, gen_config.t_shift).tolist()
            rem, sched = total_blk, []
            for s in range(spb):
                num = rem if s == spb - 1 else min(math.ceil(total_blk * (ts[s + 1] - ts[s])), rem)
                sched.append(int(num)); rem -= int(num)
            for s in range(spb):
                k = sched[s]
                if k <= 0:
                    continue
                cond_ids = torch.cat([prefix_ids, tokens[:, :, :be]], dim=2)     # [1,C, prefix_len+be]
                uncond_ids = tokens[:, :, :be]                                    # [1,C, be]
                c_log = fwd_full(cond_ids, prefix_len)[:, :, prefix_len + bs:prefix_len + be, :]
                u_log = fwd_full(uncond_ids, 0)[:, :, bs:be, :]
                pred, scores = self._predict_tokens_with_scoring(c_log, u_log, gen_config)
                scores = scores - (layer_ids * gen_config.layer_penalty_factor)
                if gen_config.position_temperature > 0.0:
                    scores = _gumbel_sample(scores, gen_config.position_temperature)
                cur = tokens[:, :, bs:be]
                scores.masked_fill_(cur != mask_id, -float("inf"))
                topk_idx = torch.topk(scores.flatten(), k).indices
                ft = cur.flatten(); ft[topk_idx] = pred.flatten()[topk_idx]
                tokens[:, :, bs:be] = ft.view_as(cur)
            if emit_cb is not None:
                emit_cb(b, tokens[:, :, bs:be].clone())
        return [tokens[0, :, :T]]
    return _gen


def apply_block_causal(model, block_frames=25, steps_per_block=8, emit_cb=None):
    if not hasattr(model, "_orig_generate_iterative"):
        model._orig_generate_iterative = model._generate_iterative
    import types
    model._generate_iterative = types.MethodType(
        make_block_causal_generate(block_frames, steps_per_block, emit_cb), model)
    return model
