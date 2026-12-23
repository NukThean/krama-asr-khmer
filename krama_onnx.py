"""Zero-PyTorch ONNX Runtime inference engine for Krama Khmer ASR v3 (INT8).

Requires only ``onnxruntime``, ``numpy``, ``soundfile``, ``soxr``, and ``huggingface_hub``.

Modes:
- ``mode="joint"``  (default when decoder loaded): Watanabe step-by-step joint CTC + 3L decoder beam search
- ``mode="beam5"``: CTC prefix beam-5 + 3L decoder rescoring
- ``mode="greedy"``: Encoder-only greedy CTC (fastest, ``load_decoder=False`` supported)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr
from huggingface_hub import snapshot_download

SAMPLE_RATE = 16000
_NEG_INF = -1e30


def _resolve_special_tokens(cfg: dict) -> dict:
    st = cfg.get("special_tokens")
    if isinstance(st, dict):
        blank_id = int(st.get("blank_id", 0))
        bos_id = int(st.get("bos_id", 1))
        eos_id = int(st.get("eos_id", 1))
        unk_id = int(st.get("unk_id", 2))
        pad_id = int(st.get("pad_id", int(cfg.get("vocab_size", 4096)) - 1))
        sids = frozenset(int(i) for i in st.get("special_ids", [blank_id, bos_id, eos_id, unk_id, pad_id]))
    elif int(cfg.get("vocab_size", 4096)) == 4096:
        blank_id, bos_id, eos_id, unk_id, pad_id = 0, 1, 1, 2, 4095
        sids = frozenset({0, 1, 2, 4095})
    else:
        blank_id, unk_id, bos_id, eos_id, pad_id = 0, 1, 2, 3, 4
        sids = frozenset({0, 1, 2, 3, 4})
    return {
        "blank_id": blank_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": unk_id,
        "pad_id": pad_id,
        "special_ids": sids,
    }


@dataclass
class KramaOnnxModel:
    """Loaded ONNX Runtime sessions and audio/vocabulary configuration."""

    encoder_sess: ort.InferenceSession
    decoder_sess: Optional[ort.InferenceSession]
    window: np.ndarray
    mel_filters: np.ndarray
    config: dict
    logmel_cfg: dict
    special_tokens: dict
    max_dec_len: int


def compute_logmel(
    wav_1d: np.ndarray,
    window: np.ndarray,
    mel_filters: np.ndarray,
    frame_length: int = 320,
    hop_length: int = 160,
    fft_length: int = 512,
    mel_floor: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy LogMel matching KramaKhmerASR/EmbeddingGemma-2: (feats [1, T, 128], mask [1, T])."""
    wav_f = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
    wav_len = int(wav_f.shape[0])
    pad_left = frame_length // 2
    n_mels = int(mel_filters.shape[1])

    padded = np.ascontiguousarray(np.pad(wav_f, (pad_left, 0)), dtype=np.float32)
    if padded.shape[0] < frame_length + 1:
        return np.zeros((1, 0, n_mels), dtype=np.float32), np.zeros((1, 0), dtype=bool)

    num_frames = (padded.shape[0] - (frame_length + 1)) // hop_length + 1
    step = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, frame_length),
        strides=(hop_length * step, step),
    )
    windowed = frames * window[None, :]
    spec = np.abs(np.fft.rfft(windowed, n=fft_length, axis=-1)).astype(np.float32)
    feats = np.log(spec @ mel_filters + np.float32(mel_floor)).astype(np.float32)

    frame_end = np.arange(num_frames, dtype=np.int64) * hop_length + frame_length
    mask = frame_end[None, :] < (wav_len + pad_left)
    feats_masked = (feats[None, :, :] * mask[..., None].astype(np.float32)).astype(np.float32)
    return np.ascontiguousarray(feats_masked, dtype=np.float32), np.ascontiguousarray(mask, dtype=bool)


def _logsumexp2(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _np_logsumexp(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    # Guard all -inf slices
    safe_m = np.where(np.isfinite(m), m, 0.0)
    out = np.squeeze(safe_m, axis=axis) + np.log(np.sum(np.exp(x - safe_m), axis=axis))
    return np.where(np.squeeze(m, axis=axis) <= _NEG_INF * 0.5, _NEG_INF, out)


def _greedy_ctc_decode(
    logits_tf: np.ndarray,
    blank_id: int,
    special_ids: frozenset[int],
    valid_mask_t: Optional[np.ndarray] = None,
) -> list[int]:
    t_len = int(np.sum(valid_mask_t)) if valid_mask_t is not None else int(logits_tf.shape[0])
    if t_len <= 0:
        return []
    seq = np.argmax(logits_tf[:t_len], axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for idx in seq:
        if idx != prev and idx != blank_id and idx not in special_ids:
            out.append(int(idx))
        prev = idx
    return out


def _prefix_ctc_beam_search(
    log_probs_tf: np.ndarray,
    blank_id: int,
    special_ids: frozenset[int],
    beam_size: int = 5,
    top_k: int = 24,
) -> list[tuple[tuple[int, ...], float]]:
    t_len, vocab_size = log_probs_tf.shape
    if t_len <= 0:
        return [((), 0.0)]

    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -float("inf"))}
    k_cand = min(top_k, vocab_size)

    for t in range(t_len):
        lp = log_probs_tf[t]
        lp_blank = float(lp[blank_id])
        top_idx = np.argpartition(-lp, k_cand - 1)[:k_cand] if k_cand < vocab_size else np.arange(vocab_size)
        top_pairs = [
            (int(c), float(lp[c]))
            for c in top_idx.tolist()
            if int(c) != blank_id and int(c) not in special_ids
        ]

        next_beam: dict[tuple[int, ...], list[float]] = {}
        for prefix, (p_b, p_nb) in beam.items():
            p_tot = _logsumexp2(p_b, p_nb)
            entry = next_beam.setdefault(prefix, [-float("inf"), -float("inf")])
            entry[0] = _logsumexp2(entry[0], p_tot + lp_blank)

            for c, val in top_pairs:
                if prefix and prefix[-1] == c:
                    ext = prefix + (c,)
                    ext_entry = next_beam.setdefault(ext, [-float("inf"), -float("inf")])
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_b + val)
                    same_entry = next_beam[prefix]
                    same_entry[1] = _logsumexp2(same_entry[1], p_nb + val)
                else:
                    ext = prefix + (c,)
                    ext_entry = next_beam.setdefault(ext, [-float("inf"), -float("inf")])
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_tot + val)

        scored = sorted(next_beam.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]), reverse=True)[:beam_size]
        beam = {k: (v[0], v[1]) for k, v in scored}

    results = [(prefix, _logsumexp2(p_b, p_nb)) for prefix, (p_b, p_nb) in beam.items()]
    results.sort(key=lambda item: item[1], reverse=True)
    return results or [((), 0.0)]


def _rescore_candidates_with_decoder(
    model: KramaOnnxModel,
    cands: list[tuple[tuple[int, ...], float]],
    hidden_l6_1d: np.ndarray,
    enc_mask_1d: np.ndarray,
    ctc_weight: float,
    dec_weight: float,
    length_bonus: float,
) -> tuple[int, ...]:
    if model.decoder_sess is None:
        raise RuntimeError("Decoder session is not loaded. Pass load_decoder=True to load_model().")
    st = model.special_tokens
    bos_id, eos_id, pad_id = st["bos_id"], st["eos_id"], st["pad_id"]
    forbidden = [m for m in (st["blank_id"], st["unk_id"], pad_id) if m != eos_id]

    k_beams = len(cands)
    trimmed = [list(seq)[: max(0, model.max_dec_len - 1)] for seq, _ in cands]
    max_len = max((len(s) + 1 for s in trimmed), default=1)

    dec_in = np.full((k_beams, max_len), pad_id, dtype=np.int64)
    dec_tgt = np.full((k_beams, max_len), pad_id, dtype=np.int64)
    seq_lens: list[int] = []
    for k, seq in enumerate(trimmed):
        in_row = [bos_id] + seq
        tgt_row = seq + [eos_id]
        seq_lens.append(len(in_row))
        dec_in[k, : len(in_row)] = np.asarray(in_row, dtype=np.int64)
        dec_tgt[k, : len(tgt_row)] = np.asarray(tgt_row, dtype=np.int64)

    enc_rep = np.ascontiguousarray(np.repeat(hidden_l6_1d[None, :, :], k_beams, axis=0), dtype=np.float32)
    mask_rep = np.ascontiguousarray(np.repeat(enc_mask_1d[None, :], k_beams, axis=0), dtype=bool)
    dec_logits = model.decoder_sess.run(
        ["logits"],
        {"input_ids": dec_in, "encoder_hidden": enc_rep, "encoder_mask": mask_rep},
    )[0].astype(np.float32)
    for mid in forbidden:
        if 0 <= mid < dec_logits.shape[-1]:
            dec_logits[..., mid] = -np.inf
    dec_lp = _log_softmax(dec_logits, axis=-1)

    best_score = -float("inf")
    best_seq = cands[0][0]
    for k, (seq, ctc_score) in enumerate(cands):
        u_len = seq_lens[k]
        dec_score = float(np.sum(dec_lp[k, np.arange(u_len), dec_tgt[k, :u_len]])) if u_len > 0 else 0.0
        total = ctc_weight * ctc_score + dec_weight * dec_score + length_bonus * len(seq)
        if total > best_score:
            best_score = total
            best_seq = seq
    return best_seq


def _ctc_prefix_advance_np(
    x: np.ndarray,
    r_n_prev: np.ndarray,
    r_b_prev: np.ndarray,
    last_toks: list[int],
    chosen_toks: list[int],
    seq_len_before: int,
    blank_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    b = len(chosen_toks)
    t_len = int(x.shape[0])
    phi = np.full((b, t_len), _NEG_INF, dtype=np.float32)
    if seq_len_before == 0:
        phi[:, 0] = 0.0
        if t_len > 1:
            phi[:, 1:] = r_b_prev[:, :-1]
    else:
        same_mask = np.asarray([c == l for c, l in zip(chosen_toks, last_toks)], dtype=bool)
        both = np.logaddexp(r_b_prev[:, :-1], r_n_prev[:, :-1])
        phi[:, 1:] = np.where(same_mask[:, None], r_b_prev[:, :-1], both)

    x_c = np.ascontiguousarray(x[:, chosen_toks].T, dtype=np.float32)
    x_blk = x[:, blank_id]
    r_n_new = np.full((b, t_len), _NEG_INF, dtype=np.float32)
    r_b_new = np.full((b, t_len), _NEG_INF, dtype=np.float32)
    if seq_len_before == 0:
        r_n_new[:, 0] = x_c[:, 0]
        start_t = 1
    else:
        start_t = seq_len_before

    for t in range(start_t, t_len):
        r_n_new[:, t] = np.logaddexp(r_n_new[:, t - 1], phi[:, t]) + x_c[:, t]
        r_b_new[:, t] = np.logaddexp(r_b_new[:, t - 1], r_n_new[:, t - 1]) + x_blk[t]
    return r_n_new, r_b_new


def _watanabe_joint_beam_decode_onnx(
    model: KramaOnnxModel,
    hidden_l6_1d: np.ndarray,
    enc_mask_1d: np.ndarray,
    ctc_log_probs_tf: np.ndarray,
    beam_size: int = 8,
    ctc_weight: float = 0.25,
    dec_weight: float = 0.75,
    pre_k: int = 32,
    max_len: int = 256,
    length_bonus: float = 0.0,
) -> tuple[int, ...]:
    """Pure-NumPy + ONNXRuntime step-by-step joint CTC-Attention beam search (Watanabe 2017)."""
    if model.decoder_sess is None:
        raise RuntimeError("Decoder session is not loaded. Pass load_decoder=True to load_model().")
    st = model.special_tokens
    bos_id, eos_id, blank_id = st["bos_id"], st["eos_id"], st["blank_id"]
    t_len, vocab_size = int(ctc_log_probs_tf.shape[0]), int(ctc_log_probs_tf.shape[1])
    if t_len <= 0:
        return ()

    forbidden = [m for m in (blank_id, st["unk_id"], st["pad_id"]) if m != eos_id and 0 <= m < vocab_size]
    active_seqs: list[list[int]] = [[bos_id]]
    active_aed: list[float] = [0.0]
    active_rn = np.full((1, t_len), _NEG_INF, dtype=np.float32)
    active_rb = np.cumsum(ctc_log_probs_tf[:, blank_id], axis=0, dtype=np.float32)[None, :]
    finished: list[tuple[tuple[int, ...], float]] = []

    k_beam = max(1, int(beam_size))
    k_pre = min(max(k_beam, int(pre_k)), vocab_size)
    step_limit = min(int(max_len), t_len, max(1, int(model.max_dec_len) - 1))

    for step_idx in range(step_limit):
        if not active_seqs:
            break
        b_cnt = len(active_seqs)
        dec_in = np.asarray(active_seqs, dtype=np.int64)
        enc_rep = np.ascontiguousarray(np.repeat(hidden_l6_1d[None, :, :], b_cnt, axis=0), dtype=np.float32)
        mask_rep = np.ascontiguousarray(np.repeat(enc_mask_1d[None, :], b_cnt, axis=0), dtype=bool)
        logits_last = model.decoder_sess.run(
            ["logits"],
            {"input_ids": dec_in, "encoder_hidden": enc_rep, "encoder_mask": mask_rep},
        )[0][:, -1, :].astype(np.float32)
        if forbidden:
            logits_last[:, forbidden] = -np.inf
        aed_lps = _log_softmax(logits_last, axis=-1)

        cands: list[tuple[int, int, float, float]] = []
        for bi in range(b_cnt):
            lp_row = aed_lps[bi]
            top_idx = np.argpartition(-lp_row, k_pre - 1)[:k_pre] if k_pre < vocab_size else np.arange(vocab_size)
            top_idx = top_idx[np.argsort(-lp_row[top_idx])]
            rn_b = active_rn[bi]
            rb_b = active_rb[bi]
            base_aed = active_aed[bi]
            last_tok = active_seqs[bi][-1] if step_idx > 0 else -1

            if step_idx == 0:
                phi = np.empty(t_len, dtype=np.float32)
                phi[0] = 0.0
                if t_len > 1:
                    phi[1:] = rb_b[:-1]
                psi_all = _np_logsumexp(phi[:, None] + ctc_log_probs_tf[:, top_idx], axis=0)
            else:
                phi_diff = np.logaddexp(rb_b[step_idx - 1 : t_len - 1], rn_b[step_idx - 1 : t_len - 1])
                psi_all = _np_logsumexp(phi_diff[:, None] + ctc_log_probs_tf[step_idx:, top_idx], axis=0)
                same_pos = np.where(top_idx == last_tok)[0]
                if same_pos.size > 0:
                    phi_same = rb_b[step_idx - 1 : t_len - 1]
                    psi_all[same_pos[0]] = float(_np_logsumexp(phi_same + ctc_log_probs_tf[step_idx:, last_tok], axis=0))

            eos_ctc = float(np.logaddexp(rn_b[t_len - 1], rb_b[t_len - 1]))
            eos_seen = False
            for tok, psi_c in zip(top_idx.tolist(), psi_all.tolist()):
                da = float(lp_row[tok])
                naed = base_aed + da
                if tok == eos_id:
                    eos_seen = True
                    finished.append((tuple(active_seqs[bi][1:]), ctc_weight * eos_ctc + dec_weight * naed + length_bonus * step_idx))
                elif psi_c > -1e20:
                    cands.append((bi, tok, ctc_weight * psi_c + dec_weight * naed + length_bonus * (step_idx + 1), naed))

            if not eos_seen:
                da_eos = float(lp_row[eos_id])
                if math.isfinite(da_eos):
                    finished.append((tuple(active_seqs[bi][1:]), ctc_weight * eos_ctc + dec_weight * (base_aed + da_eos) + length_bonus * step_idx))

        if not cands:
            break
        cands.sort(key=lambda x: x[2], reverse=True)
        chosen = cands[:k_beam]

        if len(finished) >= k_beam and length_bonus <= 0.0:
            finished.sort(key=lambda x: x[1], reverse=True)
            if chosen[0][2] < finished[k_beam - 1][1]:
                break

        parent_idx = [c[0] for c in chosen]
        parent_last = [active_seqs[c[0]][-1] if step_idx > 0 else -1 for c in chosen]
        chosen_toks = [c[1] for c in chosen]
        active_rn, active_rb = _ctc_prefix_advance_np(
            ctc_log_probs_tf, active_rn[parent_idx], active_rb[parent_idx],
            parent_last, chosen_toks, step_idx, blank_id=blank_id,
        )
        active_seqs = [active_seqs[c[0]] + [c[1]] for c in chosen]
        active_aed = [c[3] for c in chosen]

    if not finished:
        for bi, seq in enumerate(active_seqs):
            eos_ctc = float(np.logaddexp(active_rn[bi, -1], active_rb[bi, -1]))
            finished.append((tuple(seq[1:]), ctc_weight * eos_ctc + dec_weight * active_aed[bi] + length_bonus * (len(seq) - 1)))

    finished.sort(key=lambda x: x[1], reverse=True)
    return finished[0][0] if finished else ()


def _decode_tokens(ids: Iterable[int], tokens: list[str], special_ids: frozenset[int]) -> str:
    n = len(tokens)
    return "".join(tokens[int(i)] for i in ids if 0 <= int(i) < n and int(i) not in special_ids)


def _split_long_audio(wav: np.ndarray, chunk_seconds: float, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    max_samples = max(sr, int(chunk_seconds * sr))
    if len(wav) <= max_samples:
        return [wav]
    min_cut = int(max_samples * 0.72)
    win = max(1, sr // 10)
    step = max(1, win // 2)
    parts: list[np.ndarray] = []
    start = 0
    while len(wav) - start > max_samples:
        lo = start + min_cut
        hi = start + max_samples - win
        if hi <= lo:
            cut = start + max_samples
        else:
            starts = np.arange(lo, hi + 1, step)
            energies = [float(np.dot(wav[a : a + win], wav[a : a + win])) for a in starts]
            cut = int(starts[int(np.argmin(energies))] + win // 2)
        parts.append(wav[start:cut])
        start = cut
    if start < len(wav):
        tail = wav[start:]
        if len(tail) > sr // 20 or not parts:
            parts.append(tail)
        else:
            parts[-1] = np.concatenate([parts[-1], tail])
    return parts


def load_model(
    repo_or_dir: str | Path = "Nukthean/krama-asr-khmer-onnx",
    providers: Optional[list[str]] = None,
    num_threads: Optional[int] = None,
    load_decoder: bool = True,
) -> tuple[KramaOnnxModel, list[str]]:
    """Load INT8 ONNX Runtime sessions and vocabulary from local folder or HF Hub."""
    local_dir = Path(repo_or_dir)
    if not local_dir.is_dir():
        allow = ["encoder.int8.onnx", "logmel_params.npz", "vocab.json", "config.json", "krama_onnx.py"]
        if load_decoder:
            allow.append("decoder.int8.onnx")
        local_dir = Path(snapshot_download(repo_id=str(repo_or_dir), allow_patterns=allow))

    cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((local_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens: list[str] = list(vocab["tokens"])

    npz = np.load(str(local_dir / "logmel_params.npz"))
    window = np.ascontiguousarray(npz["window"], dtype=np.float32)
    mel_filters = np.ascontiguousarray(npz["mel_filters"], dtype=np.float32)

    active_providers = providers or ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if num_threads is None and active_providers == ["CPUExecutionProvider"]:
        num_threads = min(6, max(1, (os.cpu_count() or 4) // 2))
    if num_threads is not None and int(num_threads) > 0:
        so.intra_op_num_threads = int(num_threads)

    files_cfg = cfg.get("files", {})
    enc_path = local_dir / files_cfg.get("encoder", "encoder.int8.onnx")
    dec_path = local_dir / files_cfg.get("decoder", "decoder.int8.onnx")

    enc_sess = ort.InferenceSession(str(enc_path), so, providers=active_providers)
    dec_sess = ort.InferenceSession(str(dec_path), so, providers=active_providers) if load_decoder else None

    model = KramaOnnxModel(
        encoder_sess=enc_sess,
        decoder_sess=dec_sess,
        window=window,
        mel_filters=mel_filters,
        config=cfg,
        logmel_cfg=dict(cfg["logmel"]),
        special_tokens=_resolve_special_tokens(cfg),
        max_dec_len=int(cfg.get("max_dec_len", 512)),
    )
    return model, tokens


def transcribe(
    model: KramaOnnxModel,
    tokens: list[str],
    audio: Union[str, Path, np.ndarray],
    sr: Optional[int] = None,
    mode: Optional[str] = None,
    use_decoder: Optional[bool] = None,
    beam_size: Optional[int] = None,
    ctc_weight: Optional[float] = None,
    dec_weight: Optional[float] = None,
    chunk_seconds: float = 25.0,
    length_bonus: float = 0.0,
) -> str:
    """Transcribe an audio file path or waveform array to Khmer text without PyTorch.

    Defaults to ``mode="joint"`` when the decoder session is loaded, or ``mode="greedy"`` otherwise.
    """
    if mode is None:
        if use_decoder is not None:
            mode = "beam5" if use_decoder else "greedy"
        else:
            mode = "joint" if model.decoder_sess is not None else "greedy"
    if mode not in ("joint", "beam5", "greedy"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'joint', 'beam5', or 'greedy'.")

    if isinstance(audio, (str, Path)):
        wav_np, src_sr = sf.read(str(audio), dtype="float32", always_2d=True)
        wav_np = wav_np.mean(axis=1)
    else:
        arr = np.asarray(audio)
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float32) / float(max(1, abs(np.iinfo(arr.dtype).min)))
        else:
            arr = arr.astype(np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 else 1)
        wav_np = arr.reshape(-1)
        src_sr = sr or int(model.logmel_cfg.get("sampling_rate", SAMPLE_RATE))

    target_sr = int(model.logmel_cfg.get("sampling_rate", SAMPLE_RATE))
    if src_sr != target_sr and wav_np.size > 0:
        wav_np = soxr.resample(wav_np, src_sr, target_sr).astype(np.float32)
    if wav_np.size == 0:
        return ""

    lm_cfg = model.logmel_cfg
    st = model.special_tokens
    blank_id, special_ids = st["blank_id"], st["special_ids"]

    out_parts: list[str] = []
    for chunk in _split_long_audio(wav_np, chunk_seconds=chunk_seconds, sr=target_sr):
        feats, feat_mask = compute_logmel(
            chunk,
            window=model.window,
            mel_filters=model.mel_filters,
            frame_length=int(lm_cfg["frame_length"]),
            hop_length=int(lm_cfg["hop_length"]),
            fft_length=int(lm_cfg["fft_length"]),
            mel_floor=float(lm_cfg["mel_floor"]),
        )
        if feats.shape[1] == 0:
            continue

        logits_l6, hidden_l6, enc_mask = model.encoder_sess.run(
            ["logits", "encoder_hidden", "encoder_mask"],
            {"input_features": feats, "feature_mask": feat_mask},
        )
        t_len = int(np.sum(enc_mask[0]))
        if t_len <= 0:
            continue

        if mode == "greedy":
            ids = _greedy_ctc_decode(logits_l6[0], blank_id=blank_id, special_ids=special_ids, valid_mask_t=enc_mask[0])
            out_parts.append(_decode_tokens(ids, tokens, special_ids))
            continue

        log_probs = _log_softmax(logits_l6[0, :t_len].astype(np.float32), axis=-1)
        if mode == "joint":
            seq = _watanabe_joint_beam_decode_onnx(
                model=model,
                hidden_l6_1d=hidden_l6[0, :t_len],
                enc_mask_1d=enc_mask[0, :t_len],
                ctc_log_probs_tf=log_probs,
                beam_size=8 if beam_size is None else int(beam_size),
                ctc_weight=0.25 if ctc_weight is None else float(ctc_weight),
                dec_weight=0.75 if dec_weight is None else float(dec_weight),
                length_bonus=length_bonus,
            )
            out_parts.append(_decode_tokens(seq, tokens, special_ids))
            continue

        cands = _prefix_ctc_beam_search(
            log_probs, blank_id=blank_id, special_ids=special_ids,
            beam_size=5 if beam_size is None else int(beam_size),
        )
        if not cands:
            ids = _greedy_ctc_decode(logits_l6[0], blank_id=blank_id, special_ids=special_ids, valid_mask_t=enc_mask[0])
            out_parts.append(_decode_tokens(ids, tokens, special_ids))
            continue

        best_seq = _rescore_candidates_with_decoder(
            model=model,
            cands=cands,
            hidden_l6_1d=hidden_l6[0, :t_len],
            enc_mask_1d=enc_mask[0, :t_len],
            ctc_weight=0.40 if ctc_weight is None else float(ctc_weight),
            dec_weight=0.60 if dec_weight is None else float(dec_weight),
            length_bonus=length_bonus,
        )
        out_parts.append(_decode_tokens(best_seq, tokens, special_ids))

    return "".join(out_parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe Khmer audio with Krama ASR ONNX.")
    ap.add_argument("audio", type=Path, help="Input audio file path.")
    ap.add_argument("--model-dir", type=str, default=str(Path(__file__).absolute().parent))
    ap.add_argument("--mode", choices=("joint", "beam5", "greedy"), default="joint")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op threads.")
    args = ap.parse_args()

    model, tokens = load_model(args.model_dir, num_threads=args.threads, load_decoder=(args.mode != "greedy"))
    print(transcribe(model, tokens, args.audio, mode=args.mode))


if __name__ == "__main__":
    main()
