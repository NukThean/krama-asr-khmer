"""Zero-PyTorch ONNX Runtime inference engine for Krama Khmer ASR (INT8).

Requires only ``onnxruntime``, ``numpy``, ``soundfile``, ``soxr``, and ``huggingface_hub``.

Example::

    import krama_onnx

    model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx")
    print(krama_onnx.transcribe(model, tokens, "speech.wav"))
    print(krama_onnx.transcribe(model, tokens, "speech.wav", use_decoder=True, beam_size=5))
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
BLANK_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
PAD_ID = 4
FIRST_CLUSTER_ID = 5


@dataclass
class KramaOnnxModel:
    """Loaded ONNX Runtime sessions and audio/vocabulary configuration."""

    encoder_sess: ort.InferenceSession
    decoder_sess: Optional[ort.InferenceSession]
    window: np.ndarray
    mel_filters: np.ndarray
    config: dict
    logmel_cfg: dict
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


def _greedy_ctc_decode(logits_tf: np.ndarray, valid_mask_t: Optional[np.ndarray] = None) -> list[int]:
    if valid_mask_t is not None:
        t_len = int(np.sum(valid_mask_t))
    else:
        t_len = int(logits_tf.shape[0])
    if t_len <= 0:
        return []
    seq = np.argmax(logits_tf[:t_len], axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for idx in seq:
        if idx != prev and idx >= FIRST_CLUSTER_ID and idx != BLANK_ID:
            out.append(int(idx))
        prev = idx
    return out


def _prefix_ctc_beam_search(
    log_probs_tf: np.ndarray,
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
        lp_blank = float(lp[BLANK_ID])
        top_idx = np.argpartition(-lp, k_cand - 1)[:k_cand] if k_cand < vocab_size else np.arange(vocab_size)
        top_pairs = [(int(c), float(lp[c])) for c in top_idx.tolist() if int(c) >= FIRST_CLUSTER_ID]

        next_beam: dict[tuple[int, ...], list[float]] = {}
        for prefix, (p_b, p_nb) in beam.items():
            p_tot = _logsumexp2(p_b, p_nb)
            entry = next_beam.get(prefix)
            if entry is None:
                entry = [-float("inf"), -float("inf")]
                next_beam[prefix] = entry
            entry[0] = _logsumexp2(entry[0], p_tot + lp_blank)

            for c, val in top_pairs:
                if prefix and prefix[-1] == c:
                    ext = prefix + (c,)
                    ext_entry = next_beam.get(ext)
                    if ext_entry is None:
                        ext_entry = [-float("inf"), -float("inf")]
                        next_beam[ext] = ext_entry
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_b + val)

                    same_entry = next_beam[prefix]
                    same_entry[1] = _logsumexp2(same_entry[1], p_nb + val)
                else:
                    ext = prefix + (c,)
                    ext_entry = next_beam.get(ext)
                    if ext_entry is None:
                        ext_entry = [-float("inf"), -float("inf")]
                        next_beam[ext] = ext_entry
                    ext_entry[1] = _logsumexp2(ext_entry[1], p_tot + val)

        scored = sorted(
            next_beam.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_size]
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
        raise RuntimeError(
            "Decoder session is not loaded. Pass load_decoder=True to load_model() for use_decoder=True."
        )
    k_beams = len(cands)
    trimmed = [list(seq)[: max(0, model.max_dec_len - 1)] for seq, _ in cands]
    max_len = max((len(s) + 1 for s in trimmed), default=1)

    dec_in = np.full((k_beams, max_len), PAD_ID, dtype=np.int64)
    dec_tgt = np.full((k_beams, max_len), PAD_ID, dtype=np.int64)
    seq_lens: list[int] = []
    for k, seq in enumerate(trimmed):
        in_row = [BOS_ID] + seq
        tgt_row = seq + [EOS_ID]
        seq_lens.append(len(in_row))
        dec_in[k, : len(in_row)] = np.asarray(in_row, dtype=np.int64)
        dec_tgt[k, : len(tgt_row)] = np.asarray(tgt_row, dtype=np.int64)

    enc_rep = np.ascontiguousarray(np.repeat(hidden_l6_1d[None, :, :], k_beams, axis=0), dtype=np.float32)
    mask_rep = np.ascontiguousarray(np.repeat(enc_mask_1d[None, :], k_beams, axis=0), dtype=bool)
    dec_logits = model.decoder_sess.run(
        ["logits"],
        {"input_ids": dec_in, "encoder_hidden": enc_rep, "encoder_mask": mask_rep},
    )[0]
    dec_lp = _log_softmax(dec_logits.astype(np.float32), axis=-1)

    best_score = -float("inf")
    best_seq = cands[0][0]
    for k, (seq, ctc_score) in enumerate(cands):
        u_len = seq_lens[k]
        if u_len > 0:
            dec_score = float(np.sum(dec_lp[k, np.arange(u_len), dec_tgt[k, :u_len]]))
        else:
            dec_score = 0.0
        total = ctc_weight * ctc_score + dec_weight * dec_score + length_bonus * len(seq)
        if total > best_score:
            best_score = total
            best_seq = seq
    return best_seq


def _decode_tokens(ids: Iterable[int], tokens: list[str]) -> str:
    n = len(tokens)
    return "".join(tokens[int(i)] for i in ids if FIRST_CLUSTER_ID <= int(i) < n)


def _split_long_audio(wav: np.ndarray, chunk_seconds: float, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    """Leave clips <= chunk_seconds intact; split longer audio at quietest 0.1s valleys."""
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
    """Load INT8 ONNX Runtime sessions and vocabulary from local folder or HF Hub.

    When ``num_threads`` is ``None`` on CPU, caps intra-op threads at
    ``min(6, max(1, cpu_count // 2))`` to prevent hybrid P/E-core and hyperthread
    contention. Pass ``num_threads=0`` to leave ORT's default thread pool unchanged.
    """
    local_dir = Path(repo_or_dir)
    if not local_dir.is_dir():
        allow = [
            "encoder.int8.onnx",
            "logmel_params.npz",
            "vocab.json",
            "config.json",
            "krama_onnx.py",
        ]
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
        max_dec_len=int(cfg.get("max_dec_len", 512)),
    )
    return model, tokens


def transcribe(
    model: KramaOnnxModel,
    tokens: list[str],
    audio: Union[str, Path, np.ndarray],
    sr: Optional[int] = None,
    use_decoder: bool = False,
    beam_size: int = 5,
    ctc_weight: float = 0.40,
    dec_weight: float = 0.60,
    chunk_seconds: float = 25.0,
    length_bonus: float = 0.0,
) -> str:
    """Transcribe an audio file path or waveform array to Khmer text without PyTorch."""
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

        if not use_decoder:
            ids = _greedy_ctc_decode(logits_l6[0], enc_mask[0])
            out_parts.append(_decode_tokens(ids, tokens))
            continue

        log_probs = _log_softmax(logits_l6[0, :t_len].astype(np.float32), axis=-1)
        cands = _prefix_ctc_beam_search(log_probs, beam_size=beam_size)
        if not cands:
            ids = _greedy_ctc_decode(logits_l6[0], enc_mask[0])
            out_parts.append(_decode_tokens(ids, tokens))
            continue

        best_seq = _rescore_candidates_with_decoder(
            model=model,
            cands=cands,
            hidden_l6_1d=hidden_l6[0, :t_len],
            enc_mask_1d=enc_mask[0, :t_len],
            ctc_weight=ctc_weight,
            dec_weight=dec_weight,
            length_bonus=length_bonus,
        )
        out_parts.append(_decode_tokens(best_seq, tokens))

    return "".join(out_parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe Khmer audio with Krama ASR ONNX.")
    ap.add_argument("audio", type=Path, help="Input audio file path.")
    default_src = (
        str(Path(__file__).absolute().parent)
        if (Path(__file__).absolute().parent / "encoder.int8.onnx").is_file()
        else "Nukthean/krama-asr-khmer-onnx"
    )
    ap.add_argument("--model-dir", type=str, default=default_src, help=f"Local model dir or HF repo ID (default: {default_src}).")
    ap.add_argument("--beam5", action="store_true", help="Enable Beam-5 + 3L Decoder rescoring.")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op threads.")
    args = ap.parse_args()

    model, tokens = load_model(args.model_dir, num_threads=args.threads, load_decoder=args.beam5)
    print(transcribe(model, tokens, args.audio, use_decoder=args.beam5, beam_size=5))


if __name__ == "__main__":
    main()
