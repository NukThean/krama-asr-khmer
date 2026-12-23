"""krama-asr-khmer (Krama ASR v3, 345M params) Standalone Inference Module.

Single-file PyTorch loader and Khmer speech-to-text transcriber supporting:
- ``mode="joint"``  (default): Watanabe step-by-step joint CTC + 3L decoder beam search (best accuracy)
- ``mode="beam5"``: CTC prefix beam-5 + 3L decoder rescoring (fast)
- ``mode="greedy"``: Greedy CTC decoding (fastest)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as load_safetensors
from transformers import Gemma4AudioConfig, Gemma4AudioModel, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4MultimodalEmbedder,
    create_bidirectional_mask,
    sliding_window_mask_function,
)

SAMPLE_RATE = 16000
_NEG_INF = -1e30


def _resolve_special_tokens(cfg: dict) -> dict:
    """Resolve special token IDs from config.json (supports both v3 4096 and v2 3072)."""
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


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_f * rms) * self.weight.float()).to(x.dtype)


class LogMel(nn.Module):
    def __init__(
        self,
        frame_length: int = 320,
        hop_length: int = 160,
        fft_length: int = 512,
        mel_floor: float = 0.001,
        n_mels: int = 128,
        sampling_rate: int = SAMPLE_RATE,
    ):
        super().__init__()
        self.sampling_rate = int(sampling_rate)
        self.frame_length = int(frame_length)
        self.hop_length = int(hop_length)
        self.fft_length = int(fft_length)
        self.mel_floor = float(mel_floor)
        self.register_buffer("window", torch.zeros(self.frame_length, dtype=torch.float32))
        self.register_buffer("mel_filters", torch.zeros(self.fft_length // 2 + 1, n_mels, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dev_type = wav.device.type if wav.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            pad_left = self.frame_length // 2
            wav_f = F.pad(wav.float(), (pad_left, 0))
            frames = wav_f.unfold(-1, self.frame_length + 1, self.hop_length)[..., :-1]
            spec = torch.fft.rfft(frames * self.window.float(), n=self.fft_length, dim=-1).abs()
            feats = torch.log(spec @ self.mel_filters.float() + self.mel_floor)
            num_frames = feats.shape[1]
            frame_end = torch.arange(num_frames, device=wav.device) * self.hop_length + self.frame_length
            mask = frame_end[None, :] < (wav_lens[:, None] + pad_left)
            return (feats * mask[..., None]).float(), mask


class RotaryEmbedding1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype).view(1, 1, seq_len, self.head_dim), emb.sin().to(dtype=dtype).view(1, 1, seq_len, self.head_dim)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class RoPEReaderLayer(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding1D(self.d_head)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h_norm = self.norm1(x)
        q = self.q_proj(h_norm).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h_norm).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_norm).view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = self.rope(t, device=x.device, dtype=q.dtype)
        q, k = _apply_rope(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        valid_mask = mask.to(dtype=torch.bool)[:, None, None, :]
        scores = scores.masked_fill(~valid_mask, -1e9)

        probs = self.attn_drop(F.softmax(scores, dim=-1).to(v.dtype))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.resid_drop(self.out_proj(ctx))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x * mask[..., None].to(x.dtype)


class BottleneckSwiGLUHead(nn.Module):
    def __init__(self, d_model: int = 512, d_hidden: int = 1024, vocab_size: int = 4096):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_hidden, bias=False)
        self.up_proj = nn.Linear(d_model, d_hidden, bias=False)
        self.down_proj = nn.Linear(d_hidden, d_model, bias=False)
        self.norm = RMSNorm(d_model)
        self.cls = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x_f = x.float()
            gated = F.silu(self.gate_proj(x_f)) * self.up_proj(x_f)
            return self.cls(self.norm(self.down_proj(gated)))


class BidirectionalRoPEReader(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        bottleneck_hidden: int = 1024,
        vocab_size: int = 4096,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.layers = nn.ModuleList(
            [RoPEReaderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.ctc_head = BottleneckSwiGLUHead(d_model=d_model, d_hidden=bottleneck_hidden, vocab_size=vocab_size)
        self.back_proj = nn.Linear(vocab_size, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_bool = mask.to(dtype=torch.bool)
        mask_f = mask_bool[..., None].to(dtype=x.dtype)
        h = x * mask_f
        tap1_idx = min(1, self.n_layers - 1)
        tap2_idx = min(3, self.n_layers - 1)

        for idx, layer in enumerate(self.layers):
            h = layer(h, mask_bool)
            if idx == tap1_idx and idx < self.n_layers - 1:
                probs_l2 = F.softmax(self.ctc_head(h).float(), dim=-1).to(h.dtype)
                h = (h + self.back_proj(probs_l2)) * mask_f
            elif idx == tap2_idx and idx < self.n_layers - 1:
                probs_l4 = F.softmax(self.ctc_head(h).float(), dim=-1).to(h.dtype)
                h = (h + self.back_proj(probs_l4)) * mask_f

        logits_l6 = self.ctc_head(h)
        return logits_l6, h, mask_bool, mask_bool.sum(dim=1).long()


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.0, is_causal: bool = False, max_seq_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.is_causal = is_causal

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        if is_causal:
            bias = torch.triu(torch.full((max_seq_len, max_seq_len), -1e9), diagonal=1)
            self.register_buffer("causal_bias", bias.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t_q, _ = q_in.shape
        q = self._split_heads(self.q_proj(q_in))
        k = self._split_heads(self.k_proj(kv_in))
        v = self._split_heads(self.v_proj(kv_in))

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale
        if self.is_causal:
            scores = scores + self.causal_bias[:, :, :t_q, :t_q]
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.to(dtype=torch.bool)[:, None, None, :], -1e9)

        probs = self.attn_drop(F.softmax(scores, dim=-1).to(v.dtype))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t_q, self.d_model)
        return self.out_proj(ctx)


class CausalSelfAttention(_MultiHeadAttention):
    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.0, max_seq_len: int = 512):
        super().__init__(d_model=d_model, n_heads=n_heads, dropout=dropout, is_causal=True, max_seq_len=max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(x, x, key_mask=None)


class ZeroInitCrossAttention(_MultiHeadAttention):
    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.0):
        super().__init__(d_model=d_model, n_heads=n_heads, dropout=dropout, is_causal=False)

    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None) -> torch.Tensor:  # type: ignore[override]
        return super().forward(x, encoder_out, key_mask=encoder_mask)


class CausalDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.0, max_seq_len: int = 512):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len)
        self.norm_cross = RMSNorm(d_model)
        self.cross_attn = ZeroInitCrossAttention(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, encoder_out: Optional[torch.Tensor] = None, encoder_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.resid_drop(self.self_attn(self.norm1(x)))
        if encoder_out is not None:
            x = x + self.resid_drop(self.cross_attn(self.norm_cross(x), encoder_out, encoder_mask))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


def _build_sinusoidal_pos_emb(max_seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class CausalClusterDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 2048,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        pad_id: int = 4095,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.pad_id = int(pad_id)
        self.emb_scale = math.sqrt(d_model)
        self.embed_tokens = nn.Embedding(vocab_size, d_model, padding_idx=self.pad_id)
        self.register_buffer("pos_embed", _build_sinusoidal_pos_emb(max_seq_len, d_model), persistent=False)
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [CausalDecoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, max_seq_len=max_seq_len) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, dec_in: torch.Tensor, encoder_out: Optional[torch.Tensor] = None, encoder_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = dec_in.shape[1]
        x = self.embed_tokens(dec_in) * self.emb_scale + self.pos_embed[:, :t, :].to(dtype=self.embed_tokens.weight.dtype)
        x = self.emb_drop(x)
        for layer in self.layers:
            x = layer(x, encoder_out=encoder_out, encoder_mask=encoder_mask)
        x = self.final_norm(x)
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            return self.lm_head(x.float())


class KramaKhmerASR(nn.Module):
    """Standalone Krama Khmer ASR inference model."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.config = cfg
        self.special_tokens = _resolve_special_tokens(cfg)
        audio_cfg = Gemma4AudioConfig(**cfg["audio_tower_config"])
        self.audio_tower = Gemma4AudioModel(audio_cfg)
        self.embed_audio = Gemma4MultimodalEmbedder(audio_cfg, Gemma4TextConfig(hidden_size=cfg["d_model"]))

        lm_cfg = cfg["logmel"]
        self.logmel = LogMel(
            frame_length=lm_cfg["frame_length"],
            hop_length=lm_cfg["hop_length"],
            fft_length=lm_cfg["fft_length"],
            mel_floor=lm_cfg["mel_floor"],
            n_mels=lm_cfg["n_mels"],
            sampling_rate=lm_cfg["sampling_rate"],
        )
        self.reader = BidirectionalRoPEReader(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["reader_layers"],
            d_ff=cfg["reader_ff_dim"],
            bottleneck_hidden=cfg["bottleneck_hidden"],
            vocab_size=cfg["vocab_size"],
            dropout=0.0,
        )
        self.decoder = CausalClusterDecoder(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["decoder_layers"],
            d_ff=cfg["decoder_ff_dim"],
            dropout=0.0,
            max_seq_len=cfg["max_dec_len"],
            pad_id=self.special_tokens["pad_id"],
        )

    @torch.no_grad()
    def encode(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, feat_mask = self.logmel(wav, wav_lens)
        hidden_states, output_mask = self.audio_tower.subsample_conv_projection(feats, feat_mask)
        position_embeddings = self.audio_tower.rel_pos_enc(hidden_states)
        attn_mask = create_bidirectional_mask(
            config=self.audio_tower.config,
            inputs_embeds=hidden_states,
            attention_mask=output_mask,
            and_mask_function=sliding_window_mask_function(
                (
                    self.audio_tower.config.attention_context_left - 1,
                    self.audio_tower.config.attention_context_right,
                )
            ),
        )
        if attn_mask is not None:
            attn_mask = self.audio_tower._convert_4d_mask_to_blocked_5d(attn_mask)

        for layer in self.audio_tower.layers:
            hidden_states = layer(hidden_states, attention_mask=attn_mask, position_embeddings=position_embeddings)

        proj_1536 = self.audio_tower.output_proj(hidden_states)
        h_512 = self.embed_audio(proj_1536)
        enc_mask = output_mask.to(dtype=torch.bool)
        return self.reader(h_512, enc_mask)


def _logsumexp2(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _greedy_ctc_decode(logits_l6: torch.Tensor, out_lens: torch.Tensor, blank_id: int, special_ids: frozenset[int]) -> list[list[int]]:
    best = logits_l6.argmax(dim=-1).cpu()
    out: list[list[int]] = []
    for b in range(best.shape[0]):
        t_len = int(out_lens[b].item())
        if t_len <= 0:
            out.append([])
            continue
        seq = best[b, :t_len]
        keep = torch.ones_like(seq, dtype=torch.bool)
        if t_len > 1:
            keep[1:] = seq[1:] != seq[:-1]
        out.append([int(idx) for idx in seq[keep].tolist() if int(idx) != blank_id and int(idx) not in special_ids])
    return out


def _prefix_ctc_beam_search(
    log_probs_tf: torch.Tensor,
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
        lp_blank = float(lp[blank_id].item())
        top_vals, top_idx = lp.topk(k_cand)
        top_pairs = [
            (int(c), float(v))
            for v, c in zip(top_vals.tolist(), top_idx.tolist())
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


def _decode_tokens(ids: Iterable[int], tokens: list[str], special_ids: frozenset[int]) -> str:
    n = len(tokens)
    return "".join(tokens[int(i)] for i in ids if 0 <= int(i) < n and int(i) not in special_ids)


@torch.no_grad()
def _rescore_candidates_with_decoder(
    model: KramaKhmerASR,
    cands: list[tuple[tuple[int, ...], float]],
    hidden_l6_1d: torch.Tensor,
    enc_mask_1d: torch.Tensor,
    ctc_weight: float,
    dec_weight: float,
    length_bonus: float,
) -> tuple[int, ...]:
    st = model.special_tokens
    bos_id, eos_id, pad_id = st["bos_id"], st["eos_id"], st["pad_id"]
    forbidden = {st["blank_id"], st["unk_id"], pad_id} - {eos_id}

    device = hidden_l6_1d.device
    k_beams = len(cands)
    max_seq = model.decoder.max_seq_len
    trimmed = [list(seq)[: max(0, max_seq - 1)] for seq, _ in cands]
    max_len = max((len(s) + 1 for s in trimmed), default=1)
    dec_in = torch.full((k_beams, max_len), pad_id, dtype=torch.long, device=device)
    dec_tgt = torch.full((k_beams, max_len), pad_id, dtype=torch.long, device=device)
    seq_lens = []
    for k, seq in enumerate(trimmed):
        in_row = [bos_id] + seq
        tgt_row = seq + [eos_id]
        seq_lens.append(len(in_row))
        dec_in[k, : len(in_row)] = torch.tensor(in_row, dtype=torch.long, device=device)
        dec_tgt[k, : len(tgt_row)] = torch.tensor(tgt_row, dtype=torch.long, device=device)

    enc_rep = hidden_l6_1d.unsqueeze(0).expand(k_beams, -1, -1)
    mask_rep = enc_mask_1d.unsqueeze(0).expand(k_beams, -1)
    dec_logits = model.decoder(dec_in, encoder_out=enc_rep, encoder_mask=mask_rep).float()
    for mid in forbidden:
        if 0 <= mid < dec_logits.shape[-1]:
            dec_logits[..., mid] = float("-inf")
    dec_lp = F.log_softmax(dec_logits, dim=-1)

    best_score = -float("inf")
    best_seq = cands[0][0]
    for k, (seq, ctc_score) in enumerate(cands):
        u_len = seq_lens[k]
        dec_score = float(dec_lp[k, torch.arange(u_len, device=device), dec_tgt[k, :u_len]].sum().item()) if u_len > 0 else 0.0
        total = ctc_weight * ctc_score + dec_weight * dec_score + length_bonus * len(seq)
        if total > best_score:
            best_score = total
            best_seq = seq
    return best_seq


@torch.no_grad()
def _precompute_cross_kv(dec: CausalClusterDecoder, hidden_l6_1d: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    enc = hidden_l6_1d.unsqueeze(0)
    return [
        (layer.cross_attn._split_heads(layer.cross_attn.k_proj(enc)), layer.cross_attn._split_heads(layer.cross_attn.v_proj(enc)))
        for layer in dec.layers
    ]


@torch.no_grad()
def _decoder_step_cached(
    dec: CausalClusterDecoder,
    tok_ids: torch.Tensor,
    step_idx: int,
    self_kv: list[tuple[torch.Tensor, torch.Tensor]] | None,
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    b = tok_ids.shape[0]
    x = dec.embed_tokens(tok_ids) * dec.emb_scale + dec.pos_embed[:, step_idx : step_idx + 1, :].to(dtype=dec.embed_tokens.weight.dtype)
    new_self_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li, layer in enumerate(dec.layers):
        h = layer.norm1(x)
        sa = layer.self_attn
        q = sa._split_heads(sa.q_proj(h))
        k_new = sa._split_heads(sa.k_proj(h))
        v_new = sa._split_heads(sa.v_proj(h))
        if self_kv is not None:
            k_all = torch.cat([self_kv[li][0], k_new], dim=2)
            v_all = torch.cat([self_kv[li][1], v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new
        new_self_kv.append((k_all, v_all))
        probs = F.softmax(torch.matmul(q, k_all.transpose(-2, -1)).float() * sa.scale, dim=-1).to(v_all.dtype)
        x = x + sa.out_proj(torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(b, 1, sa.d_model))

        h = layer.norm_cross(x)
        ca = layer.cross_attn
        q_c = ca._split_heads(ca.q_proj(h))
        ck, cv = cross_kv[li]
        probs_c = F.softmax(torch.matmul(q_c, ck.transpose(-2, -1)).float() * ca.scale, dim=-1).to(cv.dtype)
        x = x + ca.out_proj(torch.matmul(probs_c, cv).transpose(1, 2).contiguous().view(b, 1, ca.d_model))
        x = x + layer.ffn(layer.norm2(x))

    dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
    normed = dec.final_norm(x).float()
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return dec.lm_head(normed)[:, 0, :], new_self_kv


def _ctc_prefix_advance_batch(
    x: torch.Tensor,
    r_n_prev: torch.Tensor,
    r_b_prev: torch.Tensor,
    last_toks: list[int],
    chosen_toks: list[int],
    seq_len_before: int,
    blank_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    b = len(chosen_toks)
    t_len = int(x.shape[0])
    device = x.device
    phi = torch.full((b, t_len), _NEG_INF, dtype=torch.float32, device=device)
    if seq_len_before == 0:
        phi[:, 0] = 0.0
        if t_len > 1:
            phi[:, 1:] = r_b_prev[:, :-1]
    else:
        same_mask = torch.tensor([c == l for c, l in zip(chosen_toks, last_toks)], dtype=torch.bool, device=device)
        both = torch.logaddexp(r_b_prev[:, :-1], r_n_prev[:, :-1])
        phi[:, 1:] = torch.where(same_mask[:, None], r_b_prev[:, :-1], both)

    tok_t = torch.tensor(chosen_toks, dtype=torch.long, device=device)
    x_c = x[:, tok_t].transpose(0, 1).contiguous()
    x_blk = x[:, blank_id]

    r_n_new = torch.full((b, t_len), _NEG_INF, dtype=torch.float32, device=device)
    r_b_new = torch.full((b, t_len), _NEG_INF, dtype=torch.float32, device=device)
    if seq_len_before == 0:
        r_n_new[:, 0] = x_c[:, 0]
        start_t = 1
    else:
        start_t = seq_len_before

    for t in range(start_t, t_len):
        r_n_new[:, t] = torch.logaddexp(r_n_new[:, t - 1], phi[:, t]) + x_c[:, t]
        r_b_new[:, t] = torch.logaddexp(r_b_new[:, t - 1], r_n_new[:, t - 1]) + x_blk[t]
    return r_n_new, r_b_new


@torch.no_grad()
def _watanabe_joint_beam_decode(
    model: KramaKhmerASR,
    hidden_l6_1d: torch.Tensor,
    ctc_log_probs_tf: torch.Tensor,
    beam_size: int = 8,
    ctc_weight: float = 0.25,
    dec_weight: float = 0.75,
    pre_k: int = 32,
    max_len: int = 256,
    length_bonus: float = 0.0,
) -> tuple[int, ...]:
    """Step-by-step joint CTC-Attention beam search with KV cache (Watanabe et al. 2017)."""
    st = model.special_tokens
    bos_id, eos_id, blank_id = st["bos_id"], st["eos_id"], st["blank_id"]
    dec = model.decoder
    device = hidden_l6_1d.device
    lp_dev = ctc_log_probs_tf.to(device=device, dtype=torch.float32)
    t_len, vocab_size = int(lp_dev.shape[0]), int(lp_dev.shape[1])
    if t_len <= 0:
        return ()

    mask_set = {blank_id, st["unk_id"], st["pad_id"]} - {eos_id}
    mask_idx = torch.tensor(sorted(m for m in mask_set if 0 <= m < vocab_size), dtype=torch.long, device=device)

    cross_kv = _precompute_cross_kv(dec, hidden_l6_1d)
    self_kv = None
    active_seqs: list[list[int]] = [[bos_id]]
    active_aed: list[float] = [0.0]
    active_rn = torch.full((1, t_len), _NEG_INF, dtype=torch.float32, device=device)
    active_rb = torch.cumsum(lp_dev[:, blank_id], dim=0).unsqueeze(0)
    finished: list[tuple[tuple[int, ...], float]] = []

    k_beam = max(1, int(beam_size))
    k_pre = min(max(k_beam, int(pre_k)), vocab_size)
    step_limit = min(int(max_len), t_len, max(1, int(dec.max_seq_len) - 1))

    for step_idx in range(step_limit):
        if not active_seqs:
            break
        tok_in = torch.tensor([[s[-1]] for s in active_seqs], dtype=torch.long, device=device)
        logits, self_kv = _decoder_step_cached(dec, tok_in, step_idx, self_kv, cross_kv)
        logits_f = logits.float()
        if mask_idx.numel() > 0:
            logits_f[:, mask_idx] = float("-inf")
        aed_lps = F.log_softmax(logits_f, dim=-1)
        top_vals, top_ids = aed_lps.topk(k_pre, dim=-1)

        cands: list[tuple[int, int, float, float]] = []
        for bi in range(len(active_seqs)):
            cand_toks = top_ids[bi]
            cand_aed = top_vals[bi]
            rn_b = active_rn[bi]
            rb_b = active_rb[bi]
            base_aed = active_aed[bi]
            last_tok = active_seqs[bi][-1] if step_idx > 0 else -1

            if step_idx == 0:
                phi = torch.empty(t_len, dtype=torch.float32, device=device)
                phi[0] = 0.0
                if t_len > 1:
                    phi[1:] = rb_b[:-1]
                psi_all = torch.logsumexp(phi[:, None] + lp_dev[:, cand_toks], dim=0)
            else:
                phi_diff = torch.logaddexp(rb_b[step_idx - 1 : t_len - 1], rn_b[step_idx - 1 : t_len - 1])
                psi_all = torch.logsumexp(phi_diff[:, None] + lp_dev[step_idx:, cand_toks], dim=0)
                same_pos = (cand_toks == last_tok).nonzero(as_tuple=False)
                if same_pos.numel() > 0:
                    phi_same = rb_b[step_idx - 1 : t_len - 1]
                    psi_all[same_pos[0, 0]] = torch.logsumexp(phi_same + lp_dev[step_idx:, last_tok], dim=0)

            eos_ctc = float(torch.logaddexp(rn_b[t_len - 1], rb_b[t_len - 1]).item())
            eos_seen = False
            for tok, da, psi_c in zip(cand_toks.tolist(), cand_aed.tolist(), psi_all.tolist()):
                naed = base_aed + da
                if tok == eos_id:
                    eos_seen = True
                    finished.append((tuple(active_seqs[bi][1:]), ctc_weight * eos_ctc + dec_weight * naed + length_bonus * step_idx))
                elif psi_c > -1e20:
                    cands.append((bi, tok, ctc_weight * psi_c + dec_weight * naed + length_bonus * (step_idx + 1), naed))

            if not eos_seen:
                da_eos = float(aed_lps[bi, eos_id].item())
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

        parent_idx = torch.tensor([c[0] for c in chosen], dtype=torch.long, device=device)
        self_kv = [(k.index_select(0, parent_idx), v.index_select(0, parent_idx)) for k, v in self_kv]
        parent_last = [active_seqs[c[0]][-1] if step_idx > 0 else -1 for c in chosen]
        chosen_toks = [c[1] for c in chosen]
        active_rn, active_rb = _ctc_prefix_advance_batch(
            lp_dev, active_rn.index_select(0, parent_idx), active_rb.index_select(0, parent_idx),
            parent_last, chosen_toks, step_idx, blank_id=blank_id,
        )
        active_seqs = [active_seqs[c[0]] + [c[1]] for c in chosen]
        active_aed = [c[3] for c in chosen]

    if not finished:
        for bi, seq in enumerate(active_seqs):
            eos_ctc = float(torch.logaddexp(active_rn[bi, -1], active_rb[bi, -1]).item())
            finished.append((tuple(seq[1:]), ctc_weight * eos_ctc + dec_weight * active_aed[bi] + length_bonus * (len(seq) - 1)))

    finished.sort(key=lambda x: x[1], reverse=True)
    return finished[0][0] if finished else ()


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
    repo_or_dir: str | Path = "Nukthean/krama-asr-khmer",
    device: str | None = None,
) -> tuple[KramaKhmerASR, list[str]]:
    """Load KramaKhmerASR model and vocabulary from Hugging Face or a local folder."""
    local_dir = Path(repo_or_dir)
    if not local_dir.is_dir():
        local_dir = Path(snapshot_download(repo_id=str(repo_or_dir)))

    cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((local_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens: list[str] = list(vocab["tokens"])

    model = KramaKhmerASR(cfg)
    state_dict = load_safetensors(str(local_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.float()
    model.eval()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, tokens


@torch.no_grad()
def transcribe(
    model: KramaKhmerASR,
    tokens: list[str],
    audio: Union[str, Path, np.ndarray, torch.Tensor],
    sr: Optional[int] = None,
    mode: str = "joint",
    use_decoder: Optional[bool] = None,
    beam_size: Optional[int] = None,
    ctc_weight: Optional[float] = None,
    dec_weight: Optional[float] = None,
    chunk_seconds: float = 25.0,
    length_bonus: float = 0.0,
) -> str:
    """Transcribe an audio file or 1D waveform to Khmer text.

    Modes:
      - ``"joint"`` (default): Step-by-step joint CTC + 3L decoder beam search (best accuracy).
      - ``"beam5"``: Fast CTC beam-5 + 3L decoder rescoring.
      - ``"greedy"``: Fastest CTC greedy decoding.
    """
    if use_decoder is not None:
        mode = "beam5" if use_decoder else "greedy"
    if mode not in ("joint", "beam5", "greedy"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'joint', 'beam5', or 'greedy'.")

    if isinstance(audio, (str, Path)):
        wav_np, file_sr = sf.read(str(audio), dtype="float32", always_2d=True)
        wav_np = wav_np.mean(axis=1)
        src_sr = file_sr
    elif isinstance(audio, torch.Tensor):
        wav_np = audio.detach().cpu().float().numpy()
        if wav_np.ndim == 2:
            wav_np = wav_np.mean(axis=0 if wav_np.shape[0] <= 8 else 1)
        src_sr = sr or SAMPLE_RATE
    else:
        wav_np = np.asarray(audio, dtype=np.float32)
        if wav_np.ndim == 2:
            wav_np = wav_np.mean(axis=1)
        src_sr = sr or SAMPLE_RATE

    if src_sr != SAMPLE_RATE and wav_np.size > 0:
        wav_np = soxr.resample(wav_np, src_sr, SAMPLE_RATE).astype(np.float32)
    if wav_np.size == 0:
        return ""

    st = model.special_tokens
    blank_id, special_ids = st["blank_id"], st["special_ids"]
    device = next(model.parameters()).device

    out_parts: list[str] = []
    for chunk in _split_long_audio(wav_np, chunk_seconds=chunk_seconds, sr=SAMPLE_RATE):
        wav_t = torch.from_numpy(chunk).unsqueeze(0).to(device)
        wav_lens = torch.tensor([len(chunk)], dtype=torch.long, device=device)
        logits_l6, hidden_l6, enc_mask, out_lens = model.encode(wav_t, wav_lens)
        t_len = int(out_lens[0].item())
        if t_len <= 0:
            continue

        if mode == "greedy":
            ids = _greedy_ctc_decode(logits_l6, out_lens, blank_id=blank_id, special_ids=special_ids)[0]
            out_parts.append(_decode_tokens(ids, tokens, special_ids))
            continue

        log_probs = F.log_softmax(logits_l6[0, :t_len].float(), dim=-1)
        if mode == "joint":
            seq = _watanabe_joint_beam_decode(
                model=model,
                hidden_l6_1d=hidden_l6[0, :t_len],
                ctc_log_probs_tf=log_probs,
                beam_size=8 if beam_size is None else int(beam_size),
                ctc_weight=0.25 if ctc_weight is None else float(ctc_weight),
                dec_weight=0.75 if dec_weight is None else float(dec_weight),
                length_bonus=length_bonus,
            )
            out_parts.append(_decode_tokens(seq, tokens, special_ids))
            continue

        cands = _prefix_ctc_beam_search(
            log_probs.cpu(), blank_id=blank_id, special_ids=special_ids,
            beam_size=5 if beam_size is None else int(beam_size),
        )
        if not cands:
            ids = _greedy_ctc_decode(logits_l6, out_lens, blank_id=blank_id, special_ids=special_ids)[0]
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
    ap = argparse.ArgumentParser(description="Transcribe Khmer audio with Krama ASR (PyTorch).")
    ap.add_argument("audio", type=Path, help="Input audio file path.")
    ap.add_argument("--model-dir", type=str, default=str(Path(__file__).absolute().parent))
    ap.add_argument("--mode", choices=("joint", "beam5", "greedy"), default="joint")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    model, tokens = load_model(args.model_dir, device=args.device)
    print(transcribe(model, tokens, args.audio, mode=args.mode))


if __name__ == "__main__":
    main()
