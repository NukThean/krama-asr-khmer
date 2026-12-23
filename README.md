# Krama Khmer ASR v3 (`krama-asr-khmer`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF PyTorch Model](https://img.shields.io/badge/HuggingFace-PyTorch_Model-yellow)](https://huggingface.co/Nukthean/krama-asr-khmer)
[![HF ONNX INT8](https://img.shields.io/badge/HuggingFace-ONNX_INT8-orange)](https://huggingface.co/Nukthean/krama-asr-khmer-onnx)
[![Live Browser Demo](https://img.shields.io/badge/HuggingFace-Live_Browser_Demo-green)](https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo)
[![HF Corpus](https://img.shields.io/badge/HuggingFace-Cleaned_Corpus-lightgrey)](https://huggingface.co/datasets/Nukthean/krama-asr-khmer-corpus)

**Krama Khmer ASR v3** (`345M` params, Apache-2.0) is an open-source Khmer speech-to-text model fine-tuned from Google's [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) on **1,744 hours** of Khmer speech, with offline CPU, GPU, and browser support.

This repository contains the standalone Python inference modules (`krama_onnx.py`, `krama_asr.py`), the self-hostable browser app (`web/`), and the demo website (`website/`). Model weights are hosted on Hugging Face and downloaded automatically on first run.

## Deployment Options

| Target | Hugging Face Repo | Size | Decoding | Best For |
|---|---|---:|---|---|
| **Offline CPU (ONNX INT8)** | [`Nukthean/krama-asr-khmer-onnx`](https://huggingface.co/Nukthean/krama-asr-khmer-onnx) | `366 MB` | `joint` / `beam5` / `greedy` | Zero-PyTorch offline CPU |
| **GPU / PyTorch** | [`Nukthean/krama-asr-khmer`](https://huggingface.co/Nukthean/krama-asr-khmer) | `662 MB` | `joint` / `beam5` / `greedy` | GPU pipelines & fine-tuning |
| **In-Browser (WASM)** | [`Nukthean/krama-asr-khmer-demo`](https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo) | `~340 MB` cached | `greedy` | 100% client-side via `onnxruntime-web` |

## Benchmarks (4 Public Datasets, 765 Clips)

Evaluated across 4 public Khmer test sets (`DDD`, `NXKMER`, unseen `FLEURS`, and 8 held-out unseen `iAny` speakers). Lower CER is better.

| Model | DDD | NXKMER | FLEURS *(unseen)* | iAny *(unseen)* |
|---|---:|---:|---:|---:|
| **Krama v3 (`joint`, default)** | 2.76% | **4.02%** | **5.19%** | 2.51% |
| Krama v3 (`beam5`, fast) | 3.70% | 4.13% | 6.18% | 2.82% |
| Krama v3 (`greedy`, fastest) | 4.34% | 4.40% | 6.53% | 2.92% |
| Krama v2 (`beam5`) | 3.20% | 4.12% | 6.12% | 2.69% |
| Sota-ASR-Khmer v4b (`beam5`) | **2.08%** | 4.35% | 5.64% | **2.28%** |

## Quick Start

### 1. Offline CPU Inference (Zero PyTorch — Recommended for CPU)

```bash
pip install -r requirements-onnx.txt
```

```bash
# Auto-downloads INT8 ONNX weights from Hugging Face on first run
python krama_onnx.py speech.wav                 # default: joint (best accuracy)
python krama_onnx.py speech.wav --mode beam5    # fast beam-5 + decoder
python krama_onnx.py speech.wav --mode greedy   # fastest (encoder only)
```

```python
import krama_onnx

# Default: best accuracy (joint CTC + 3L decoder)
model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx")
print(krama_onnx.transcribe(model, tokens, "speech.wav"))

# Fastest CPU mode (encoder only, skips downloading decoder.int8.onnx)
fast_model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx", load_decoder=False)
print(krama_onnx.transcribe(fast_model, tokens, "speech.wav", mode="greedy"))
```

### 2. PyTorch Inference (GPU / CPU)

```bash
pip install -r requirements-pytorch.txt
```

```python
import krama_asr

model, tokens = krama_asr.load_model("Nukthean/krama-asr-khmer")
print(krama_asr.transcribe(model, tokens, "speech.wav"))                # default: mode="joint"
print(krama_asr.transcribe(model, tokens, "speech.wav", mode="beam5"))  # faster
print(krama_asr.transcribe(model, tokens, "speech.wav", mode="greedy")) # fastest
```

### 3. Self-Host the Offline Browser Demo (`web/`)

```bash
python -m http.server 8000 --directory web
# Open http://localhost:8000
```

Audio never leaves the browser; the INT8 ONNX encoder is fetched once from Hugging Face and cached via the browser Cache API.

## Base Model & Training Data

- **Base Model:** [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) audio encoder + 6-layer bidirectional RoPE CTC reader + 3-layer causal Khmer decoder (`345M` total parameters, `4,096`-token Khmer vocabulary).
- **Training Corpus (`1,744 hours`):** Cleaned and deduplicated multi-domain Khmer speech ([`Nukthean/krama-asr-khmer-corpus`](https://huggingface.co/datasets/Nukthean/krama-asr-khmer-corpus)), built with huge thanks to the open-source Khmer speech community:
  - **[Digital Divide Data — Khmer Speech Dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset)** (`DDD`)
  - **[NTQAI — NXKMER-TTS-450](https://huggingface.co/datasets/NTQAI/nxkmer-tts-450)** (`NXKMER`)
  - **[Google FLEURS (`km_kh`)](https://huggingface.co/datasets/google/fleurs)**
  - **[sengtha — iAny Khmer Voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice)** (`iAny`, 8 speakers held out for unseen evaluation)
  - **[OpenSLR 42 — Khmer](https://www.openslr.org/42/)** (`OpenSLR-42`)
  - **[seanghay — MPWT Speech](https://huggingface.co/datasets/seanghay/khmer_mpwt_speech)** & **[GRKPP Speech](https://huggingface.co/datasets/seanghay/khmer_grkpp_speech)**
  - **Custom-set (`~200 h`):** Curated conversational Khmer and reading speech
  - **Augmentation:** [MUSAN](https://www.openslr.org/17/) noise & [OpenSLR RIRs](https://www.openslr.org/28/) room impulse responses

## Limitations

- **No English / Latin characters:** The vocabulary is Khmer-only, so it cannot emit English letters or digits — spoken English words are transliterated phonetically into Khmer script.
- Output is standard space-free Khmer script with basic punctuation (`។ ៗ ? !`).
- Heavy background noise or dense Khmer–English code-switching can introduce errors.
- Long audio (`> 25 s`) is automatically split at quiet valleys and stitched back cleanly.

## Citation

```bibtex
@misc{nukthean2026kramaasrkhmer,
  title  = {Krama Khmer ASR: Open-Source Multi-Domain Khmer Speech Recognition},
  author = {Nukthean},
  year   = {2026},
  url    = {https://huggingface.co/Nukthean/krama-asr-khmer}
}
```
