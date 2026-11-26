# Krama Khmer ASR (`krama-asr-khmer`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF PyTorch Model](https://img.shields.io/badge/HuggingFace-PyTorch_Model-yellow)](https://huggingface.co/Nukthean/krama-asr-khmer)
[![HF ONNX INT8](https://img.shields.io/badge/HuggingFace-ONNX_INT8-orange)](https://huggingface.co/Nukthean/krama-asr-khmer-onnx)
[![Live Browser Demo](https://img.shields.io/badge/HuggingFace-Live_Browser_Demo-green)](https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo)
[![HF Corpus](https://img.shields.io/badge/HuggingFace-Cleaned_Corpus-lightgrey)](https://huggingface.co/datasets/Nukthean/krama-asr-khmer-corpus)

**Krama Khmer ASR** (`343.4M` unique parameters, Apache-2.0) is an open-source Khmer speech-to-text (Cambodian ASR) model trained on `1,568.77 hours` across 8 domains for offline CPU, GPU, and browser inference.

Built atop Google's [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) speech tower, it pairs a 6-layer Bidirectional RoPE InterCTC reader with a 3-layer causal cluster decoder over a `3,072`-unit Khmer orthographic cluster vocabulary. This repository provides the standalone Python inference modules (`krama_onnx.py`, `krama_asr.py`) and the self-hostable client-side browser demo (`web/`); model weights are hosted on Hugging Face and downloaded automatically on first run.

## Deployment Options

| Target | Hugging Face Repo | Size | Decoding | Best For |
|---|---|---:|---|---|
| **Offline CPU (ONNX INT8)** | [`Nukthean/krama-asr-khmer-onnx`](https://huggingface.co/Nukthean/krama-asr-khmer-onnx) | `358.3 MiB` | Greedy / Beam-5 | Zero-PyTorch CPU (`1.76×` faster, `0.188 s/clip` Greedy) |
| **GPU / PyTorch** | [`Nukthean/krama-asr-khmer`](https://huggingface.co/Nukthean/krama-asr-khmer) | `658.2 MiB` | Greedy / Beam-5 | GPU / PyTorch pipelines & fine-tuning |
| **In-Browser (WASM)** | [`Nukthean/krama-asr-khmer-demo`](https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo) | `~350 MB` cached | Greedy | 100% client-side demo via `onnxruntime-web` (no server) |

---

## Quick Start

### 1. Offline CPU Inference (Zero PyTorch — Recommended for CPU)

```bash
pip install -r requirements-onnx.txt
```

**CLI:**
```bash
# Auto-downloads INT8 ONNX weights from Hugging Face on first run
python krama_onnx.py path/to/your_audio.wav          # Fast Greedy CTC (~0.188 s/clip)
python krama_onnx.py path/to/your_audio.wav --beam5  # Beam-5 + 3L Decoder rescoring
```

**Python:**
```python
import krama_onnx

# Pass load_decoder=False to skip decoder.int8.onnx (23.9 MiB) if using Greedy only
model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx")

text_fast = krama_onnx.transcribe(model, tokens, "path/to/your_audio.wav")
text_beam5 = krama_onnx.transcribe(model, tokens, "path/to/your_audio.wav", use_decoder=True, beam_size=5)
```

> **Tip:** `transcribe()` also accepts an in-memory `np.ndarray` waveform with `sr=<sample_rate>`. Pass `providers=[...]` to `load_model()` for non-CPU ONNX Runtime execution providers, or `num_threads=N` to override automatic CPU thread capping.

### 2. PyTorch Inference (GPU / CPU)

```bash
pip install -r requirements-pytorch.txt
```

```python
import krama_asr

# Auto-selects CUDA if available, else CPU (override with device="cpu" or "cuda")
model, tokens = krama_asr.load_model("Nukthean/krama-asr-khmer")

text_fast = krama_asr.transcribe(model, tokens, "path/to/your_audio.wav")
text_beam5 = krama_asr.transcribe(model, tokens, "path/to/your_audio.wav", use_decoder=True, beam_size=5)
```

### 3. Self-Host the Offline Browser Demo (`web/`)

The [`web/`](web/) directory contains the static `onnxruntime-web` (WASM) app deployed at [`Nukthean/krama-asr-khmer-demo`](https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo). Serve it from any static HTTP server:

```bash
python -m http.server 8000 --directory web
# Open http://localhost:8000
```

Audio never leaves the browser; the INT8 ONNX encoder is fetched once from Hugging Face and cached via the browser Cache API.

---

## Model Architecture

| Component | Details |
|---|---|
| **Audio Encoder** | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) Audio Tower (12-layer Conformer) |
| **Adapter** | `Gemma4MultimodalEmbedder` (`1536 -> 512`) |
| **CTC Reader** | 6-layer Bidirectional RoPE Self-Attention (`d_model=512`, `8` heads, `d_ff=2048`) with InterCTC taps at L2 & L4 |
| **CTC Output Head** | 2-layer SwiGLU bottleneck (`512 -> 1024 -> 3,072`) |
| **Decoder Rescorer** | 3-layer Causal Transformer (`d_model=512`, `8` heads, cross-attention to Reader L6, pretrained on `573,689` Khmer sentences) |
| **Vocabulary** | `3,072` Khmer orthographic clusters (`<blank>`, `<unk>`, `<s>`, `</s>`, `<pad>` + `3,067` clusters) |

---

## Evaluation Benchmarks

All metrics below are **normalized, space-free Khmer Character Error Rate (CER)** (`NFC` normalization, `ឲ្យ/អោយ -> ឱ្យ`, whitespace and Khmer/ASCII punctuation stripped).

> **Cleaned & Audio-Verified Data:** Public Khmer speech datasets often contain legacy encoding bugs, invalid character ordering, and transcript typos. Both training and evaluation splits use [`Nukthean/krama-asr-khmer-corpus`](https://huggingface.co/datasets/Nukthean/krama-asr-khmer-corpus) (repaired Unicode/subscript order, spoken Khmer numbers, Khmer transliteration of Latin loanwords, and audio-verified typo fixes — `755` valid `FLEURS test` clips vs. `771` raw), so the model outputs valid Khmer script for real-world use and benchmarks measure recognition accuracy rather than dataset noise. *(Note: scores on cleaned references are not directly comparable to raw upstream transcripts.)*

### Clean 5-Domain Benchmark (`975` Clips / `136.4 min`, Intel Core i5-13400F CPU)

| Split | Clips | Domain | PyTorch Greedy | ONNX INT8 Greedy | ONNX Greedy CPU | PyTorch Beam-5 | **ONNX INT8 Beam-5** | ONNX Beam-5 CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **DDD test** | `200` | In-domain (seen speakers) | `3.53%` | `3.63%` | `0.188 s` | `3.20%` | **`3.20%`** | `0.284 s` |
| **NXKMER test** | `205` | In-domain | `4.28%` | `4.26%` | `0.242 s` | `4.12%` | **`4.13%`** | `0.374 s` |
| **Slang val** | `210` | In-domain (synthetic colloquial) | `0.69%` | `0.68%` | `0.161 s` | `0.49%` | **`0.50%`** | `0.253 s` |
| **FLEURS test** | `200` | **Unseen speakers & text** | `6.34%` | `6.39%` | `0.375 s` | `6.12%` | **`6.17%`** | `0.544 s` |
| **iAny unseen** | `160` | **Unseen speakers** (`8` held-out) | `2.92%` | `2.99%` | `0.107 s` | `2.69%` | **`2.69%`** | `0.161 s` |
| **All-5 Macro** | `975` | All 5 splits | `3.55%` | `3.59%` | **`0.188 s`** | `3.33%` | **`3.34%`** | **`0.293 s`** |

### Full Split Evaluation (PyTorch `RTX 5090 bf16`)

| Split | Clips | Greedy CER | Greedy Exact | **Beam-5 CER** | **Beam-5 Exact** |
|---|---:|---:|---:|---:|---:|
| **FLEURS test (unseen)** | `755` | `6.50%` | `12.2%` | **`6.32%`** | `15.0%` |
| **DDD test** | `300` | `3.88%` | `31.3%` | **`3.58%`** | `40.0%` |
| **NXKMER test** | `205` | `4.28%` | `32.7%` | **`4.13%`** | `34.1%` |
| **Slang val** | `210` | `0.71%` | `78.6%` | **`0.49%`** | `87.1%` |

---

## Limitations & Scope

- **No Automatic Word Segmentation / Punctuation:** Outputs clean space-free Khmer Unicode script (`vocab_cleaned-v9.json`). Downstream word segmentation or punctuation restoration can be applied if spaced display text is needed.
- **Long Audio (> 25s):** `krama_onnx.py` chunks audio > 25s at low-energy pause valleys (`_split_long_audio`); `krama_asr.py` chunks into 25s windows.
- **Vocabulary Normalization:** Numerals, Latin tokens, and colloquial variants follow the training normalization (`ឲ្យ/អោយ -> ឱ្យ`).

---

<details>
<summary>សេចក្តីសង្ខេបជាភាសាខ្មែរ (Khmer Summary)</summary>

**Krama Khmer ASR** (`krama-asr-khmer`) គឺជាម៉ូដែលបំប្លែងសំឡេងជាអក្សរខ្មែរ (Khmer Speech-to-Text / ការស្គាល់សំឡេងភាសាខ្មែរ) បែប Open-Source (អាជ្ញាប័ណ្ណ Apache-2.0) ដែលមានប៉ារ៉ាម៉ែត្រ `343.4M` និងត្រូវបានបណ្តុះបណ្តាលលើទិន្នន័យសំឡេងភាសាខ្មែរ `1,568.77` ម៉ោង ឆ្លងកាត់ `8` ប្រភេទទិន្នន័យ ដោយប្រើវាក្យសព្ទកន្សោមអក្សរខ្មែរ `3,072` ឯកតា។ ម៉ូដែលនេះអាចដំណើរការដោយគ្មានអ៊ីនធឺណិត (offline) លើ GPU, CPU (ONNX INT8) និងផ្ទាល់ក្នុងកម្មវិធីរុករកតាមអ៊ីនធឺណិត (browser) ដោយសម្រេចបានអត្រាខុសតួអក្សរ (Beam-5 CER) `6.32%` លើ FLEURS test, `3.58%` លើ DDD test, `2.69%` លើអ្នកនិយាយថ្មី iAny និងមធ្យមភាគ `3.33%` លើសំណុំតេស្ត 5-domain។

</details>

## Citation

```bibtex
@misc{nukthean2026kramaasrkhmer,
  title  = {Krama Khmer ASR: Scaling Multi-Domain Khmer Speech Recognition},
  author = {Nukthean},
  year   = {2026},
  url    = {https://huggingface.co/Nukthean/krama-asr-khmer}
}
```

## Acknowledgments

Built atop Google's [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) speech tower, open Khmer speech datasets from Digital Divide Data, NTQAI, Google FLEURS, OpenSLR-42, `seanghay`, `sengtha`, and community contributors, plus acoustic augmentation corpora **MUSAN** (OpenSLR-17) and **RIRs & Noises** (OpenSLR-28).
