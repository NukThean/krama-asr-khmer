export const SNIPPETS = {
  onnx: `# Zero-PyTorch CPU inference (dynamic INT8 ONNX, 366 MB total)
# pip install onnxruntime numpy soundfile soxr huggingface_hub

from huggingface_hub import hf_hub_download
import importlib.util

mod_path = hf_hub_download("Nukthean/krama-asr-khmer-onnx", "krama_onnx.py")
spec = importlib.util.spec_from_file_location("krama_onnx", mod_path)
krama_onnx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(krama_onnx)

# Best accuracy: joint CTC + 3L decoder (default)
model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx")
print(krama_onnx.transcribe(model, tokens, "khmer_audio.wav"))

# Fastest CPU mode (encoder only, skips downloading 26 MB decoder)
fast_model, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx", load_decoder=False)
print(krama_onnx.transcribe(fast_model, tokens, "khmer_audio.wav", mode="greedy"))`,

  pytorch: `# PyTorch bfloat16 release (GPU & fine-tuning)
# pip install "torch>=2.6" "transformers>=5.22" "safetensors>=0.8.0" soundfile soxr huggingface_hub

from huggingface_hub import hf_hub_download
import importlib.util

mod_path = hf_hub_download("Nukthean/krama-asr-khmer", "krama_asr.py")
spec = importlib.util.spec_from_file_location("krama_asr", mod_path)
krama_asr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(krama_asr)

model, tokens = krama_asr.load_model("Nukthean/krama-asr-khmer")

print(krama_asr.transcribe(model, tokens, "khmer_audio.wav"))                # default: joint
print(krama_asr.transcribe(model, tokens, "khmer_audio.wav", mode="beam5"))  # faster
print(krama_asr.transcribe(model, tokens, "khmer_audio.wav", mode="greedy")) # fastest`,

  bibtex: `@misc{nukthean2026kramaasrkhmer,
  title  = {Krama Khmer ASR: Open-Source Multi-Domain Khmer Speech Recognition},
  author = {Nukthean},
  year   = {2026},
  url    = {https://huggingface.co/Nukthean/krama-asr-khmer}
}`,
};
