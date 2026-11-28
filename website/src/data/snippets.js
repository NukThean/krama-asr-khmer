export const SNIPPETS = {
  onnx: `# Zero-PyTorch CPU inference (1.76x faster than PyTorch on CPU)
# pip install onnxruntime numpy soundfile soxr huggingface_hub

from huggingface_hub import hf_hub_download
import importlib.util

mod_path = hf_hub_download("Nukthean/krama-asr-khmer-onnx", "krama_onnx.py")
spec = importlib.util.spec_from_file_location("krama_onnx", mod_path)
krama_onnx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(krama_onnx)

session, tokens = krama_onnx.load_model("Nukthean/krama-asr-khmer-onnx")

# Greedy CTC (~0.188s/clip median on Intel Core i5-13400F)
print("Greedy:", krama_onnx.transcribe(session, tokens, "khmer_audio.wav"))

# Beam-5 + 3-layer Causal Decoder rescoring (3.34% macro CER)
print("Beam-5:", krama_onnx.transcribe(session, tokens, "khmer_audio.wav", use_decoder=True, beam_size=5))`,

  pytorch: `# PyTorch bfloat16 release (GPU & fine-tuning)
# pip install "torch>=2.6" "transformers>=5.22" "safetensors>=0.8.0" soundfile soxr huggingface_hub

from huggingface_hub import hf_hub_download
import importlib.util

mod_path = hf_hub_download("Nukthean/krama-asr-khmer", "krama_asr.py")
spec = importlib.util.spec_from_file_location("krama_asr", mod_path)
krama_asr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(krama_asr)

model, tokens = krama_asr.load_model("Nukthean/krama-asr-khmer")

# Beam-5 CTC + 3L Causal Decoder joint rescoring (recommended accuracy)
text = krama_asr.transcribe(model, tokens, "khmer_audio.wav", use_decoder=True, beam_size=5)
print(text)`,

  bibtex: `@misc{nukthean2026kramaasrkhmer,
  title  = {Krama Khmer ASR: Scaling Multi-Domain Khmer Speech Recognition},
  author = {Nukthean},
  year   = {2026},
  url    = {https://huggingface.co/Nukthean/krama-asr-khmer}
}`,
};
