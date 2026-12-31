# ONNX Quantization & Multilingual E5 Embedding Guide

## 1. Local LLM Quantization Matrix

| Model | Quantization | Provider | Footprint | Target Use Case |
| --- | --- | --- | --- | --- |
| `Qwen2.5-1.5B` | INT4 AWQ | DirectML / CPU | 1.34 GB | Fast command bar completions & battery mode |
| `Qwen3-4B` | INT4 AWQ | DirectML | 3.05 GB | High-accuracy `/jp` & `/en` translation and code explanation |
| `Phi-4-mini` | INT4 AWQ | DirectML | 3.41 GB | Explicit `Phi4` reasoning tier |

## 2. Bilingual Embeddings (`multilingual_e5_small_uint8.onnx`)

Kairo computes 384-dimensional English/Japanese embeddings using QUInt8-quantized `intfloat/multilingual-e5-small`:

- **Mandatory E5 prefixes**: Documents MUST be prefixed with `"passage: "` and queries with `"query: "` before SentencePiece tokenization (`me5_vocab.json`, max 192 tokens).
- **Mean pooling & L2 normalization**: Average all non-padding token hidden states and divide by L2 norm (`sqrt(sum_sq) + 1e-8`) so inner product equals cosine similarity.
- **Anisotropy gate**: Multilingual E5-Small unrelated pairs cluster around `0.74–0.80`; `LocalRagEngine.Query` applies a similarity floor of `0.815` (or `0.805` when hybrid RRF >= `0.032`).
