# ADR-004: Model Quantization (INT4 / INT8) & LRU Session Eviction

## Status
Accepted

## Context
A desktop utility coexists with IDEs, browsers, Docker, and video conferencing apps on 16–32 GB laptops. Keeping FP32 weights for a 3.8B LLM (~15 GB) plus vision/speech models permanently resident would exhaust VRAM and physical RAM, causing OS paging and sluggish desktop UX.

## Decision
1. **AWQ INT4 for Local LLM:** Deploy `Phi-3-mini-4k-instruct` in block-128 INT4 AWQ DirectML format (~2.13 GB total), fitting cleanly inside a 6 GB laptop GPU (RTX 4050) while preserving strong coding, summarization, and multilingual quality.
2. **Dynamic INT8 for Auxiliary CPU Models:** Quantize `intent_router`, `ink_gesture`, `audio_vad`, and `vision_resnet18` to `QUInt8` via ONNX Runtime dynamic quantization, cutting ResNet-18 from 46.7 MB to 11.7 MB (~4x reduction) while maintaining >0.99 cosine similarity.
3. **Bounded Memory via LRU Eviction:** `ModelCatalog` tracks per-session `LastUsedUtc` timestamps; when free physical RAM drops below 1.8–2.0 GB, a background watchdog evicts least-recently-used ONNX sessions automatically.

## Trade-offs
- **Pros:** Keeps steady-state disk & memory footprint practical for everyday laptops; dramatically reduces cold-load I/O and CPU bandwidth bottlenecks.
- **Cons:** Quantization introduces minor numerical drift (~0.6% cosine distance on ResNet-18 logits), verified continuously via automated `pytest` regression gates.

> **Note:** This record names the Phi-3 model used at the time. Kairo now ships Qwen2.5-1.5B, Qwen3-4B and Phi-4-mini. The decision itself still stands.
