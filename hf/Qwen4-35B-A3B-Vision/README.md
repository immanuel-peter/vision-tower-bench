---
license: apache-2.0
pipeline_tag: image-feature-extraction
library_name: transformers
tags:
- vision
base_model:
- Qwen/Qwen4-35B-A3B
---

# Qwen4-35B-A3B Vision

This repository packages the Tower and learned merger from
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Contents

| File | Tensors | What it holds |
|---|---|---|
| `model.safetensors` | 333 | Tower and learned merger, extracted from source shards 11, 31, 32 and 33 |
| `config.json` | | Vision-only `Qwen3_5VisionConfig` |
| `preprocessor_config.json` | | Qwen image preprocessing configuration |
| `export_manifest.json` | | Source pin and tensor counts |
| `LICENSE` | | Apache License 2.0 |

Qwen implements the learned merger inside `Qwen3_5VisionModel`, so this repository does
not need a separate Projector file. The parent's `Qwen4MoeVisionModel` adds nothing to
`Qwen3_5MoeVisionModel`, so the same tensors load into `Qwen3_5VisionModel` strictly.

## Architecture

| Component | Details |
|---|---|
| Tower | 27 layers, 1152 hidden, 16 heads, 4304 intermediate, patch size 16 |
| Token compression | 2x2 spatial grouping |
| Learned merger | `LayerNorm(1152)`, `Linear(4608, 4608)`, GELU, `Linear(4608, 2048)` |

`last_hidden_state` contains the raw Tower tokens. `pooler_output` contains the merged
features at the language-model width. At 448 pixels the example reports Tower
`(1, 784, 1152)`, merged `(1, 196, 4608)` and projected `(1, 196, 2048)`.

## Usage

See [`examples/inference.py`](examples/inference.py) for image feature extraction.

## Validation

The [parity check](https://github.com/immanuel-peter/vision-tower-bench/blob/main/vtb/parity/qwen3_5.py) compares all 333 tensors with the pinned parent checkpoint using
`torch.equal`. Fixed-image Tower, merged and projected outputs also match a Tower rebuilt
from the parent's tensors bit-for-bit, and the native `Qwen4ExpVisionModel` from
Transformers bit-for-bit, in FP32 on CPU and in BF16 on an NVIDIA H100 NVL.

## Reproduction

The [export script](https://github.com/immanuel-peter/vision-tower-bench/blob/main/vtb/adapters/qwen3_5.py)
reads `model.visual.*` from shards 11, 31, 32 and 33 of `Qwen/Qwen4-35B-A3B`, removes the
prefix, and writes the original BF16 tensors. The script pins the parent revision.

## Credits

Qwen released the Qwen4-35B-A3B weights and the native Transformers implementation.

## License

[Apache License 2.0](LICENSE), the same license as the source model.
