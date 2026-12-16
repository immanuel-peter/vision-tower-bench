---
license: mit
pipeline_tag: image-feature-extraction
library_name: transformers
tags:
- vision
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1214
---

# DeepSeek-ViT

This repository packages DeepSeek-ViT and the two-layer MLP projector from
[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

- 1017 weights: [41630d5](https://huggingface.co/immanuelpeter/DeepSeek-ViT/tree/41630d5bc2f905b7158a4ccd6f151b0b16d1b1e6)
- Original weights: [ddf337b](https://huggingface.co/immanuelpeter/DeepSeek-ViT/tree/ddf337b9a2c324e747fae71ed8ea0112b733ab4c)

## Contents

| File | Tensors | What it holds |
|---|---|---|
| `model.safetensors` | 259 | DeepSeek-ViT Tower |
| `projector.safetensors` | 4 | Two-layer MLP Aligner |
| `config.json` | | Vision-only `DeepSeekV41ViT` |
| `vision.py` | | Standalone ViT and Aligner used by `examples/inference.py` |
| `export_manifest.json` | | Source pin, source shards and tensor counts |

## Architecture

| Component | Details |
|---|---|
| Tower | 32 layers, 1024 hidden, 16 heads, 2816 intermediate, patch size 14, 2D-RoPE |
| Token compression | 3x3 unfold / pixel-unshuffle with padding |
| Aligner | `Linear(9216, 5120)`, GELU, `Linear(5120, 5120)`, both with bias |

## Usage

See [`examples/inference.py`](examples/inference.py) for image feature extraction.
`AutoModel.from_pretrained` will not load this repository. The example uses
[`vision.py`](vision.py) in this repo.

## Validation

The [parity check](https://github.com/immanuel-peter/vision-tower-bench/blob/main/vtb/parity/deepseek_v41.py)
compares all 259 Tower tensors and 4 Aligner tensors with the pinned parent checkpoint
using `torch.equal`. Fixed-image `tower`, `merged` and `projected` outputs also match a
Tower and Aligner rebuilt from the parent's tensors bit-for-bit in FP32 on CPU and in
BF16 on an NVIDIA H100 NVL.

## Reproduction

The [export script](https://github.com/immanuel-peter/vision-tower-bench/blob/main/vtb/adapters/deepseek_v41.py)
reads `vision.*` and `aligner.*` from the shards of `deepseek-ai/DeepSeek-V4.1-Flash-1214` that its weight index lists for them,
removes the prefixes, and writes the original BF16 tensors.

## Credits

DeepSeek released the DeepSeek-V4.1-Flash-1214 weights. DeepSeek-ViT is described in
[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://www.alphaxiv.org/abs/2609.deepseek-v4-1-flash).

## License

[MIT License](LICENSE), the same license as the source model.
