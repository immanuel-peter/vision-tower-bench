"""Mistral Large 4 Pixtral Tower and patch-merge Projector.

The parent ships only Mistral-native ``consolidated-*`` shards. Mistral applies
RoPE to interleaved (real, imaginary) channel pairs, while HF's Pixtral rotates
halves, so ``wq`` and ``wk`` are permuted per head while renaming. Every other
tensor is copied bit for bit.
"""

import copy
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import Mistral3Config, PixtralVisionConfig, PixtralVisionModel
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector

from vtb.adapters.base import Inputs
from vtb.adapters.common import (
    ImagePreprocess,
    default_device,
    depth_points,
    make_batch,
    stack_pixels,
)
from vtb.bundle import write_bundle
from vtb.bundle_manifest import copy_assets, write_manifest
from vtb.feature_batch import FeatureBatch
from vtb.models.pixtral_large4 import (
    PixtralLarge4VisionConfig,
    PixtralLarge4VisionModel,
    encode,
)
from vtb.provenance import check_provenance, log_loaded, open_release
from vtb.shards import load_prefixed

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Checkpoint:
    name: str
    model_id: str
    repo: str
    revision: str
    shard: str
    license_file: str = "LICENSE"
    has_config_json: bool = True

    @property
    def release_dir(self) -> Path:
        return ROOT / "hf" / self.model_id.split("/")[-1]

    @property
    def override(self) -> Path | None:
        override = os.environ.get(f"VTB_{self.name.upper()}_BUNDLE")
        return Path(override) if override else None

    def bundle_dir(self) -> Path:
        return self.override or self.release_dir

    def open(self, bundle: Path | None = None) -> Path:
        local = bundle or self.override
        if local is None and (self.release_dir / "model.safetensors").is_file():
            local = self.release_dir
        return open_release(self.model_id, self.repo, self.revision, bundle=local)


LARGE_4 = Checkpoint(
    "mistral_large4",
    "immanuelpeter/PixtralViT-Large-4",
    "mistralai/Mistral-Large-4-1T-A52B",
    "f12dabdc0c1e99e7f7924461a6f308859b05af4d",
    "consolidated-00053-of-00054.safetensors",
)
NANO_5 = Checkpoint(
    "nemochonk_nano",
    "immanuelpeter/PixtralViT-Nano-5",
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
    "consolidated-00003-of-00004.safetensors",
    license_file="LICENSE.md",
    has_config_json=False,
)
CHECKPOINTS = {item.name: item for item in (LARGE_4, NANO_5)}
MODEL_ID = LARGE_4.model_id
RELEASE_DIR = LARGE_4.release_dir
MODELING_SOURCE = ROOT / "vtb/models/pixtral_large4.py"
SOURCE_REPO = LARGE_4.repo
SOURCE_REVISION = LARGE_4.revision
SOURCE_INDEX = "consolidated.safetensors.index.json"
TOWER_PREFIX = "vision_encoder."
PROJECTOR_PREFIXES = (
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
)
SOURCE_PREFIXES = (TOWER_PREFIX, *PROJECTOR_PREFIXES)
TOWER_TENSORS = 272
PROJECTOR_TENSORS = 4
PATCH_SIZE = 14
MERGE_SIZE = 2
ALIGN = PATCH_SIZE * MERGE_SIZE
NUM_HEADS = 16
# OpenAI CLIP statistics from the parent's PixtralImageProcessor.
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

_LAYER = r"vision_encoder\.transformer\.layers\.(\d+)\."
_RULES = (
    (r"^vision_encoder\.patch_conv\.weight$", "vision_tower.patch_conv.weight"),
    (r"^vision_encoder\.ln_pre\.weight$", "vision_tower.ln_pre.weight"),
    (
        _LAYER + r"attention\.wq\.weight$",
        r"vision_tower.transformer.layers.\1.attention.q_proj.weight",
    ),
    (
        _LAYER + r"attention\.wk\.weight$",
        r"vision_tower.transformer.layers.\1.attention.k_proj.weight",
    ),
    (
        _LAYER + r"attention\.wv\.weight$",
        r"vision_tower.transformer.layers.\1.attention.v_proj.weight",
    ),
    (
        _LAYER + r"attention\.wo\.weight$",
        r"vision_tower.transformer.layers.\1.attention.o_proj.weight",
    ),
    (
        _LAYER + r"feed_forward\.w1\.weight$",
        r"vision_tower.transformer.layers.\1.feed_forward.gate_proj.weight",
    ),
    (
        _LAYER + r"feed_forward\.w2\.weight$",
        r"vision_tower.transformer.layers.\1.feed_forward.down_proj.weight",
    ),
    (
        _LAYER + r"feed_forward\.w3\.weight$",
        r"vision_tower.transformer.layers.\1.feed_forward.up_proj.weight",
    ),
    (
        _LAYER + r"attention_norm\.weight$",
        r"vision_tower.transformer.layers.\1.attention_norm.weight",
    ),
    (
        _LAYER + r"ffn_norm\.weight$",
        r"vision_tower.transformer.layers.\1.ffn_norm.weight",
    ),
    (r"^pre_mm_projector_norm\.weight$", "multi_modal_projector.norm.weight"),
    (
        r"^patch_merger\.merging_layer\.weight$",
        "multi_modal_projector.patch_merger.merging_layer.weight",
    ),
    (
        r"^vision_language_adapter\.w_in\.weight$",
        "multi_modal_projector.linear_1.weight",
    ),
    (
        r"^vision_language_adapter\.w_out\.weight$",
        "multi_modal_projector.linear_2.weight",
    ),
)
ROTARY_TARGETS = (".attention.q_proj.weight", ".attention.k_proj.weight")


def remap_key(name: str) -> str:
    """Return the HF name for one Mistral-native vision tensor, or raise."""
    for pattern, target in _RULES:
        renamed, count = re.subn(pattern, target, name)
        if count:
            return renamed
    raise KeyError(f"no HF name for {name}")


def is_rotary(hf_name: str) -> bool:
    return hf_name.endswith(ROTARY_TARGETS)


def interleaved_to_halves(weight: torch.Tensor, heads: int = NUM_HEADS) -> torch.Tensor:
    """Reorder each head's output rows from (re, im) pairs to [re..., im...].

    Mistral rotates channel pairs (2i, 2i + 1) as one complex number. HF rotates
    channel i with channel i + head_dim / 2, so pair member 0 goes to the first
    half and member 1 to the second.
    """
    rows, cols = weight.shape
    half = rows // heads // 2
    return weight.view(heads, half, 2, cols).transpose(1, 2).reshape(rows, cols)


def halves_to_interleaved(weight: torch.Tensor, heads: int = NUM_HEADS) -> torch.Tensor:
    rows, cols = weight.shape
    half = rows // heads // 2
    return weight.view(heads, 2, half, cols).transpose(1, 2).reshape(rows, cols)


def convert(
    native: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split native tensors into HF Tower and Projector state dicts."""
    tower, projector = {}, {}
    for name, tensor in native.items():
        hf_name = remap_key(name)
        if is_rotary(hf_name):
            tensor = interleaved_to_halves(tensor)
        if hf_name.startswith("vision_tower."):
            tower[hf_name.removeprefix("vision_tower.")] = tensor
        else:
            projector[hf_name.removeprefix("multi_modal_projector.")] = tensor
    if len(tower) != TOWER_TENSORS or len(projector) != PROJECTOR_TENSORS:
        raise ValueError(
            f"expected {TOWER_TENSORS} + {PROJECTOR_TENSORS} tensors, got {len(tower)} + {len(projector)}"
        )
    return tower, projector


def source_json(filename: str, checkpoint: Checkpoint = LARGE_4) -> dict:
    return json.loads(
        Path(
            hf_hub_download(checkpoint.repo, filename, revision=checkpoint.revision)
        ).read_text()
    )


def source_config(checkpoint: Checkpoint = LARGE_4) -> dict:
    if checkpoint.has_config_json:
        return source_json("config.json", checkpoint)
    base = copy.deepcopy(source_json("config.json", LARGE_4))
    params = source_json("params.json", checkpoint)
    vision = params["vision_encoder"]
    base["text_config"]["hidden_size"] = params["dim"]
    base["text_config"]["rms_norm_eps"] = params["norm_eps"]
    base["spatial_merge_size"] = vision["spatial_merge_size"]
    base["multimodal_projector_bias"] = vision["adapter_bias"]
    base["projector_hidden_act"] = (
        "gelu_pytorch_tanh" if vision.get("projector_gelu_tanh_approximate") else "gelu"
    )
    return base


def source_index(checkpoint: Checkpoint = LARGE_4) -> dict[str, str]:
    """Vision tensor name to shard, discovered from the pinned index by prefix."""
    weight_map = source_json(SOURCE_INDEX, checkpoint)["weight_map"]
    return {
        name: shard
        for name, shard in weight_map.items()
        if name.startswith(SOURCE_PREFIXES)
    }


def source_weights(checkpoint: Checkpoint = LARGE_4) -> dict[str, torch.Tensor]:
    """Fetch only the vision tensors, by byte range, under their native names."""
    index = source_index(checkpoint)
    native = {}
    for prefix in SOURCE_PREFIXES:
        shards = sorted(
            {shard for name, shard in index.items() if name.startswith(prefix)}
        )
        for name, tensor in load_prefixed(
            checkpoint.repo, shards, prefix, revision=checkpoint.revision
        ).items():
            native[prefix + name] = tensor
    if set(native) != set(index):
        raise ValueError(
            f"vision tensors differ from the pinned index: {sorted(set(index) ^ set(native))[:5]}"
        )
    if any(tensor.dtype != torch.bfloat16 for tensor in native.values()):
        raise ValueError(f"every {checkpoint.name} vision tensor should be BF16")
    return native


def vision_config(
    source: dict | None = None, checkpoint: Checkpoint = LARGE_4
) -> PixtralLarge4VisionConfig:
    source = source or source_config(checkpoint)
    settings = dict(source["vision_config"])
    settings.pop("model_type", None)
    return PixtralLarge4VisionConfig(**settings)


def projector_config(
    source: dict | None = None, checkpoint: Checkpoint = LARGE_4
) -> Mistral3Config:
    source = source or source_config(checkpoint)
    text = source["text_config"]
    vision = PixtralVisionConfig(
        **{k: v for k, v in source["vision_config"].items() if k != "model_type"}
    )
    return Mistral3Config(
        vision_config=vision.to_dict(),
        text_config={
            "model_type": "mistral",
            "hidden_size": text["hidden_size"],
            "rms_norm_eps": text["rms_norm_eps"],
        },
        spatial_merge_size=source["spatial_merge_size"],
        projector_hidden_act=source["projector_hidden_act"],
        multimodal_projector_bias=source["multimodal_projector_bias"],
        vision_feature_layer=source["vision_feature_layer"],
    )


def build_parts(
    tower_state: dict[str, torch.Tensor],
    projector_state: dict[str, torch.Tensor],
    tower_config: PixtralLarge4VisionConfig,
    mm_config: Mistral3Config,
    dtype: torch.dtype,
) -> tuple[PixtralLarge4VisionModel, Mistral3MultiModalProjector]:
    tower = PixtralLarge4VisionModel._from_config(tower_config, dtype=dtype)
    tower.load_state_dict(
        {name: tensor.to(dtype) for name, tensor in tower_state.items()}, strict=True
    )
    projector = Mistral3MultiModalProjector(mm_config).to(dtype)
    projector.load_state_dict(
        {name: tensor.to(dtype) for name, tensor in projector_state.items()},
        strict=True,
    )
    # RoPE frequencies stay float32 under BF16 weights, as HF from_pretrained keeps them.
    rotary = tower.patch_positional_embedding
    inv_freq, _ = rotary.compute_axial_rope_parameters(tower_config)
    rotary.inv_freq = inv_freq
    rotary.original_inv_freq = inv_freq.clone()
    return tower.eval(), projector.eval()


def load_source_parts(
    dtype: torch.dtype = torch.bfloat16,
    checkpoint: Checkpoint = LARGE_4,
) -> tuple[PixtralVisionModel, Mistral3MultiModalProjector]:
    source = source_config(checkpoint)
    tower_state, projector_state = convert(source_weights(checkpoint))
    return build_parts(
        tower_state,
        projector_state,
        vision_config(source, checkpoint),
        projector_config(source, checkpoint),
        dtype,
    )


def bundle_dir(checkpoint: Checkpoint = LARGE_4) -> Path:
    return checkpoint.bundle_dir()


def load_bundle_parts(
    bundle: Path, dtype: torch.dtype, checkpoint: Checkpoint = LARGE_4
) -> tuple[PixtralVisionModel, Mistral3MultiModalProjector]:
    check_provenance(bundle, checkpoint.repo, checkpoint.revision)
    tower_config = PixtralLarge4VisionConfig.from_pretrained(
        bundle, local_files_only=True
    )
    mm_config = Mistral3Config(
        **json.loads((bundle / "projector_config.json").read_text())
    )
    return build_parts(
        load_file(bundle / "model.safetensors"),
        load_file(bundle / "projector.safetensors"),
        tower_config,
        mm_config,
        dtype,
    )


def load_bundle_projector(
    bundle: Path, dtype: torch.dtype
) -> Mistral3MultiModalProjector:
    projector = Mistral3MultiModalProjector(
        Mistral3Config(**json.loads((bundle / "projector_config.json").read_text()))
    )
    projector.load_state_dict(load_file(bundle / "projector.safetensors"), strict=True)
    return projector.to(dtype).eval()


def load_parts(
    dtype: torch.dtype,
    checkpoint: Checkpoint = LARGE_4,
) -> tuple[PixtralVisionModel, Mistral3MultiModalProjector]:
    bundle = checkpoint.bundle_dir()
    if (bundle / "model.safetensors").is_file():
        log_loaded(checkpoint.model_id, str(bundle))
        return load_bundle_parts(bundle, dtype, checkpoint)
    if checkpoint is LARGE_4:
        log_loaded(
            checkpoint.model_id,
            f"parent checkpoint {checkpoint.repo}@{checkpoint.revision}",
        )
        return load_source_parts(dtype, checkpoint)
    return load_bundle_parts(checkpoint.open(), dtype, checkpoint)


def projector_settings(source: dict) -> dict:
    """The Mistral3Config fields Mistral3MultiModalProjector reads."""
    text = source["text_config"]
    return {
        "vision_config": projector_config(source).vision_config.to_dict(),
        "text_config": {
            "model_type": "mistral",
            "hidden_size": text["hidden_size"],
            "rms_norm_eps": text["rms_norm_eps"],
        },
        "spatial_merge_size": source["spatial_merge_size"],
        "projector_hidden_act": source["projector_hidden_act"],
        "multimodal_projector_bias": source["multimodal_projector_bias"],
        "vision_feature_layer": source["vision_feature_layer"],
    }


def export_manifest(
    native: dict[str, torch.Tensor],
    shards: list[str],
    checkpoint: Checkpoint = LARGE_4,
) -> dict:
    renamed = {name: remap_key(name) for name in sorted(native)}
    return {
        "source_repo": checkpoint.repo,
        "source_revision": checkpoint.revision,
        "source_index": SOURCE_INDEX,
        "source_shards": list(shards),
        "tensors": len(native),
        "tower_tensors": sum(name.startswith(TOWER_PREFIX) for name in native),
        "projector_tensors": sum(not name.startswith(TOWER_PREFIX) for name in native),
        "bytes": sum(t.nbytes for t in native.values()),
        "dtype": "bfloat16",
        "rope_permutation": {
            "tensors": sorted(
                name for name, target in renamed.items() if is_rotary(target)
            ),
            "description": "per head, rows (2i, 2i + 1) move to (i, i + head_dim / 2); "
            "w.view(16, 64, 2, 2048).transpose(1, 2).reshape(2048, 2048)",
        },
        "renamed": renamed,
    }


def export(out: Path, checkpoint: Checkpoint = LARGE_4) -> None:
    """Rename to HF Pixtral and Mistral3 names, permuting ``wq`` and ``wk`` rows; values are never cast."""
    native = source_weights(checkpoint)
    shards = sorted(set(source_index(checkpoint).values()))
    source = source_config(checkpoint)
    tower_state, projector_state = convert(native)
    if any(
        t.dtype != torch.bfloat16
        for t in [*tower_state.values(), *projector_state.values()]
    ):
        raise ValueError("expected BF16 tensors")
    out.mkdir(parents=True, exist_ok=True)
    config = vision_config(source, checkpoint)
    config.architectures = ["PixtralLarge4VisionModel"]
    config.dtype = "bfloat16"
    config.auto_map = {
        "AutoConfig": "modeling_pixtral_large4.PixtralLarge4VisionConfig",
        "AutoModel": "modeling_pixtral_large4.PixtralLarge4VisionModel",
    }
    config.save_pretrained(out)
    write_bundle(
        out,
        weights={
            "model.safetensors": {k: v.contiguous() for k, v in tower_state.items()},
            "projector.safetensors": {
                k: v.contiguous() for k, v in projector_state.items()
            },
        },
        configs={"projector_config.json": projector_settings(source)},
        preprocessor=source_json("processor_config.json", LARGE_4)["image_processor"],
        license=Path(
            hf_hub_download(
                checkpoint.repo, checkpoint.license_file, revision=checkpoint.revision
            )
        ),
        files={
            "modeling_pixtral_large4.py": MODELING_SOURCE,
            "LICENSE-CODE": ROOT / "LICENSE",
        },
    )
    copy_assets(checkpoint.release_dir, out)
    base = export_manifest(native, shards, checkpoint)
    write_manifest(
        out,
        base["source_repo"],
        base["source_revision"],
        base["source_shards"],
        extra=base,
    )


# Square crop with bicubic resize, then CLIP normalization. No padding is needed.
Preprocess = partial(
    ImagePreprocess, mean=IMAGE_MEAN, std=IMAGE_STD, rgb=True, multiple=ALIGN
)


def collate(samples: list[torch.Tensor]) -> Inputs:
    if not samples or any(sample.shape != samples[0].shape for sample in samples):
        raise ValueError("Mistral Large 4 batches require equal square images")
    return stack_pixels(samples)


def tower_forward(
    tower: PixtralVisionModel,
    pixel_values: torch.Tensor,
    capture: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """The release's own forward (vtb/models/pixtral_large4.py), in the parent's numeric order."""
    return encode(tower, pixel_values, capture)


def projector_stages(
    projector: Mistral3MultiModalProjector, tokens: torch.Tensor, side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (merged, projected) for a (batch, side * side, width) raster Tower output."""
    rows, _, width = tokens.shape
    pixels = side * PATCH_SIZE
    flat = projector.norm(tokens.reshape(-1, width))
    merged = projector.patch_merger(flat, [(pixels, pixels)] * rows)
    projected = projector.linear_2(projector.act(projector.linear_1(merged)))
    return merged.view(rows, -1, merged.shape[-1]), projected.view(
        rows, -1, projected.shape[-1]
    )


class MistralLarge4Adapter:
    checkpoint = LARGE_4
    model_id = LARGE_4.model_id
    default_resolution = 448
    stages = ("tower", "merged", "projected")
    collate = staticmethod(collate)

    def __init__(
        self,
        resolution: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | None = None,
    ):
        self.resolution = self.default_resolution if resolution is None else resolution
        self.device = default_device() if device is None else device
        self.dtype = dtype
        Preprocess(self.resolution)  # Reject unsupported grids before loading weights.
        tower, projector = load_parts(dtype, self.checkpoint)
        self.model = tower.to(self.device)
        self.projector = projector.to(self.device)
        self.num_layers = self.model.config.num_hidden_layers

    def preprocess(self) -> ImagePreprocess:
        return Preprocess(self.resolution)

    def depth_points(self, n: int = 8) -> list[int]:
        return depth_points(self.num_layers, n)

    @torch.inference_mode()
    def extract(self, inputs: Inputs, image_ids: list[str]) -> Iterator[FeatureBatch]:
        pixels = inputs["pixel_values"].to(self.device, self.dtype)
        if len(pixels) != len(image_ids):
            raise ValueError("pixel/image ID count differs")
        points = self.depth_points()
        final, captured = tower_forward(self.model, pixels, tuple(points))
        for layer in points:
            yield make_batch(self, captured[layer], image_ids, "tower", layer)
        merged, projected = projector_stages(
            self.projector, final, pixels.shape[-1] // PATCH_SIZE
        )
        yield make_batch(self, merged, image_ids, "merged", self.num_layers)
        yield make_batch(self, projected, image_ids, "projected", self.num_layers)


class NemoChonkNanoAdapter(MistralLarge4Adapter):
    checkpoint = NANO_5
    model_id = NANO_5.model_id
