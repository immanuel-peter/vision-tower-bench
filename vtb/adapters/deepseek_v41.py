import json
from collections.abc import Iterator
from functools import partial
from math import isqrt
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from vtb.adapters.base import Inputs
from vtb.adapters.common import (
    HALF,
    PatchPreprocess,
    capture_outputs,
    default_device,
    depth_points,
    make_batch,
)
from vtb.bundle import expect_tensors, write_bundle
from vtb.bundle_manifest import write_manifest
from vtb.feature_batch import FeatureBatch
from vtb.models.deepseek_v41 import ARGS, PATCH_SIZE, Aligner, ViT
from vtb.provenance import open_release
from vtb.shards import load_prefixed

MODEL_ID = "immanuelpeter/DeepSeek-ViT"

SOURCE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
SOURCE_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
SOURCE_INDEX = "model.safetensors.index.json"
TOWER_PREFIX = "vision."
ALIGNER_PREFIX = "aligner."
TOWER_TENSORS = 259
PROJECTOR_TENSORS = 4

Preprocess = partial(
    PatchPreprocess, mean=HALF, std=HALF, patch_size=PATCH_SIZE, flatten=False
)


def collate(samples: list[torch.Tensor]) -> Inputs:
    side = isqrt(samples[0].shape[0])
    return {"patches": torch.stack(samples), "grid": torch.tensor([side, side])}


def source_shards(prefix: str) -> list[str]:
    index = Path(hf_hub_download(SOURCE_REPO, SOURCE_INDEX, revision=SOURCE_REVISION))
    weight_map = json.loads(index.read_text())["weight_map"]
    return sorted(
        {shard for name, shard in weight_map.items() if name.startswith(prefix)}
    )


def source_tensors(prefix: str) -> dict[str, torch.Tensor]:
    return load_prefixed(
        SOURCE_REPO, source_shards(prefix), prefix, revision=SOURCE_REVISION
    )


def load_source_parts(dtype: torch.dtype = torch.bfloat16) -> tuple[ViT, Aligner]:
    tower = ViT()
    tower.load_state_dict(
        {
            name: tensor.to(dtype)
            for name, tensor in source_tensors(TOWER_PREFIX).items()
        }
    )
    aligner = Aligner()
    aligner.load_state_dict(
        {
            name: tensor.to(dtype)
            for name, tensor in source_tensors(ALIGNER_PREFIX).items()
        }
    )
    return tower.to(dtype).eval(), aligner.to(dtype).eval()


def export(out: Path) -> None:
    expect_tensors(source_tensors(TOWER_PREFIX), TOWER_TENSORS, "Tower")
    expect_tensors(source_tensors(ALIGNER_PREFIX), PROJECTOR_TENSORS, "Aligner")

    tower, aligner = load_source_parts()
    write_bundle(
        out,
        weights={
            "model.safetensors": tower.state_dict(),
            "projector.safetensors": aligner.state_dict(),
        },
        configs={
            "config.json": {
                "architectures": ["DeepSeekV41ViT"],
                "vision_n_layers": 32,
                "vision_dim": 1024,
                "vision_patch_size": 14,
                "vision_downsample_ratio": 3,
                "aligner_dim": 5120,
            }
        },
        license=Path(hf_hub_download(SOURCE_REPO, "LICENSE", revision=SOURCE_REVISION)),
    )
    write_manifest(
        out,
        SOURCE_REPO,
        SOURCE_REVISION,
        source_shards(TOWER_PREFIX) + source_shards(ALIGNER_PREFIX),
    )


def load_parts(dtype: torch.dtype) -> tuple[ViT, Aligner]:
    bundle = open_release(MODEL_ID, SOURCE_REPO, SOURCE_REVISION)
    tower = ViT()
    tower.load_state_dict(
        {
            name: tensor.to(dtype)
            for name, tensor in load_file(bundle / "model.safetensors").items()
        }
    )
    aligner = Aligner()
    aligner.load_state_dict(
        {
            name: tensor.to(dtype)
            for name, tensor in load_file(bundle / "projector.safetensors").items()
        }
    )
    return tower.to(dtype).eval(), aligner.to(dtype).eval()


class DeepSeekV41Adapter:
    model_id = MODEL_ID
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
        tower, aligner = load_parts(dtype)
        self.model = tower.to(self.device)
        self.aligner = aligner.to(self.device)
        self.num_layers = len(self.model.blocks)

    def preprocess(self) -> PatchPreprocess:
        return Preprocess(self.resolution)

    def depth_points(self, n: int = 8) -> list[int]:
        return depth_points(self.num_layers, n)

    @torch.inference_mode()
    def extract(self, inputs: Inputs, image_ids: list[str]) -> Iterator[FeatureBatch]:
        points = self.depth_points()
        n_h, n_w = int(inputs["grid"][0]), int(inputs["grid"][1])
        rows = len(image_ids)
        width = ARGS.vision_dim
        towers: dict[int, list[torch.Tensor]] = {layer: [] for layer in points}
        merged: list[torch.Tensor] = []
        projected: list[torch.Tensor] = []
        targets = {layer: self.model.blocks[layer - 1] for layer in points}

        for patches in inputs["patches"]:
            with capture_outputs(targets) as captured:
                tokens = self.model(patches.to(self.device, self.dtype), n_h, n_w)
            for layer in points:
                towers[layer].append(captured[layer])
            merged.append(self.aligner.unfold(tokens, n_h, n_w))
            projected.append(self.aligner(tokens, n_h, n_w))

        for layer in points:
            yield make_batch(
                self,
                torch.stack(towers[layer]).view(rows, -1, width),
                image_ids,
                "tower",
                layer,
            )
        yield make_batch(
            self, torch.stack(merged), image_ids, "merged", self.num_layers
        )
        yield make_batch(
            self, torch.stack(projected), image_ids, "projected", self.num_layers
        )
