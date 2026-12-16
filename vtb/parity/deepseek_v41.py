"""DeepSeek V4.1: the published ViT and Aligner against the pinned parent's tensors and modules rebuilt from them."""

import torch
from safetensors.torch import load_file

from vtb.adapters.deepseek_v41 import (
    ALIGNER_PREFIX,
    MODEL_ID,
    PROJECTOR_TENSORS,
    SOURCE_REPO,
    SOURCE_REVISION,
    TOWER_PREFIX,
    TOWER_TENSORS,
    DeepSeekV41Adapter,
    load_source_parts,
    source_tensors,
)
from vtb.parity import bit_exact, release_against_source, weights_match
from vtb.provenance import open_release


def validate(device: str = "cpu", dtype: torch.dtype = torch.float32) -> dict:
    release = open_release(MODEL_ID, SOURCE_REPO, SOURCE_REVISION)
    report = {
        "weights": {
            part: weights_match(
                load_file(release / filename),
                source_tensors(prefix),
                count,
                extra_ok=True,
            )
            for part, filename, prefix, count in (
                ("tower", "model.safetensors", TOWER_PREFIX, TOWER_TENSORS),
                (
                    "projector",
                    "projector.safetensors",
                    ALIGNER_PREFIX,
                    PROJECTOR_TENSORS,
                ),
            )
        }
    }
    tower, aligner = load_source_parts(dtype)
    report["forward"] = release_against_source(
        DeepSeekV41Adapter(device=device, dtype=dtype),
        {"model": tower, "aligner": aligner},
    )
    return {**report, "passed": bit_exact(report)}
