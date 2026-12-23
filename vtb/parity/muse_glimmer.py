"""Muse Glimmer: the published Tower and Projector against the pinned parent's tensors and modules rebuilt from them, plus vLLM's pinned use_ij_pos_encoding reference."""

from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from vtb.adapters.muse_glimmer import (
    ADAPTER_PREFIX,
    MODEL_ID,
    PROJECTION_PREFIX,
    PROJECTOR_TENSORS,
    SHARDS,
    SOURCE_REPO,
    SOURCE_REVISION,
    TOWER_PREFIX,
    TOWER_TENSORS,
    MuseGlimmerAdapter,
    load_source_parts,
)
from vtb.parity import (
    bit_exact,
    compare,
    compile_nodes,
    pinned_sources,
    release_against_source,
    weights_match,
)
from vtb.provenance import open_release
from vtb.shards import load_prefixed

VLLM_REPO = "vllm-project/vllm"
VLLM_COMMIT = "36a0cca3139b5ab33bef39d98b18383c33d7a58c"
VLLM_SOURCES = {
    "vllm/model_executor/models/muse_glimmer.py": (
        "c34c2ba0b44c83d5ae13054b2b475a511894e5cf10a4ad6e85924fcec402fa38"
    )
}
POS_ENCODING_GRIDS = ((32, 32), (16, 24), (24, 16))
POS_ENCODING_TOLERANCE = {torch.float32: 1e-4, torch.bfloat16: 2e-2}


def pos_encoding_against_vllm(model: torch.nn.Module, dtype: torch.dtype) -> dict:
    root = pinned_sources(VLLM_REPO, VLLM_COMMIT, VLLM_SOURCES)
    namespace = {"np": np}
    compile_nodes(
        root / "vllm/model_executor/models/muse_glimmer.py",
        {"_get_pos_emb_layout"},
        namespace,
        within="MuseGlimmerVisionEncoder",
    )
    config = model.config
    stub = SimpleNamespace(
        pos_emb_height=config.pos_emb_height,
        pos_emb_width=config.pos_emb_width,
        use_ij_pos_encoding=bool(getattr(config, "use_ij_pos_encoding", False)),
    )
    patch_dim = config.patch_temporal * 3 * config.patch_size**2
    table = model.patch_embedder.position_embedding_table.weight.detach().float().cpu()
    device = next(model.parameters()).device
    results = {}
    with torch.inference_mode():
        for h, w in POS_ENCODING_GRIDS:
            indices, weights = namespace["_get_pos_emb_layout"](stub, h, w)
            expected = (
                (
                    table[torch.from_numpy(indices)]
                    * torch.from_numpy(weights)[..., None]
                )
                .sum(0)
                .to(dtype)
            )
            zeros = torch.zeros(h * w, patch_dim, device=device, dtype=dtype)
            grid_thw = torch.tensor([[1, h, w]], device=device, dtype=torch.long)
            actual = model.patch_embedder(zeros, grid_thw)
            results[f"{h}x{w}"] = compare(actual, expected)
    return results


def validate(device: str = "cpu", dtype: torch.dtype = torch.float32) -> dict:
    release = open_release(MODEL_ID, SOURCE_REPO, SOURCE_REVISION)

    def parent(prefix):
        return load_prefixed(SOURCE_REPO, SHARDS, prefix, revision=SOURCE_REVISION)

    projector = {
        f"{module}.{name}": tensor
        for module, prefix in (
            ("adapter", ADAPTER_PREFIX),
            ("projection", PROJECTION_PREFIX),
        )
        for name, tensor in parent(prefix).items()
    }
    report = {
        "weights": {
            "tower": weights_match(
                load_file(release / "model.safetensors"),
                parent(TOWER_PREFIX),
                TOWER_TENSORS,
            ),
            "projector": weights_match(
                load_file(release / "projector.safetensors"),
                projector,
                PROJECTOR_TENSORS,
            ),
        }
    }
    adapter = MuseGlimmerAdapter(device=device, dtype=dtype)
    use_ij = bool(getattr(adapter.model.config, "use_ij_pos_encoding", False))
    pos_encoding = pos_encoding_against_vllm(adapter.model, dtype)
    tower, projector = load_source_parts(dtype)
    report["forward"] = release_against_source(
        adapter,
        {"model": tower, "projector": projector},
    )
    report["pos_encoding"] = {"use_ij_pos_encoding": use_ij, "grids": pos_encoding}
    tol = POS_ENCODING_TOLERANCE[dtype]
    pos_ok = use_ij and all(
        cell["finite"] and cell["max_abs"] <= tol for cell in pos_encoding.values()
    )
    return {**report, "passed": bit_exact(report) and pos_ok}
