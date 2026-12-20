"""These tests download about 10 GB of weights across the roster. Set
VTB_SKIP_WEIGHTS=1 to skip them and keep the rest of the suite fast.
"""

import os

import pytest
import torch
from PIL import Image

from vtb.adapters.base import TowerAdapter
from vtb.adapters.deepseek_v41 import DeepSeekV41Adapter
from vtb.adapters.dinov2 import DINOv2Adapter
from vtb.adapters.dinov3 import DINOv3Adapter
from vtb.adapters.gemma4 import Gemma4Adapter
from vtb.adapters.glm5 import GLM5Adapter
from vtb.adapters.hy4 import Hy4Adapter, Hy4FlashAdapter
from vtb.adapters.kimi_k26 import KimiK26Adapter
from vtb.adapters.mimo26 import MiMo26FlashAdapter, MiMo26ProAdapter
from vtb.adapters.minimax_m3 import MiniMaxM3Adapter, MiniMaxM31FlashAdapter
from vtb.adapters.mistral_large4 import MistralLarge4Adapter, NemoChonkNanoAdapter
from vtb.adapters.moonvit_v2 import KimiK31ProAdapter, MoonViTV2Adapter
from vtb.adapters.muse_glimmer import MuseGlimmerAdapter
from vtb.adapters.nemotron35 import Nemotron35BoltAdapter, Nemotron35SuperAdapter
from vtb.adapters.nemotron_omni import NemotronOmniAdapter
from vtb.adapters.pe import Inkling2MiniAdapter, Inkling2SmallAdapter, PELangLAdapter
from vtb.adapters.qwen3_5 import (
    Qwen3_5Adapter,
    Qwen4_35B_A3BAdapter,
    Qwen38FlashNextAdapter,
)
from vtb.adapters.siglip2 import SigLIP2Adapter
from vtb.extract import ADAPTERS
from vtb.roster import ROSTER

# Tower grid side, merged grid side, and the widths each Stage should produce
# at each adapter's default_resolution.
EXPECTED = {
    DINOv2Adapter: (32, None, 1024, None, None),
    DINOv3Adapter: (32, None, 1024, None, None),
    SigLIP2Adapter: (32, None, 1152, None, None),
    MoonViTV2Adapter: (32, 16, 1024, 4096, 7168),
    KimiK31ProAdapter: (32, 16, 1024, 4096, 7168),
    KimiK26Adapter: (32, 16, 1152, 4608, 7168),
    Qwen3_5Adapter: (28, 14, 1152, 4608, 5120),
    Qwen38FlashNextAdapter: (28, 14, 1152, 4608, 2560),
    Qwen4_35B_A3BAdapter: (28, 14, 1152, 4608, 2048),
    MuseGlimmerAdapter: (32, 16, 1536, 6144, 6656),
    Gemma4Adapter: (30, 10, 1152, 1152, 5376),
    GLM5Adapter: (32, 16, 1024, 4096, 4096),
    MiniMaxM3Adapter: (32, 16, 1280, 5120, 6144),
    MiniMaxM31FlashAdapter: (32, 16, 1280, 5120, 6144),
    NemotronOmniAdapter: (28, 14, 1280, 5120, 2688),
    DeepSeekV41Adapter: (32, 11, 1024, 9216, 5120),
    Nemotron35SuperAdapter: (28, 14, 1280, 5120, 4096),
    Nemotron35BoltAdapter: (None, 14, None, 5120, 4096),
    MiMo26ProAdapter: (28, 14, 1280, 5120, 6144),
    MiMo26FlashAdapter: (28, 14, 1280, 5120, 4096),
    MistralLarge4Adapter: (32, 16, 2048, 2048, 6144),
    NemoChonkNanoAdapter: (32, 16, 2048, 2048, 3072),
    PELangLAdapter: (32, None, 1024, None, None),
    Inkling2SmallAdapter: (32, 16, 1024, 4096, 4608),
    Inkling2MiniAdapter: (32, 16, 1024, 4096, 2304),
    Hy4FlashAdapter: (32, 16, 1152, 4608, 3072),
    Hy4Adapter: (32, 16, 1536, 6144, 6144),
}

needs_weights = pytest.mark.skipif(
    os.environ.get("VTB_SKIP_WEIGHTS") == "1", reason="VTB_SKIP_WEIGHTS=1"
)


@pytest.fixture(scope="module")
def image():
    return Image.new("RGB", (600, 480), "gray")


def test_every_roster_adapter_is_registered_for_extraction():
    assert set(ADAPTERS.values()) == set(EXPECTED)
    for tower in ROSTER:
        tower_side, merged_side, tower_w, merged_w, projected_w = EXPECTED[
            tower.adapter()
        ]
        declared = set(tower.stages())
        assert ("tower" in declared) == (tower_side is not None and tower_w is not None)
        assert ("merged" in declared) == (
            merged_side is not None and merged_w is not None
        )
        assert ("projected" in declared) == (
            merged_side is not None and projected_w is not None
        )


@needs_weights
@pytest.mark.parametrize("adapter_class", EXPECTED, ids=lambda c: c.__name__)
def test_adapter_yields_every_stage_at_the_expected_shape(adapter_class, image):
    tower_side, merged_side, tower_width, merged_width, projected_width = EXPECTED[
        adapter_class
    ]
    adapter = adapter_class(device="cpu", dtype=torch.float32)
    assert isinstance(adapter, TowerAdapter)
    batch = adapter.collate([adapter.preprocess()(image)])
    assert isinstance(batch, dict)
    yielded = list(adapter.extract(batch, ["one"]))

    assert {b.stage for b in yielded} == set(adapter.stages)
    towers = [b for b in yielded if b.stage == "tower"]
    if tower_width is None:
        assert not towers
    else:
        assert [b.layer_index for b in towers] == adapter.depth_points()
        assert towers[-1].relative_depth == 1.0

    for batch_out in towers:
        assert tuple(batch_out.tokens.shape) == (1, tower_side**2, tower_width)

    for stage, side, width in (
        ("merged", merged_side, merged_width),
        ("projected", merged_side, projected_width),
    ):
        if width is None:
            assert stage not in adapter.stages
            continue
        only = [b for b in yielded if b.stage == stage]
        assert len(only) == 1
        assert tuple(only[0].tokens.shape) == (1, side**2, width)


# Projectors group 2x2 grid squares, then flatten by position or channel.
MERGE_LAYOUT = {
    MoonViTV2Adapter: "position",
    KimiK26Adapter: "position",
    Qwen3_5Adapter: "position",
    MuseGlimmerAdapter: "channel",
}


@needs_weights
@pytest.mark.parametrize("adapter_class", MERGE_LAYOUT, ids=lambda c: c.__name__)
def test_merging_only_regroups_tower_tokens(adapter_class, image):
    adapter = adapter_class(device="cpu", dtype=torch.bfloat16)
    batch = adapter.collate([adapter.preprocess()(image)])
    yielded = {(b.stage, b.layer_index): b for b in adapter.extract(batch, ["one"])}

    tower = yielded[("tower", adapter.num_layers)].tokens
    merged = yielded[("merged", adapter.num_layers)].tokens
    rows, count, width = tower.shape
    side = int(count**0.5)
    blocks = tower.view(rows, side // 2, 2, side // 2, 2, width)
    blocks = blocks.permute(0, 1, 3, 2, 4, 5).reshape(rows, -1, 4, width)
    if MERGE_LAYOUT[adapter_class] == "channel":
        blocks = blocks.permute(0, 1, 3, 2)

    assert torch.equal(blocks.reshape(merged.shape), merged)
    assert not torch.equal(tower.reshape(merged.shape), merged)
