#!/usr/bin/env python3
"""Render the blog figures from the result JSON in results/. No GPU, no feature cache."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from vtb.roster import ROSTER, SLUGS

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = {
    "recognition": "recognition/{model}_probe_{readout}_{arm}.json",
    "geometry_layer_sweep": "geometry/{model}_geometry_depth_matched.json",
    "geometry_stage_levels": {
        "dinov2": "geometry/deterministic/dinov2_geometry_depth_matched.json",
        "siglip2": "geometry/deterministic/siglip2_geometry_depth_matched.json",
        "muse_glimmer": "geometry/muse_glimmer_geometry_depth_matched.json",
        "glm5": "geometry/glm5_geometry_depth_matched.json",
        "nemotron_omni": "geometry/nemotron_omni_geometry_depth_matched.json",
        "kimi_k26": "geometry/deterministic/kimi_k26_geometry_depth_matched.json",
        "qwen3_5": "geometry/deterministic/qwen3_5_geometry_depth_matched.json",
        "deepseek_v41": "geometry/deepseek_v41_geometry_depth_matched.json",
        "gemma4": "geometry/gemma4_geometry_depth_matched.json",
        "moonvit_v2": "geometry/deterministic/moonvit_v2_geometry_depth_matched.json",
        "minimax_m3": "diagnostics/minimax-m31-flash/m3-image-isolation/geometry/minimax_m3_geometry_depth_matched.json",
        "nemotron35_super": "geometry/nemotron35_super_geometry_depth_matched.json",
        "nemotron35_bolt": "geometry/nemotron35_bolt_geometry_depth_matched.json",
        "mimo26_pro": "geometry/mimo26_pro_geometry_depth_matched.json",
        "mimo26_flash": "geometry/mimo26_flash_geometry_depth_matched.json",
        "qwen38_flash_next": "geometry/qwen38_flash_next_geometry_depth_matched.json",
        "minimax_m31_flash": "geometry/minimax_m31_flash_geometry_depth_matched.json",
        "mistral_large4": "geometry/mistral_large4_geometry_depth_matched.json",
        "nemochonk_nano": "geometry/nemochonk_nano_geometry_depth_matched.json",
        "kimi_k31_pro": "geometry/kimi_k31_pro_geometry_depth_matched.json",
        "inkling2_small": "geometry/inkling2_small_geometry_depth_matched.json",
        "inkling2_mini": "geometry/inkling2_mini_geometry_depth_matched.json",
        "hy4_flash": "geometry/hy4_flash_geometry_depth_matched.json",
        "hy4": "geometry/hy4_geometry_depth_matched.json",
        "qwen4_35b_a3b": "geometry/qwen4_35b_a3b_geometry_depth_matched.json",
    },
    "label_budget": "diagnostics/mimo26-tower-outlier-channel/label_budget_standardized.json",
    "label_budget_additional": [
        "diagnostics/minimax-m31-flash/label_budget_standardized.json",
    ],
    "label_budget_overrides": {
        "minimax_m3": "diagnostics/minimax-m31-flash/m3-image-isolation/label_budget_standardized.json",
    },
    "label_budget_dir": "diagnostics/standardized-label-budget",
    "model_overrides": {
        "minimax_m3": {
            "recognition": "diagnostics/minimax-m31-flash/m3-image-isolation/recognition/{model}_probe_{readout}_{arm}.json",
            "geometry_layer_sweep": "diagnostics/minimax-m31-flash/m3-image-isolation/geometry/{model}_geometry_depth_matched.json",
            "geometry": "diagnostics/minimax-m31-flash/m3-image-isolation/geometry/{model}_geometry_{task}_{arm}.json",
            "correspondence": "diagnostics/minimax-m31-flash/m3-image-isolation/correspondence/{model}_correspondence_{dataset}.json",
            "perturbation": "diagnostics/minimax-m31-flash/m3-image-isolation/perturbation/{model}_perturbation.json",
            "projector_intervals": "diagnostics/minimax-m31-flash/m3-image-isolation/bootstrap/*-projected-vs-tower.json",
        },
    },
    "semantic_checkpoint_comparisons": [
        "bootstrap/007-recognition-kimi_k31_pro-minus-moonvit_v2-tower-L27.json",
        "bootstrap/008-recognition-kimi_k31_pro-minus-moonvit_v2-merged-L27.json",
        "bootstrap/009-recognition-kimi_k31_pro-minus-moonvit_v2-projected-L27.json",
    ],
}
TOWERS: tuple[str, ...] = SLUGS
PROJECTORS: tuple[str, ...] = tuple(
    model
    for model in TOWERS
    if model not in ("dinov2", "siglip2", "dinov3", "pe_lang_l")
)
# Bolt is released without its Tower Stage, so it appears only where merged or projected cells count.
NO_TOWER_STAGE = frozenset({"nemotron35_bolt"})
TOWER_STAGE: tuple[str, ...] = tuple(
    model for model in TOWERS if model not in NO_TOWER_STAGE
)
OUTLIER_CHANNEL = frozenset(
    {"mimo26_pro", "mimo26_flash", "mistral_large4", "nemochonk_nano"}
)
OUTLIER_NOTE = "\u2020 outlier channels dominate the final Tower layer"
PALETTE: tuple[str, ...] = tuple(tower.colour for tower in ROSTER)
COLOUR: dict[str, str] = dict(zip(TOWERS, PALETTE, strict=True))

DISPLAY: dict[str, str] = {tower.slug: tower.display for tower in ROSTER}


def flagged(model: str) -> str:
    return DISPLAY[model] + ("\u2020" if model in OUTLIER_CHANNEL else "")


def tower_name(label: str) -> str:
    matches = [
        tower for tower in TOWERS if label == tower or label.startswith(tower + "_")
    ]
    if not matches:
        raise ValueError(f"cannot map {label!r} to a Tower")
    return max(matches, key=len)


def measurement_path(kind: str, model: str, **fields) -> Path:
    defaults = {
        "recognition": SOURCES["recognition"],
        "geometry_layer_sweep": SOURCES["geometry_layer_sweep"],
        "geometry": "geometry/{model}_geometry_{task}_{arm}.json",
        "correspondence": "correspondence/{model}_correspondence_{dataset}.json",
        "perturbation": "perturbation/{model}_perturbation.json",
    }
    template = (
        SOURCES.get("model_overrides", {}).get(model, {}).get(kind, defaults[kind])
    )
    return RESULTS / template.format(model=model, **fields)


# Panel order and axis label for every Projector comparison, keyed by the slug that sits
# between "geometry-"/"correspondence-" and the model name in results/bootstrap.
PANELS = {
    "depth-matched": "DIODE depth\nmatched",
    "depth-raw": "DIODE depth\nraw",
    "normal-matched": "DIODE normals\nmatched",
    "normal-raw": "DIODE normals\nraw",
    "depth-kitti-matched": "KITTI depth\nmatched",
    "navi": "NAVI",
    "scannet": "ScanNet",
    "spair": "SPair",
}


def projector_intervals() -> dict[str, list[tuple[str, float, float, float]]]:
    panels = defaultdict(list)
    overrides = SOURCES.get("model_overrides", {})
    paths = [
        path
        for axis in ("geometry", "correspondence")
        for path in RESULTS.glob(f"bootstrap/{axis}-*-projected-vs-tower.json")
    ]
    for settings in overrides.values():
        if "projector_intervals" in settings:
            paths.extend(RESULTS.glob(settings["projector_intervals"]))
    for path in sorted(set(paths)):
        stem = path.stem.removesuffix("-projected-vs-tower")
        rest = stem.split("-", 1)[1]
        matches = [tower for tower in PROJECTORS if rest.endswith(f"-{tower}")]
        if not matches:
            raise ValueError(f"cannot map {path} to a Projector")
        model = max(matches, key=len)
        if (
            "projector_intervals" in overrides.get(model, {})
            and path.parent == RESULTS / "bootstrap"
        ):
            continue
        slug = rest.removesuffix(f"-{model}").rstrip("-")
        advantage = json.loads(path.read_text())["first_advantage"]
        panels[slug].append(
            (model, advantage["point_estimate"], advantage["lower"], advantage["upper"])
        )
    return panels


def projector_matrix(out: Path) -> None:
    panels = projector_intervals()
    rows = [model for model in PROJECTORS if model not in NO_TOWER_STAGE]
    keys = [k for k in PANELS if k in panels]
    by_panel = {key: {row[0]: row[1:] for row in panels[key]} for key in keys}
    missing = [
        (key, model) for key in keys for model in rows if model not in by_panel[key]
    ]
    if missing:
        raise ValueError(f"missing Projector intervals: {missing}")

    states = np.zeros((len(rows), len(keys)), dtype=int)
    points = np.zeros_like(states, dtype=float)
    for x, key in enumerate(keys):
        for y, model in enumerate(rows):
            point, low, high = by_panel[key][model]
            points[y, x] = point
            states[y, x] = 1 if low > 0 else -1 if high < 0 else 0

    figure, axis = plt.subplots(figsize=(10.8, 6.8))
    axis.imshow(
        states,
        aspect="auto",
        vmin=-1,
        vmax=1,
        cmap=ListedColormap(("#f3ddd6", "#e6e8eb", "#dcebe4")),
    )
    for y, _model in enumerate(rows):
        for x, key in enumerate(keys):
            suffix = "°" if "normal" in key else ""
            precision = 2 if suffix else 3
            axis.text(
                x,
                y,
                f"{points[y, x]:+.{precision}f}{suffix}",
                ha="center",
                va="center",
                fontsize=7.5,
            )

    axis.set_xticks(range(len(keys)), [PANELS[key] for key in keys], fontsize=8)
    axis.set_yticks(range(len(rows)), [flagged(model) for model in rows], fontsize=8)
    axis.tick_params(length=0)
    axis.set_title(
        "Projector effect relative to the final Tower layer\n"
        "95% paired bootstrap intervals; positive values favor the Projector",
        fontsize=10,
    )
    axis.legend(
        handles=(
            Patch(facecolor="#dcebe4", label="Projector favored"),
            Patch(facecolor="#e6e8eb", label="Unresolved"),
            Patch(facecolor="#f3ddd6", label="Tower favored"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        frameon=False,
        fontsize=8,
        title=OUTLIER_NOTE,
        title_fontsize=7,
    )
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def occlusion_conditions(cell: dict) -> list[dict]:
    return [
        condition
        for condition in cell["conditions"]
        if condition["factor"] in ("identity", "occlusion")
    ]


def label_budget_series() -> dict[str, dict[float, float]]:
    runs = json.loads((RESULTS / SOURCES["label_budget"]).read_text())["runs"]
    for source in SOURCES.get("label_budget_additional", []):
        additional = json.loads((RESULTS / source).read_text())["runs"]
        overlap = runs.keys() & additional.keys()
        if overlap:
            raise ValueError(
                f"duplicate standardized label-budget runs: {sorted(overlap)}"
            )
        runs.update(additional)
    for model, source in SOURCES.get("label_budget_overrides", {}).items():
        additional = json.loads((RESULTS / source).read_text())["runs"]
        if any(not name.startswith(model + "_probe_") for name in additional):
            raise ValueError(f"standardized override contains another model: {source}")
        runs = {
            name: payload
            for name, payload in runs.items()
            if not name.startswith(model + "_probe_")
        }
        runs.update(additional)
    if "label_budget_dir" in SOURCES:
        directory = RESULTS / SOURCES["label_budget_dir"]
        if directory.is_dir():
            for path in sorted(directory.glob("*_probe_*.json")):
                runs[path.stem] = json.loads(path.read_text())
    series = defaultdict(dict)
    for name, payload in runs.items():
        model, cell = name.split("_probe_")
        if cell.startswith("attention_matched_f"):
            series[model][payload["label_fraction"]] = payload["cells"][0][
                "test_accuracy"
            ]
    return series


def label_budget(out: Path) -> None:
    series = label_budget_series()

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    for model in TOWERS:
        points = sorted(series[model].items())
        axis.plot(
            [f for f, _ in points],
            [a for _, a in points],
            marker="o",
            markersize=4,
            color=COLOUR[model],
            label=DISPLAY[model],
        )
    axis.set_xscale("log")
    axis.set_xticks([0.01, 0.05, 0.20, 1.0], ["1%", "5%", "20%", "100%"])
    axis.set_xlabel("labelled fraction of the training split (log scale)")
    axis.set_ylabel("recognition top-1 (attention, matched)")
    axis.set_title("Channels standardized before PCA", fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def relative_depth(out: Path, readout: str = "attention", arm: str = "matched") -> None:
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    for model in TOWER_STAGE:
        path = measurement_path("recognition", model, readout=readout, arm=arm)
        cells = [
            c for c in json.loads(path.read_text())["cells"] if c["stage"] == "tower"
        ]
        cells.sort(key=lambda c: c["relative_depth"])
        axis.plot(
            [c["relative_depth"] for c in cells],
            [c["test_accuracy"] for c in cells],
            marker="o",
            markersize=3,
            color=COLOUR[model],
            label=DISPLAY[model],
        )
    axis.set_xlabel("Relative Depth")
    axis.set_ylabel(f"top-1 accuracy, {readout} readout, {arm}")
    axis.set_title("Recognition across Relative Depth", fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


NO_ROBUSTNESS_CLAIM = OUTLIER_CHANNEL | {"qwen38_flash_next"}
OCCLUSION: tuple[str, ...] = tuple(
    model for model in TOWER_STAGE if model not in NO_ROBUSTNESS_CLAIM
)


def occlusion(out: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    for model in OCCLUSION:
        path = measurement_path("perturbation", model)
        payload = json.loads(path.read_text())
        assert model == tower_name(payload["model"])
        cell = next(c for c in payload["cells"] if c["stage"] == "tower")
        points = sorted((c["value"], c["accuracy"]) for c in occlusion_conditions(cell))
        axis.plot(
            [v for v, _ in points],
            [a for _, a in points],
            marker="o",
            markersize=4,
            color=COLOUR[model],
            label=DISPLAY[model],
        )
    axis.set_xlabel("occluded fraction of the image")
    axis.set_ylabel("top-1 accuracy")
    axis.set_title(
        "Recognition under occlusion\n"
        "MiMo V2.6, Mistral Large 4, NemoChonk Nano and Flash-Next Tower readouts are omitted after clean-readout failures",
        fontsize=10,
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def capability_profile(out: Path) -> None:
    axes_names = [
        "semantic 1%",
        "semantic 100%",
        "NAVI",
        "ScanNet",
        "SPair",
        "occlusion 50%",
    ]
    scores: dict[str, list[float]] = {m: [] for m in TOWER_STAGE}

    budget = label_budget_series()
    for fraction in (0.01, 1.0):
        for model in TOWER_STAGE:
            scores[model].append(budget[model][fraction])

    for dataset, metric in (
        ("navi", "recall_2cm"),
        ("scannet", "recall_10px"),
        ("spair", "pck_0.1"),
    ):
        for model in TOWER_STAGE:
            payload = json.loads(
                measurement_path("correspondence", model, dataset=dataset).read_text()
            )
            tower = next(c for c in payload["cells"] if c["stage"] == "tower")
            scores[model].append(tower[metric])

    for model in TOWER_STAGE:
        if model not in OCCLUSION:
            scores[model].append(np.nan)
            continue
        payload = json.loads(measurement_path("perturbation", model).read_text())
        cell = next(c for c in payload["cells"] if c["stage"] == "tower")
        worst = max(occlusion_conditions(cell), key=lambda c: c["value"])
        scores[model].append(worst["accuracy"])

    ranks: dict[str, list[float]] = {m: [np.nan] * len(axes_names) for m in TOWER_STAGE}
    for column in range(len(axes_names)):
        ranked = [m for m in TOWER_STAGE if not np.isnan(scores[m][column])]
        for position, model in enumerate(
            sorted(ranked, key=lambda m: -scores[m][column]), start=1
        ):
            ranks[model][column] = position

    figure, axis = plt.subplots(figsize=(7.4, 5))
    for model in TOWER_STAGE:
        axis.plot(
            range(len(axes_names)),
            ranks[model],
            marker="o",
            color=COLOUR[model],
            label=DISPLAY[model],
        )
    axis.set_xticks(range(len(axes_names)), axes_names, fontsize=8)
    axis.set_yticks(range(1, len(TOWER_STAGE) + 1))
    axis.invert_yaxis()
    axis.set_ylabel("rank (1 is best)")
    axis.set_title(
        "Capability Profile ranks\n"
        "Semantic axes standardize channels; failed clean readouts have no occlusion rank",
        fontsize=10,
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def peaks(out: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 4.2))

    for model in TOWER_STAGE:
        path = measurement_path("geometry_layer_sweep", model)
        cells = [
            c for c in json.loads(path.read_text())["cells"] if c["stage"] == "tower"
        ]
        cells.sort(key=lambda c: c["relative_depth"])
        depths = [c["relative_depth"] for c in cells]
        scores = [c["d1"] for c in cells]
        axis.plot(
            depths,
            scores,
            marker="o",
            markersize=3,
            color=COLOUR[model],
            label=DISPLAY[model],
        )
        axis.plot(
            [depths[scores.index(max(scores))]],
            [max(scores)],
            "*",
            markersize=15,
            color=COLOUR[model],
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=5,
        )

    axis.set_ylabel("DIODE depth (d1)")
    axis.set_xlabel("Relative Depth")
    axis.axvline(1.0, color="0.45", linewidth=1, linestyle=":")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.legend(
        *axis.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        fontsize=7,
        frameon=False,
    )
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def tower_vs_projector(out: Path) -> None:
    rows = [model for model in PROJECTORS if model not in NO_TOWER_STAGE]
    panels = (
        ("depth", "d1", False, "DIODE depth d1 (higher is better)"),
        ("normal", "mean_deg", True, "DIODE normal error, degrees (lower is better)"),
    )
    levels = {}
    for task, key, lower, _ in panels:
        levels[task] = {}
        for model in rows:
            path = measurement_path("geometry", model, task=task, arm="matched")
            cells = json.loads(path.read_text())["cells"]
            tower = sorted(
                (c for c in cells if c["stage"] == "tower"),
                key=lambda c: c["relative_depth"],
            )
            best = (min if lower else max)(c[key] for c in tower)
            projected = next(c[key] for c in cells if c["stage"] == "projected")
            levels[task][model] = (best, tower[-1][key], projected)
    order = sorted(rows, key=lambda model: levels["depth"][model][0])

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 5.6), sharey=True)
    for axis, (task, _, lower, xlabel) in zip(axes, panels):
        for y, model in enumerate(order):
            best, final, projected = levels[task][model]
            first = y == 0
            axis.plot([final, best], [y, y], color="#c6cbd2", linewidth=2, zorder=1)
            axis.scatter(
                final,
                y,
                s=34,
                facecolor="white",
                edgecolor="#6b7280",
                zorder=2,
                label="final Tower layer" if first else None,
            )
            axis.scatter(
                best,
                y,
                s=34,
                color="#161a20",
                zorder=3,
                label="best Tower layer" if first else None,
            )
            axis.scatter(
                projected,
                y,
                s=46,
                marker="D",
                color="#9c5a17",
                zorder=4,
                label="Projector output" if first else None,
            )
        axis.set_xlabel(xlabel, fontsize=9)
        if lower:
            axis.invert_xaxis()
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(
        range(len(order)), [DISPLAY[model] for model in order], fontsize=8
    )
    figure.tight_layout()
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def semantic_forest(out: Path) -> None:
    rows = []
    paths = set(RESULTS.glob("bootstrap/semantic-*-vs-*.json"))
    paths.update(
        RESULTS / path for path in SOURCES.get("semantic_checkpoint_comparisons", [])
    )
    for path in sorted(paths):
        payload = json.loads(path.read_text())
        protocol, difference = payload["protocol"], payload["difference"]
        stage_name = protocol.get("stage")
        if (
            stage_name is None
            and "stage" in payload["first"]
            and "stage" in payload["second"]
        ):
            first, second = payload["first"]["stage"], payload["second"]["stage"]
            stage_name = first if first == second else f"{first} vs {second}"
        stage = f", {stage_name}" if stage_name else ""
        label = (
            f"{payload['first']['name']} - {payload['second']['name']}\n"
            f"{protocol['readout']}, {protocol['arm']}{stage}"
        )
        rows.append(
            (
                label,
                difference["point_estimate"],
                difference["lower"],
                difference["upper"],
            )
        )

    rows.sort(key=lambda r: r[1])
    figure, axis = plt.subplots(figsize=(6.5, 0.62 * len(rows) + 1.4))
    for y, (_label, point, low, high) in enumerate(rows):
        resolved = low > 0 or high < 0
        colour = COLOUR["dinov2"] if resolved else "0.55"
        axis.plot([low, high], [y, y], color=colour, linewidth=2)
        axis.plot(
            [point],
            [y],
            "o",
            color=colour,
            markersize=6,
            markerfacecolor=colour if resolved else "white",
        )
    axis.axvline(0, color="0.3", linewidth=1, linestyle="--")
    axis.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.set_xlabel("top-1 difference, first minus second")
    axis.set_title(
        "Paired semantic comparisons\n"
        "hollow markers cross zero, so the ranking does not resolve",
        fontsize=10,
    )
    axis.tick_params(labelsize=8)
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def stage_levels(out: Path) -> None:
    stages = ["tower", "merged", "projected"]

    figure, axis = plt.subplots(figsize=(6.2, 4.8))
    for model in PROJECTORS:
        path = RESULTS / SOURCES["geometry_stage_levels"][model]
        cells = json.loads(path.read_text())["cells"]
        deepest = {}
        for cell in cells:
            if cell["relative_depth"] == 1.0:
                deepest[cell["stage"]] = cell["d1"]
        present = [index for index, stage in enumerate(stages) if stage in deepest]
        axis.plot(
            present,
            [deepest[stages[index]] for index in present],
            marker="o",
            color=COLOUR[model],
            label=flagged(model),
        )

    axis.set_xticks(range(len(stages)), stages)
    axis.set_xlabel("Stage, at the deepest Relative Depth")
    axis.set_ylabel("DIODE depth (d1), matched")
    axis.set_title(
        "Deepest-stage DIODE depth\nKimi K2.6, Qwen3.8 and Kimi K3 use the deterministic rerun",
        fontsize=10,
    )
    axis.grid(alpha=0.25, axis="y")
    axis.legend(
        fontsize=7,
        ncol=3,
        title=OUTLIER_NOTE,
        title_fontsize=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
    )
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def protocol(out: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.4, 5.2))
    axis.set_xlim(0, 100)
    axis.set_ylim(2, 56)
    axis.axis("off")
    ink, muted, accent = "#1b1f26", "#6b7280", "#9c5a17"

    def box(x, y, width, height, label, sub=None, face="white", edge=ink, dashed=False):
        axis.add_patch(
            plt.Rectangle(
                (x, y),
                width,
                height,
                facecolor=face,
                edgecolor=edge,
                linewidth=1.1,
                linestyle="--" if dashed else "-",
            )
        )
        axis.text(
            x + width / 2,
            y + height / 2 + (1.4 if sub else 0),
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            color=ink,
        )
        if sub:
            axis.text(
                x + width / 2,
                y + height / 2 - 2.6,
                sub,
                ha="center",
                va="center",
                fontsize=7,
                color=muted,
            )

    def arrow(x1, y1, x2, y2, colour=ink):
        axis.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=1.0),
        )

    axis.text(
        12, 52.5, "Tower (frozen)", ha="center", fontsize=9.5, color=ink, weight="bold"
    )
    for index in range(8):
        y = 6 + index * 5.4
        shade = 0.93 - 0.045 * (7 - index)
        axis.add_patch(
            plt.Rectangle(
                (4, y), 16, 4.2, facecolor=str(shade), edgecolor=ink, linewidth=0.8
            )
        )
        axis.text(
            12,
            y + 2.1,
            f"Relative Depth {(8 - index) / 8:.3f}",
            ha="center",
            va="center",
            fontsize=6.8,
            color=ink,
        )
        arrow(20.4, y + 2.1, 33.5, y + 2.1, muted)

    box(34, 5, 15, 44, "tower", "8 Stages cached", face="#f2f3f5")

    axis.text(
        61.5,
        52.5,
        "Connector (frozen)",
        ha="center",
        fontsize=9.5,
        color=ink,
        weight="bold",
    )
    axis.text(
        61.5,
        49.6,
        "dashed where a Tower has no Projector",
        ha="center",
        fontsize=6.6,
        color=muted,
    )
    box(54, 30, 15, 8, "merged", "2x2 regrouping", face="#f2f3f5", dashed=True)
    box(54, 15, 15, 8, "projected", "learned Projector", face="#f2f3f5", dashed=True)
    arrow(49.2, 27, 54, 34)
    arrow(49.2, 27, 54, 19)
    axis.text(
        61.5,
        26.5,
        "from the deepest layer",
        ha="center",
        fontsize=6.6,
        color=muted,
        style="italic",
    )

    # A bus so all three Stages visibly feed the same readouts.
    axis.plot([72, 72], [12, 44], color=accent, linewidth=1.0)
    arrow(49.2, 44, 72, 44, accent)
    arrow(69.2, 34, 72, 34, accent)
    arrow(69.2, 19, 72, 19, accent)

    axis.text(
        85,
        52.5,
        "Readouts (trained)",
        ha="center",
        fontsize=9.5,
        color=ink,
        weight="bold",
    )
    for label, sub, y in (
        ("attention / mean pool", "semantic, 1.6M params", 36),
        ("Probe3D decoder", "depth and normals", 24),
        ("cosine matching", "correspondence, training-free", 12),
    ):
        box(75, y, 22, 9, label, sub, edge=accent)
        arrow(72, y + 4.5, 75, y + 4.5, accent)

    axis.text(
        50,
        3,
        "Every cell caches frozen features once, then trains only the readout.",
        ha="center",
        fontsize=8,
        color=muted,
        style="italic",
    )
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def qwen_weight_drift(out: Path) -> None:
    tensors = json.loads(
        (RESULTS / "evidence/qwen38-flash-next/drift.json").read_text()
    )["tensors"]
    groups = [
        [row for name, row in tensors.items() if name.startswith(f"blocks.{layer}.")]
        for layer in range(27)
    ]
    layers = np.arange(1, 28)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    axes[0].plot(
        layers,
        [min(row["cosine"] for row in group) for group in groups],
        color=COLOUR["qwen38_flash_next"],
    )
    axes[0].set_ylabel("minimum tensor cosine")
    axes[1].plot(
        layers,
        [np.mean([row["relative_l2"] for row in group]) for group in groups],
        color=COLOUR["qwen38_flash_next"],
    )
    axes[1].set_ylabel("mean tensor relative L2")
    for axis in axes:
        axis.set_xlabel("Tower block")
        axis.set_xticks([1, 7, 14, 21, 27])
        axis.grid(alpha=0.25)
    figure.suptitle("Qwen3.8 Flash-Next weight drift against pinned 27B")
    figure.tight_layout()
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


def qwen_sibling_intervals(out: Path) -> None:
    model = "qwen38_flash_next"
    panels = [
        (
            "Recognition, attention matched",
            f"semantic-{model}-vs-qwen3_5-{{stage}}",
            "difference",
            100,
            "Flash-Next − 27B top-1 (pp)",
        ),
        (
            "DIODE depth, matched",
            f"depth-{model}-sibling-{{stage}}",
            "first_advantage",
            100,
            "Flash-Next − 27B d1 (pp)",
        ),
        (
            "DIODE normals, matched",
            f"normal-{model}-sibling-{{stage}}",
            "first_advantage",
            1,
            "27B − Flash-Next mean angle (°)",
        ),
        (
            "KITTI depth, matched",
            f"kitti-{model}-sibling-{{stage}}",
            "first_advantage",
            100,
            "Flash-Next − 27B d1 (pp)",
        ),
        (
            "NAVI",
            "correspondence-navi-flash-next-vs-27b-{stage}",
            "difference",
            100,
            "Flash-Next − 27B recall at 2 cm (pp)",
        ),
        (
            "ScanNet",
            "correspondence-scannet-flash-next-vs-27b-{stage}",
            "difference",
            100,
            "Flash-Next − 27B recall at 10 px (pp)",
        ),
        (
            "SPair",
            "correspondence-spair-flash-next-vs-27b-{stage}",
            "class_macro_difference",
            100,
            "Flash-Next − 27B macro PCK at 0.1 (pp)",
        ),
    ]
    stages = ["tower", "merged", "projected"]
    figure, axes = plt.subplots(4, 2, figsize=(11, 10.8), layout="constrained")
    for axis, (title, pattern, key, scale, xlabel) in zip(axes.flat, panels):
        for position, stage in enumerate(stages):
            if title.startswith("KITTI") and stage == "merged":
                continue
            payload = json.loads(
                (
                    RESULTS / "bootstrap" / (pattern.format(stage=stage) + ".json")
                ).read_text()
            )
            interval = payload[key]
            assert interval["confidence"] == 0.95 and interval["resamples"] == 10000
            low, high, point = [
                scale * interval[k] for k in ["lower", "upper", "point_estimate"]
            ]
            colour = COLOUR[model]
            resolved = low > 0 or high < 0
            axis.plot([low, high], [position, position], color=colour, linewidth=2)
            axis.plot(
                point,
                position,
                "o",
                color=colour,
                markersize=6,
                markerfacecolor=colour if resolved else "white",
            )
        axis.axvline(0, color=".4", linestyle="--", linewidth=0.8)
        axis.set(
            yticks=range(3),
            yticklabels=[stage.capitalize() for stage in stages],
            ylim=(2.5, -0.5),
            title=title,
            xlabel=xlabel,
        )
        axis.grid(axis="x", alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0,
        0.9,
        "Positive values favor Flash-Next.\n"
        "Hollow markers include zero.\n\n"
        "Each interval uses its own paired rerun.\n"
        "KITTI covers Tower and projected.\n"
        "SPair retains declared zero-keypoint exclusions.\n\n"
        "Primary Tower/merged perturbation scores\n"
        "do not support intrinsic robustness claims.",
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    figure.suptitle("Qwen3.8 Flash-Next versus 27B: paired 95% intervals", fontsize=14)
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)


FIGURES = {
    "qwen-weight-drift": qwen_weight_drift,
    "qwen-sibling-intervals": qwen_sibling_intervals,
    "protocol": protocol,
    "projector-matrix": projector_matrix,
    "semantic-forest": semantic_forest,
    "label-budget": label_budget,
    "relative-depth-semantic": relative_depth,
    "hypothesis-1-peaks": peaks,
    "stage-levels": stage_levels,
    "occlusion": occlusion,
    "capability-profile": capability_profile,
    "tower-vs-projector": tower_vs_projector,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    # SVG for the web report, PDF for pdflatex, which cannot embed SVG.
    parser.add_argument(
        "--format",
        dest="formats",
        nargs="+",
        default=["svg"],
        choices=("svg", "pdf", "png"),
    )
    args = parser.parse_args()
    if not (RESULTS / "bootstrap").is_dir():
        parser.exit(
            1,
            "results/ is missing; run: hf download immanuelpeter/vision-tower-bench-results --repo-type dataset --include 'results/*' --local-dir .\n",
        )
    args.out.mkdir(parents=True, exist_ok=True)

    for name, draw in FIGURES.items():
        for suffix in args.formats:
            draw(args.out / f"{name}.{suffix}")
    print(f"wrote {len(FIGURES)} figures to {args.out} as {', '.join(args.formats)}")


if __name__ == "__main__":
    main()
