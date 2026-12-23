"""Run the archived channel-standardized label-budget diagnostic without changing primary probes."""

import json

import torch

from vtb import cache, probe, probe_run
from vtb.probe_run import fit_reducer

PATCH_SOURCE = "r2:vtb/patches/reducer-channel-standardization.patch"
PATCH_SHA256 = "f5a2bc1dcda0e6be9a2d6abea9c1bcc9cb5817282ff6406489b5022dc65e330a"


def main():
    args = probe_run.build_parser().parse_args()
    if not args.match_capacity or args.readout != "attention":
        raise SystemExit("this diagnostic requires matched attention")
    labels_by_id = json.loads(args.labels.read_text())["labels"]
    cells = []
    for stage, layer in probe_run.selected_slices(
        args.run, args.depth_points, args.stages
    ):
        if stage != "tower":
            raise ValueError("the label-budget diagnostic covers the final Tower Stage")
        tokens, ids, meta = cache.load(args.run, stage, layer)
        labels = torch.tensor([labels_by_id[i] for i in ids])
        full_split = probe_run.split_indices(len(ids))
        split = probe_run.subsample_train(
            full_split, labels, args.label_fraction, args.sample_seed
        )
        features = tokens.float()
        features = fit_reducer(features, split, args.width, standardize_channels=True)(
            features
        )
        result = probe_run.run_cell(
            features, labels, split, len(set(labels_by_id.values())), args
        )
        result.update(
            model_id=meta["model_id"],
            stage=stage,
            layer_index=layer,
            relative_depth=float(meta["relative_depth"]),
            token_width=tokens.shape[-1],
            trainable_parameters=probe.parameter_count(
                probe.build(
                    args.readout, features.shape[-1], len(set(labels_by_id.values()))
                )
            ),
            label_fraction=args.label_fraction,
            sample_seed=args.sample_seed,
            train_images=len(split.train),
            full_train_images=len(full_split.train),
        )
        cells.append(result)
    assert len(cells) == 1
    payload = dict(
        method=probe_run.reducer_method(standardize_channels=True),
        images=len(ids),
        label_fraction=args.label_fraction,
        sample_seed=args.sample_seed,
        train_images=len(split.train),
        full_train_images=len(full_split.train),
        cells=cells,
        diagnostic=dict(
            method="training-split sample standard deviation before seeded PCA",
            patch_source=PATCH_SOURCE,
            patch_sha256=PATCH_SHA256,
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
