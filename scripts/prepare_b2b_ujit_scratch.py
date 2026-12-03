"""Generate matched native U-JiT and JiTViD scratch training recipes."""

import argparse
import json
from pathlib import Path

from util.util import flatten_json


def prepare(source, destination):
    config = flatten_json(json.loads(source.read_text()))
    if config.get("model_type") != "b2b" or config.get("G_netG") != "vit_vid":
        raise ValueError(
            "Supply a B2B vit_vid training config for the control architecture"
        )
    if config.get("data_temporal_number_frames", 2) != 2:
        raise ValueError("The matched experiment expects two-frame windows")
    config.pop("data_max_dataset_size", None)
    config.update(
        train_continue=False,
        train_continue_from="",
        train_epoch="latest",
        train_load_iter=0,
        train_epoch_count=1,
        data_temporal_number_frames=2,
        train_finetune=False,
        G_vit_vid_ujit_detail=False,
        alg_b2b_lora=False,
        alg_b2b_convrefiner="none",
        alg_b2b_convrefiner_finetune=False,
        alg_b2b_convrefiner_resume_from="",
        train_record_epoch_cost=True,
        train_n_epochs=10,
        train_n_epochs_decay=0,
    )
    destination.mkdir(parents=True, exist_ok=False)
    for arch in ("vit_vid", "ujit_vid"):
        run = dict(config, G_netG=arch)
        if arch == "ujit_vid":
            run["G_vit_vid_motion_every"] = 0
        for smoke in (False, True):
            label = arch + ("_smoke" if smoke else "")
            name = config["name"] + "_scratch_" + label
            recipe = dict(run, name=name, output_display_env=name)
            if smoke:
                # Exercise one optimizer step on a single GPU.
                recipe.update(
                    train_n_epochs=1,
                    train_iter_size=1,
                    data_max_dataset_size=run.get("train_batch_size", 1),
                    train_compute_metrics_test=False,
                    output_display_id=0,
                    output_display_type=["none"],
                    train_save_epoch_freq=1,
                )
            (destination / (label + ".json")).write_text(
                json.dumps(recipe, indent=2) + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
