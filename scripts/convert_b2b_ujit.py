"""Convert a full B2B JiTViD checkpoint and its training config to a U-JiT seed."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from models import diffusion_networks
from options.train_options import TrainOptions
from util.util import flatten_json


def import_legacy_weights(hybrid, weights):
    current = hybrid.state_dict()
    new = {key for key in current if key.startswith("b2b_model.detail.")}
    expected = current.keys() - new
    if not new or weights.keys() != expected:
        raise ValueError(
            f"Legacy checkpoint mismatch. Missing {sorted(expected - weights.keys())}, "
            f"unexpected {sorted(weights.keys() - expected)}"
        )
    # Strict loading also checks shapes. Only the new detail tensors keep their initialization.
    hybrid.load_state_dict(
        {**weights, **{key: current[key] for key in new}}, strict=True
    )
    print(
        f"Imported {len(expected)}/{len(expected)} legacy tensors; initialized {len(new)} detail tensors."
    )


def convert(weights_path, source_config, destination):
    if destination.exists():
        raise FileExistsError(destination)
    config = flatten_json(json.loads(source_config.read_text()))
    if (config["model_type"], config["G_netG"]) != ("b2b", "vit_vid"):
        raise ValueError("Expected a B2B vit_vid source configuration")
    config.update(
        G_vit_vid_ujit_detail=True,
        alg_b2b_lora=False,
        alg_b2b_convrefiner_finetune=False,
        train_finetune=False,
        train_continue=False,
        train_continue_from=str(destination.resolve()),
        train_epoch="latest",
        train_load_iter=0,
        train_epoch_count=1,
        name=config["name"] + "_ujit",
    )
    opt = TrainOptions().parse_json(
        dict(config, gpu_ids="-1"), save_config=False, set_device=False
    )
    opt.jg_dir = str(Path(__file__).resolve().parents[1])
    opt.alg_diffusion_cond_embed = opt.alg_diffusion_cond_image_creation
    opt.alg_diffusion_cond_embed_dim = 256
    opt.alg_palette_sampling_method = ""
    model = diffusion_networks.define_G(opt=opt, **vars(opt))
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    import_legacy_weights(model, weights.get("_ema", weights))
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "seed"
        stage.mkdir()
        torch.save(model.state_dict(), stage / "latest_net_G_A.pth")
        (stage / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source-config", type=Path)
    args = parser.parse_args()
    convert(
        args.weights,
        args.source_config or args.weights.with_name("train_config.json"),
        args.destination,
    )
