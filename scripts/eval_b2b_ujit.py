"""Compare two B2B inpainting checkpoints on the same held-out video windows."""

import argparse
import copy
import json
import random
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import create_dataloader, create_dataset, list_test_sets
from models.b2b_model import B2BModel
from models.diffusion_networks import define_G
from options.train_options import TrainOptions
from util.convrefiner_metrics import RefinerMetrics
from util.util import flatten_json


class DetailMetrics(RefinerMetrics):
    def __init__(self, lpips):
        super().__init__(lpips=lpips)
        self.highpass_sum = self.background_max = 0.0

    def add(self, prediction, target, mask, known=None):
        mask = mask.bool().float()
        super().add(prediction, target, mask)
        error = (prediction.float() - target.float()).flatten(0, 1) / 2
        region = mask.flatten(0, 1)
        smooth = F.avg_pool2d(F.pad(error, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        self.highpass_sum += ((error - smooth).abs() * region).sum().item()
        known_error = (
            error
            if known is None
            else (prediction.float() - known.float()).flatten(0, 1) / 2
        )
        self.background_max = max(
            self.background_max, (known_error.abs() * (1 - region)).max().item()
        )

    def result(self):
        return dict(
            super().result(),
            masked_highpass_MAE=(
                self.highpass_sum / self.pixel_count if self.pixel_count else None
            ),
            known_region_max_error=self.background_max,
        )


@torch.inference_mode()
def evaluate(model, nets, loader, max_batches, seed):
    metrics, seconds = {}, {name: [] for name in nets}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for index, batch in enumerate(islice(loader, max_batches)):
        # Mixed B2B manifests may contain image-only test sets. Evaluate these
        # as one generated frame; a clean reference would leave nothing to score.
        if batch["A"].ndim == 4:
            batch = dict(batch)
            for field in (
                "A",
                "B",
                "B_label_mask",
                "B_source",
                "B_instance_mask",
                "B_mandatory_mask",
            ):
                if field in batch:
                    batch[field] = batch[field].unsqueeze(1)
        model.opt.alg_b2b_use_gt_prob = float(batch["A"].shape[1] > 1)
        model.set_input(batch)
        target = model.gt_image
        mask = (
            model.mask if model.mask is not None else torch.ones_like(target[:, :, :1])
        )
        for name, net in nets.items():
            model.netG_A = net
            model.gt_image = target
            torch.manual_seed(seed + index)
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            start = time.perf_counter()
            model.inference(target.shape[0])
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            seconds[name].append(time.perf_counter() - start)
            for steps, pred in model.outputs_per_step.items():
                key = (name, steps)
                if key not in metrics:
                    metrics[key] = DetailMetrics(model.criterionLPIPS)
                known = getattr(model, "source_image", None)
                metrics[key].add(
                    pred, target, mask, model.y_t if known is None else known
                )
    if not metrics:
        raise ValueError("No held-out predictions available")
    return {
        name: {
            "steps": {
                steps: metric.result()
                for (label, steps), metric in metrics.items()
                if label == name
            },
            "mean_seconds_per_window_all_samplers": float(np.mean(seconds[name])),
        }
        for name in nets
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Hybrid config with held-out test manifests"
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("hybrid", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = flatten_json(json.loads(args.config.read_text()))
    device = torch.device(args.device)
    config.update(
        gpu_ids=str(device.index or 0) if device.type == "cuda" else "-1",
        train_metrics_list=[],
        alg_b2b_perceptual_loss=["LPIPS"],
        data_num_threads=0,
        test_batch_size=1,
    )
    opt = TrainOptions().parse_json(config, save_config=False, set_device=False)
    opt.isTrain = False
    opt.use_cuda = device.type == "cuda"
    opt.jg_dir = str(Path(__file__).resolve().parents[1])
    if not opt.G_vit_vid_ujit_detail or opt.alg_diffusion_task != "inpainting":
        raise ValueError("Expected a hybrid B2B video inpainting configuration")
    model = B2BModel(opt, 0)
    model.gen_visual_names = []  # Evaluation consumes the sampler outputs directly.
    source = copy.copy(opt)
    source.G_vit_vid_ujit_detail = False
    nets = {"baseline": define_G(opt=source, **vars(source)), "hybrid": model.netG_A}
    for name, net in nets.items():
        weights = torch.load(getattr(args, name), map_location="cpu", weights_only=True)
        net.load_state_dict(weights.get("_ema", weights), strict=True)
        net.to(device).eval()
    reports = {}
    for name in list_test_sets(opt):
        loader = create_dataloader(opt, 0, create_dataset(opt, "test", name), 1)
        reports[name] = evaluate(model, nets, loader, args.max_batches, args.seed)
    if not reports:
        raise ValueError("No held-out test manifests found")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
