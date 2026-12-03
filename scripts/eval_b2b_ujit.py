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
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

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
        self.mask_counts = None

    def add_masks(self, pred, target, valid):
        # Accumulate on generated frames only. Boundary F1 allows one pixel of error.
        pred, target = pred[valid].float(), target[valid].float()
        if pred.numel() == 0:
            return

        def boundary(mask):
            return mask - (1 - F.max_pool2d(1 - mask, 3, 1, 1))

        p, t = boundary(pred), boundary(target)
        counts = (
            torch.stack(
                [
                    (pred * target).sum(),
                    torch.maximum(pred, target).sum(),
                    (p * F.max_pool2d(t, 3, 1, 1)).sum(),
                    p.sum(),
                    (t * F.max_pool2d(p, 3, 1, 1)).sum(),
                    t.sum(),
                ]
            )
            .double()
            .cpu()
        )
        self.mask_counts = (
            counts if self.mask_counts is None else self.mask_counts + counts
        )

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
        masks = {}
        if self.mask_counts is not None:
            intersection, union, p_hit, p_total, t_hit, t_total = (
                self.mask_counts.tolist()
            )
            precision = p_hit / p_total if p_total else 1.0
            recall = t_hit / t_total if t_total else 1.0
            masks["mask_IoU"] = intersection / union if union else 1.0
            masks["mask_boundary_F1_1px"] = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
        return dict(
            super().result(),
            **masks,
            masked_highpass_MAE=(
                self.highpass_sum / self.pixel_count if self.pixel_count else None
            ),
            known_region_max_error=self.background_max,
        )


def save_comparison(path, target, mask, predictions):
    # Show the frame with the largest editable region at full size and as a crop.
    frame = mask[0].flatten(1).sum(1).argmax().item()
    region = mask[0, frame, 0].nonzero()
    if not len(region):
        return
    y0, x0 = (region.min(0).values - 4).clamp_min(0).tolist()
    y1, x1 = (region.max(0).values + 5).tolist()
    h, w = target.shape[-2:]
    images = {"target": target, **predictions}
    canvas = Image.new("RGB", (w * len(images), 2 * h + 20))
    draw = ImageDraw.Draw(canvas)
    for i, (name, tensor) in enumerate(images.items()):
        image = to_pil_image(((tensor[0, frame].cpu().float() + 1) / 2).clamp(0, 1))
        canvas.paste(image, (i * w, 20))
        crop = image.crop((x0, y0, min(x1, w), min(y1, h)))
        ratio = min(w / crop.width, h / crop.height)
        crop = crop.resize(
            (max(1, round(crop.width * ratio)), max(1, round(crop.height * ratio))),
            Image.Resampling.NEAREST,
        )
        canvas.paste(crop, (i * w, 20 + h))
        draw.text((i * w + 2, 2), name, fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


@torch.inference_mode()
def evaluate(model, nets, loader, max_batches, seed, examples_dir=None):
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
        generator = torch.Generator(device=target.device).manual_seed(seed + index)
        noise = torch.randn(
            target.shape, device=target.device, dtype=target.dtype, generator=generator
        )
        previews = {}
        for name, net in nets.items():
            model.netG_A = net
            model.gt_image = target
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            start = time.perf_counter()
            model.inference(target.shape[0], init_noise=noise)
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            seconds[name].append(time.perf_counter() - start)
            for steps, pred in model.outputs_per_step.items():
                key = (name, steps)
                if key not in metrics:
                    metrics[key] = DetailMetrics(model.criterionLPIPS)
                if model.opt.alg_b2b_mask_prediction:
                    valid = model.mask_loss_valid & mask.flatten(2).any(-1)
                    metrics[key].add_masks(
                        model.predicted_masks_per_step[steps],
                        model.instance_mask,
                        valid,
                    )
                if examples_dir is not None:
                    previews.setdefault(steps, {})[name] = pred.detach().cpu()
                known = getattr(model, "source_image", None)
                metrics[key].add(
                    pred, target, mask, model.y_t if known is None else known
                )
        for steps, predictions in previews.items():
            save_comparison(
                examples_dir / f"window_{index:03d}_{steps}steps.png",
                target,
                mask,
                predictions,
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
        "config",
        type=Path,
        help="Hybrid or native U-JiT config with held-out test manifests",
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, help="Hybrid or native U-JiT weights")
    parser.add_argument(
        "--baseline-config",
        type=Path,
        help="Control architecture config (required for native U-JiT)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional pretrained checkpoint of the same architecture as the control",
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        help="Save paired full frames and editable-region crops",
    )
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
    native = opt.G_netG == "ujit_vid"
    if (
        not (opt.G_vit_vid_ujit_detail or native)
        or opt.alg_diffusion_task != "inpainting"
    ):
        raise ValueError("Expected a U-JiT B2B video inpainting configuration")
    model = B2BModel(opt, 0)
    model.gen_visual_names = []
    if args.baseline_config:
        control = flatten_json(json.loads(args.baseline_config.read_text()))
        control.update(gpu_ids=config["gpu_ids"])
        source = TrainOptions().parse_json(control, set_device=False)
        source.isTrain = False
        source.jg_dir = opt.jg_dir
        source.alg_palette_sampling_method = ""
        source.alg_diffusion_cond_embed_dim = 256
        source.alg_diffusion_cond_embed = source.alg_diffusion_cond_image_creation
    elif native:
        raise ValueError(
            "Supply --baseline-config so the control uses its trained motion schedule"
        )
    else:
        source = copy.copy(opt)
        source.G_vit_vid_ujit_detail = False
    label = "native" if native else "hybrid"
    nets = {"baseline": define_G(opt=source, **vars(source)), label: model.netG_A}
    paths = {"baseline": args.baseline, label: args.candidate}
    if args.reference:
        nets["pretrained"] = define_G(opt=source, **vars(source))
        paths["pretrained"] = args.reference
    for name, net in nets.items():
        weights = torch.load(paths[name], map_location="cpu", weights_only=True)
        net.load_state_dict(weights.get("_ema", weights), strict=True)
        net.to(device).eval()
    reports = {}
    for name in list_test_sets(opt):
        loader = create_dataloader(opt, 0, create_dataset(opt, "test", name), 1)
        reports[name] = evaluate(
            model,
            nets,
            loader,
            args.max_batches,
            args.seed,
            args.examples_dir / f"set_{len(reports)}" if args.examples_dir else None,
        )
    if not reports:
        raise ValueError("No held-out test manifests found")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
