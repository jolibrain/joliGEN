"""Task-agnostic offline checkpoint evaluation utilities for B2B models.

Provides paired multi-step image/video metrics (Tier 1), continuous
autoregressive sequence temporal metrics (Tier 2), leaderboard export,
and Visdom reporting compatible with live joliGEN training environments.
"""

from __future__ import annotations

from collections import OrderedDict
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from util.convrefiner_metrics import radial_power

EPOCH_CKPT_PATTERN = re.compile(r"^(\d+)_net_G_A(_ema)?\.pth$")


def discover_saved_epochs(checkpoint_dir, use_ema=True, min_age_seconds=0.0):
    """Return sorted integer epoch numbers with saved G_A checkpoints."""
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.is_dir():
        return []
    suffix = "_net_G_A_ema.pth" if use_ema else "_net_G_A.pth"
    now = time.time()
    epochs = []
    for entry in ckpt_path.iterdir():
        if not entry.is_file() or not entry.name.endswith(suffix):
            continue
        prefix = entry.name[: -len(suffix)]
        if prefix.isdigit():
            if min_age_seconds > 0 and (now - entry.stat().st_mtime) < min_age_seconds:
                continue
            epochs.append(int(prefix))
    return sorted(set(epochs))


def binary_mask_entropy(mask_logits, valid_mask=None, eps=1e-6):
    """Normalized binary Shannon entropy in [0, 1] over valid mask pixels."""
    probs = torch.sigmoid(mask_logits.float()).clamp(eps, 1.0 - eps)
    ent = -(
        probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs)
    ) / math.log(2.0)
    if valid_mask is not None:
        region = (valid_mask > 0.5).to(dtype=ent.dtype, device=ent.device)
        denom = region.sum().item()
        if denom <= 0:
            return None
        return float((ent * region).sum().item() / denom)
    return float(ent.mean().item())


def compute_mask_iou_dice(pred_mask, gt_mask, eps=1e-8):
    """Compute binary IoU and Dice between predicted and ground-truth masks."""
    pred = (pred_mask > 0.5).to(dtype=torch.float32)
    gt = (gt_mask > 0.5).to(dtype=torch.float32)
    inter = (pred * gt).sum().item()
    pred_sum = pred.sum().item()
    gt_sum = gt.sum().item()
    union = pred_sum + gt_sum - inter
    if union <= 0:
        return None, None
    iou = inter / (union + eps)
    dice = (2.0 * inter) / (pred_sum + gt_sum + eps)
    return float(iou), float(dice)


class B2BPairedMetrics:
    """Paired reconstruction, perceptual, spectral, mask, and 1-step temporal metrics."""

    def __init__(self, lpips=None, dists=None, dino=None, ssim_fn=None):
        self.lpips = lpips
        self.dists = dists
        self.dino = dino
        self.ssim_fn = ssim_fn

        self.masked_mse_sum = 0.0
        self.masked_pixel_count = 0.0
        self.full_mse_sum = 0.0
        self.full_pixel_count = 0.0
        self.temporal_sum = 0.0
        self.temporal_count = 0.0
        self.ref_copy_mse_sum = 0.0
        self.ref_copy_l1_sum = 0.0
        self.ref_copy_pixel_count = 0.0

        self.perceptual = {"LPIPS": [], "DISTS": [], "DINO": [], "SSIM": []}
        self.mask_ious = []
        self.mask_dices = []
        self.mask_entropies = []
        self.powers = []
        self.num_samples = 0

    @torch.no_grad()
    def add(
        self,
        prediction,
        target,
        eval_mask,
        *,
        raw_prediction=None,
        gt_instance_mask=None,
        predicted_mask=None,
        mask_logits=None,
        coarse_mask=None,
        use_gt=None,
        ref_idx=None,
    ):
        """Accumulate metrics for a batch shaped [B, C, H, W] or [B, T, C, H, W] in [-1, 1]."""
        pred_01 = ((prediction.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        raw_01 = (
            ((raw_prediction.float() + 1.0) / 2.0).clamp(0.0, 1.0)
            if raw_prediction is not None
            else pred_01
        )
        tgt_01 = ((target.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        mask = (eval_mask.float() > 0.5).to(dtype=torch.float32, device=pred_01.device)

        if pred_01.ndim == 4:
            pred_01 = pred_01[:, None]
            raw_01 = raw_01[:, None]
            tgt_01 = tgt_01[:, None]
            mask = mask[:, None]
            if gt_instance_mask is not None and gt_instance_mask.ndim == 4:
                gt_instance_mask = gt_instance_mask[:, None]
            if predicted_mask is not None and predicted_mask.ndim == 4:
                predicted_mask = predicted_mask[:, None]
            if mask_logits is not None and mask_logits.ndim == 4:
                mask_logits = mask_logits[:, None]
            if coarse_mask is not None and coarse_mask.ndim == 4:
                coarse_mask = coarse_mask[:, None]

        bsz, n_frames, channels = pred_01.shape[:3]
        self.num_samples += bsz

        # Exclude teacher-forced reference frames from generation pixel error,
        # and score unprojected denoiser fidelity separately under ref_copy metrics.
        gen_frame_weight = torch.ones(
            (bsz, n_frames, 1, 1, 1), dtype=torch.float32, device=pred_01.device
        )
        if use_gt is not None and ref_idx is not None and n_frames > 1:
            use_gt_b = use_gt.to(device=pred_01.device, dtype=torch.bool).reshape(-1)
            ref_idx_b = ref_idx.to(device=pred_01.device, dtype=torch.long).reshape(-1)
            if use_gt_b.any():
                b_indices = torch.arange(bsz, device=pred_01.device)[use_gt_b]
                f_indices = ref_idx_b[use_gt_b]
                gen_frame_weight[b_indices, f_indices] = 0.0
                ref_pred = raw_01[b_indices, f_indices]
                ref_tgt = tgt_01[b_indices, f_indices]
                self.ref_copy_mse_sum += (ref_pred - ref_tgt).square().sum().item()
                self.ref_copy_l1_sum += (ref_pred - ref_tgt).abs().sum().item()
                self.ref_copy_pixel_count += float(ref_pred.numel())

        active_mask = mask * gen_frame_weight
        self.masked_mse_sum += ((pred_01 - tgt_01).square() * active_mask).sum().item()
        self.masked_pixel_count += active_mask.sum().item() * channels

        full_weight = gen_frame_weight.expand_as(pred_01)
        self.full_mse_sum += ((pred_01 - tgt_01).square() * full_weight).sum().item()
        self.full_pixel_count += full_weight.sum().item()

        if n_frames > 1:
            diff_err = (pred_01[:, 1:] - pred_01[:, :-1]) - (
                tgt_01[:, 1:] - tgt_01[:, :-1]
            )
            union_m = torch.maximum(mask[:, 1:], mask[:, :-1])
            self.temporal_sum += (diff_err.abs() * union_m).sum().item()
            self.temporal_count += union_m.sum().item() * channels

        # Per-frame perceptual, spectral, and mask diagnostics (on generated frames)
        for b in range(bsz):
            for t in range(n_frames):
                if gen_frame_weight[b, t].item() <= 0.0:
                    continue
                p_img = pred_01[b, t]
                r_img = tgt_01[b, t]
                m_img = mask[b, t]

                coords = torch.nonzero(m_img[0] > 0.5, as_tuple=False)
                if len(coords) > 0:
                    y0, x0 = (coords.min(0).values - 8).clamp_min(0).tolist()
                    y1 = min(int(coords[:, 0].max().item()) + 9, p_img.shape[-2])
                    x1 = min(int(coords[:, 1].max().item()) + 9, p_img.shape[-1])
                    p_crop = p_img[:, y0:y1, x0:x1]
                    r_crop = r_img[:, y0:y1, x0:x1]
                    if min(p_crop.shape[-2:]) >= 16:
                        pp, valid = radial_power(p_crop)
                        rp, _ = radial_power(r_crop)
                        self.powers.append((pp.cpu(), rp.cpu(), valid.cpu()))

                p_b = p_img.unsqueeze(0)
                r_b = r_img.unsqueeze(0)
                if self.ssim_fn is not None:
                    self.perceptual["SSIM"].append(float(self.ssim_fn(p_b, r_b)))
                if self.lpips is not None:
                    self.perceptual["LPIPS"].append(float(self.lpips(p_b, r_b)))
                if self.dists is not None:
                    self.perceptual["DISTS"].append(float(self.dists(p_b, r_b)))
                if self.dino is not None:
                    p_m11 = p_b * 2.0 - 1.0
                    r_m11 = r_b * 2.0 - 1.0
                    self.perceptual["DINO"].append(float(self.dino(r_m11, p_m11)))

                if predicted_mask is not None and gt_instance_mask is not None:
                    iou, dice = compute_mask_iou_dice(
                        predicted_mask[b, t], gt_instance_mask[b, t]
                    )
                    if iou is not None:
                        self.mask_ious.append(iou)
                        self.mask_dices.append(dice)
                if mask_logits is not None:
                    valid_m = coarse_mask[b, t] if coarse_mask is not None else m_img
                    ent = binary_mask_entropy(mask_logits[b, t], valid_m)
                    if ent is not None:
                        self.mask_entropies.append(ent)

    def result(self):
        out = OrderedDict()
        out["num_samples"] = self.num_samples
        if self.masked_pixel_count > 0:
            mse = self.masked_mse_sum / self.masked_pixel_count
            out["masked_PSNR"] = float(-10.0 * np.log10(max(mse, 1e-12)))
        else:
            out["masked_PSNR"] = None

        if self.full_pixel_count > 0:
            fmse = self.full_mse_sum / self.full_pixel_count
            out["full_PSNR"] = float(-10.0 * np.log10(max(fmse, 1e-12)))
        else:
            out["full_PSNR"] = None

        for key in ("SSIM", "LPIPS", "DISTS", "DINO"):
            vals = self.perceptual[key]
            out[key] = float(np.mean(vals)) if vals else None

        out["temporal_difference_MAE"] = (
            float(self.temporal_sum / self.temporal_count)
            if self.temporal_count > 0
            else None
        )

        if self.ref_copy_pixel_count > 0:
            rmse = self.ref_copy_mse_sum / self.ref_copy_pixel_count
            out["ref_copy_PSNR"] = float(-10.0 * np.log10(max(rmse, 1e-12)))
            out["ref_copy_L1"] = float(self.ref_copy_l1_sum / self.ref_copy_pixel_count)
        else:
            out["ref_copy_PSNR"] = None
            out["ref_copy_L1"] = None

        out["mask_IoU"] = float(np.mean(self.mask_ious)) if self.mask_ious else None
        out["mask_Dice"] = float(np.mean(self.mask_dices)) if self.mask_dices else None
        out["mask_entropy"] = (
            float(np.mean(self.mask_entropies)) if self.mask_entropies else None
        )

        if self.powers:
            pred_p, real_p, valid_p = [
                torch.stack(values) for values in zip(*self.powers)
            ]
            count = valid_p.sum(0)
            pred_mean = (pred_p * valid_p).sum(0) / count.clamp_min(1)
            real_mean = (real_p * valid_p).sum(0) / count.clamp_min(1)
            freq = (torch.arange(len(pred_mean)) + 0.5) / len(pred_mean) * (0.5**0.5)
            high = (freq >= 0.5) & (freq <= 0.7) & (count > 0)
            deficit = 10.0 * torch.log10(
                pred_mean.clamp_min(1e-12) / real_mean.clamp_min(1e-12)
            )
            out["HF_deficit_dB"] = float(deficit[high].mean())
            out["HF_absolute_deficit_dB"] = float(deficit[high].abs().mean())
        else:
            out["HF_deficit_dB"] = None
            out["HF_absolute_deficit_dB"] = None
        return out


def _farneback_flow(img0_rgb_u8, img1_rgb_u8):
    g0 = cv2.cvtColor(img0_rgb_u8, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(img1_rgb_u8, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return flow.astype(np.float32)


def _warp_image_backward(img_f32, flow_0_to_1):
    """Warp img1 back into frame 0 coordinates using flow_0_to_1 (dx, dy)."""
    h, w = img_f32.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    map_x = grid_x + flow_0_to_1[..., 0]
    map_y = grid_y + flow_0_to_1[..., 1]
    in_bounds = (
        (map_x >= 0.0) & (map_x <= w - 1.0) & (map_y >= 0.0) & (map_y <= h - 1.0)
    )
    warped = cv2.remap(
        img_f32,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, in_bounds


def compute_sequence_temporal_metrics(
    frames_rgb_u8,
    *,
    region_masks=None,
    lpips_fn=None,
    device="cpu",
):
    """Compute occlusion-aware optical-flow warping error (E_warp) and flicker (tLP).

    Parameters:
        frames_rgb_u8: list of HxWx3 uint8 RGB numpy arrays in temporal order.
        region_masks: optional list of HxW bool/float masks restricting E_warp
            to the inpainted region (and its warped correspondence).
        lpips_fn: optional callable taking two [1, 3, H, W] float32 tensors in [0, 1].
        device: torch device for lpips_fn.
    """
    n_frames = len(frames_rgb_u8)
    if n_frames < 2:
        raise ValueError(f"Expected at least 2 frames, got {n_frames}")

    e_warp_per_step = []
    tlp_per_step = []

    for idx in range(n_frames - 1):
        im0 = frames_rgb_u8[idx]
        im1 = frames_rgb_u8[idx + 1]
        if im0.shape != im1.shape:
            im1 = cv2.resize(
                im1, (im0.shape[1], im0.shape[0]), interpolation=cv2.INTER_LINEAR
            )

        f0_f32 = im0.astype(np.float32) / 255.0
        f1_f32 = im1.astype(np.float32) / 255.0

        flow_fwd = _farneback_flow(im0, im1)
        flow_bwd = _farneback_flow(im1, im0)

        warped_im1, in_bounds = _warp_image_backward(f1_f32, flow_fwd)
        warped_bwd, _ = _warp_image_backward(flow_bwd, flow_fwd)

        # Forward-backward occlusion consistency check (Lai et al.)
        fb_err_sq = np.sum((flow_fwd + warped_bwd) ** 2, axis=-1)
        mag_sq = np.sum(flow_fwd**2, axis=-1) + np.sum(warped_bwd**2, axis=-1)
        valid = in_bounds & (fb_err_sq < (0.01 * mag_sq + 0.5))

        if region_masks is not None:
            m0 = np.asarray(region_masks[idx]) > 0.5
            m1_f32 = (np.asarray(region_masks[idx + 1]) > 0.5).astype(np.float32)
            if m1_f32.shape != m0.shape:
                m1_f32 = cv2.resize(
                    m1_f32, (m0.shape[1], m0.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            warped_m1, _ = _warp_image_backward(m1_f32, flow_fwd)
            valid = valid & m0 & (warped_m1 > 0.5)

        sq_l2 = np.sum((f0_f32 - warped_im1) ** 2, axis=-1)
        if valid.any():
            e_warp_per_step.append(float(sq_l2[valid].mean()))

        if lpips_fn is not None:
            with torch.no_grad():
                t0 = (
                    torch.from_numpy(f0_f32)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                )
                t1 = (
                    torch.from_numpy(f1_f32)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                )
                tlp_per_step.append(float(lpips_fn(t0, t1)))

    mid_w = max(1, len(e_warp_per_step) // 2)
    first_w = float(np.mean(e_warp_per_step[:mid_w])) if e_warp_per_step else None
    second_w = (
        float(np.mean(e_warp_per_step[mid_w:])) if len(e_warp_per_step) > 1 else first_w
    )
    drift_ratio = (
        float(second_w / max(first_w, 1e-12))
        if (first_w is not None and second_w is not None)
        else None
    )

    mid_t = max(1, len(tlp_per_step) // 2)
    first_t = float(np.mean(tlp_per_step[:mid_t])) if tlp_per_step else None
    second_t = (
        float(np.mean(tlp_per_step[mid_t:])) if len(tlp_per_step) > 1 else first_t
    )

    return OrderedDict(
        num_frames=n_frames,
        E_warp=float(np.mean(e_warp_per_step)) if e_warp_per_step else None,
        E_warp_first_half=first_w,
        E_warp_second_half=second_w,
        E_warp_drift_ratio=drift_ratio,
        tLP=float(np.mean(tlp_per_step)) if tlp_per_step else None,
        tLP_first_half=first_t,
        tLP_second_half=second_t,
    )


def _tensor_to_rgb_u8(tensor_chw):
    arr = ((tensor_chw.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).numpy()
    return np.transpose(arr, (1, 2, 0)).astype(np.uint8)


def _mask_to_rgb_u8(mask_tensor):
    m = (mask_tensor.detach().float().cpu() > 0.5).numpy()
    if m.ndim == 3:
        m = m[0]
    rgb = np.stack([m, m, m], axis=-1).astype(np.uint8) * 255
    return rgb


def build_eval_options(
    train_config_path,
    checkpoint_dir,
    eval_dataroot,
    device,
    *,
    epoch="latest",
    use_ema=True,
    context_fraction=None,
    mask_precision_mode="bbox",
    enable_dino=True,
    steps_list=(2, 5),
):
    """Build deterministic test-phase TrainOptions from a saved train_config.json."""
    from options.train_options import TrainOptions

    config = json.loads(Path(train_config_path).read_text())
    dev = torch.device(device)
    config["gpu_ids"] = str(dev.index or 0) if dev.type == "cuda" else "-1"
    config["checkpoints_dir"] = str(Path(checkpoint_dir).resolve().parent)
    config["name"] = Path(checkpoint_dir).resolve().name
    config["dataroot"] = str(eval_dataroot)
    config["data_relative_paths"] = True

    opt = TrainOptions().parse_json(config, save_config=False, set_device=False)
    opt.isTrain = False
    opt.jg_dir = str(Path(__file__).resolve().parents[1])
    opt.total_iters = 0
    opt.use_cuda = dev.type == "cuda"
    opt.train_G_ema = bool(use_ema)
    opt.train_epoch = str(epoch)
    opt.train_continue_from = ""
    opt.train_continue = False
    opt.data_num_threads = 0
    opt.test_batch_size = 1
    opt.data_serial_batches = True
    opt.data_temporal_frame_step_random_max = 0
    opt.data_temporal_frame_step = 1
    opt.data_online_creation_rotate_before_crop = False
    opt.data_online_creation_crop_bbox_center_jitter_A = 0.0
    opt.data_online_creation_crop_bbox_scale_range_A = [1.0, 1.0]
    opt.data_online_creation_crop_bbox_aspect_range_A = [1.0, 1.0]
    opt.data_online_creation_crop_delta_A = 0
    opt.data_online_creation_mask_random_offset_A = [0.0]
    opt.data_online_creation_mask_bbox_margin_ratio_max = 0.0
    opt.data_online_creation_mask_dilate_ratio_max = 0.15
    opt.dataaug_flip = "none"
    opt.dataaug_diff_aug_policy = ""
    opt.dataaug_diff_aug_camera_color_pre_crop = False
    opt.alg_b2b_denoise_timesteps = [int(s) for s in steps_list]
    opt.alg_b2b_ref_degrade_prob = 0.0
    opt.alg_b2b_use_gt_prob = 1.0
    opt.alg_b2b_reference_mask_precision_probs = [1.0, 0.0]

    if getattr(opt, "data_online_creation_crop_mode_A", "absolute") == "bbox_context":
        if context_fraction is not None:
            cf = float(context_fraction)
        else:
            rng = list(
                getattr(
                    opt,
                    "data_online_creation_crop_context_fraction_range_A",
                    [0.10, 0.10],
                )
            )
            cf = 0.5 * (float(rng[0]) + float(rng[-1]))
        opt.data_online_creation_crop_context_fraction_range_A = [cf, cf]

    if mask_precision_mode == "bbox":
        opt.data_online_creation_mask_precision_probs = [0.0, 0.0, 1.0]
    elif mask_precision_mode == "dilated":
        opt.data_online_creation_mask_precision_probs = [0.0, 1.0, 0.0]
    elif mask_precision_mode == "exact":
        opt.data_online_creation_mask_precision_probs = [1.0, 0.0, 0.0]
    else:
        raise ValueError(f"Unsupported mask_precision_mode: {mask_precision_mode}")

    perceptual = ["LPIPS", "DISTS"]
    if enable_dino:
        perceptual.append("DINO")
    opt.alg_b2b_perceptual_loss = perceptual
    return opt


def load_b2b_model_for_eval(opt, epoch="latest"):
    """Instantiate B2BModel and load requested epoch weights (EMA or raw)."""
    from models.b2b_model import B2BModel

    model = B2BModel(opt, 0)
    if opt.use_cuda:
        model.single_gpu()
    model.load_networks(str(epoch))
    net = getattr(model, "netG_A_ema", None) if opt.train_G_ema else None
    if net is None:
        net = model.netG_A
    net.eval()
    return model


@torch.no_grad()
def evaluate_b2b_paired(
    model,
    dataloader,
    *,
    steps_list=(2, 5),
    smartbrush_modes=("use_pred_only", "apply_pred"),
    max_batches=None,
    seed=42,
    num_visual_samples=4,
):
    """Run deterministic paired evaluation across denoising steps and SmartBrush modes."""
    import piq

    net = getattr(model, "netG_A_ema", model.netG_A)
    if hasattr(net, "module"):
        net = net.module
    net.eval()

    predict_mask = bool(getattr(model.opt, "alg_b2b_mask_prediction", False))
    if not predict_mask:
        active_modes = ("default",)
    else:
        active_modes = tuple(smartbrush_modes)

    saved_use_pred = getattr(net, "use_predicted_mask_during_denoising", False)
    saved_apply_pred = getattr(net, "apply_predicted_mask", False)
    saved_steps = list(model.opt.alg_b2b_denoise_timesteps)

    lpips_fn = getattr(model, "criterionLPIPS", None)
    dists_fn = getattr(model, "criterionDISTS", None)
    dino_fn = getattr(model, "criterionDINO", None)
    ssim_fn = piq.ssim

    accumulators = {
        (mode, int(step)): B2BPairedMetrics(
            lpips=lpips_fn, dists=dists_fn, dino=dino_fn, ssim_fn=ssim_fn
        )
        for mode in active_modes
        for step in steps_list
    }
    visual_strips = []
    timings = {mode: [] for mode in active_modes}

    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        for batch_idx, data in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            model.set_input(data)
            truth = model.gt_image.clone()
            coarse_mask = (
                model.projection_mask.clone()
                if getattr(model, "projection_mask", None) is not None
                else model.mask.clone()
            )
            gt_inst_mask = getattr(model, "instance_mask", None)
            if gt_inst_mask is not None:
                gt_inst_mask = gt_inst_mask.clone()
            eval_mask = gt_inst_mask if gt_inst_mask is not None else coarse_mask
            use_gt = getattr(model, "use_gt", None)
            ref_idx = getattr(model, "ref_idx", None)

            # Build shared deterministic noise once per sample across all modes/steps
            shared_noise = model._build_fixed_validation_noise(model.y_t)

            mode_outputs_for_strip = {}
            for mode in active_modes:
                if predict_mask:
                    if mode == "use_pred_only":
                        net.use_predicted_mask_during_denoising = True
                        net.apply_predicted_mask = False
                    elif mode == "apply_pred":
                        net.use_predicted_mask_during_denoising = True
                        net.apply_predicted_mask = True
                    elif mode == "coarse_only":
                        net.use_predicted_mask_during_denoising = False
                        net.apply_predicted_mask = False
                    else:
                        raise ValueError(f"Unknown smartbrush mode: {mode}")

                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
                t0 = time.perf_counter()

                for step in steps_list:
                    pred = net.restoration(
                        model.y_t,
                        model.cond_image,
                        int(step),
                        model.mask,
                        model.label_cls,
                        use_gt=use_gt,
                        ref_idx=ref_idx,
                        init_noise=shared_noise,
                        temporal_frame_step=getattr(model, "temporal_frame_step", None),
                        global_context=getattr(model, "global_context", None),
                        object_refs=getattr(model, "object_refs", None),
                        source_image=getattr(model, "source_image", None),
                        mandatory_mask=getattr(model, "mandatory_mask", None),
                        mask_precision_mode=getattr(model, "mask_precision_mode", None),
                        mask_precision_severity=getattr(
                            model, "mask_precision_severity", None
                        ),
                    )
                    pred_mask = (
                        net.last_predicted_mask.clone()
                        if predict_mask and net.last_predicted_mask is not None
                        else None
                    )
                    mask_logits = (
                        net.last_mask_logits.clone()
                        if predict_mask
                        and getattr(net, "last_mask_logits", None) is not None
                        else None
                    )
                    raw_x = getattr(net, "last_raw_x", None)
                    if raw_x is not None:
                        raw_x = raw_x.clone()
                    accumulators[(mode, int(step))].add(
                        pred,
                        truth,
                        eval_mask,
                        raw_prediction=raw_x,
                        gt_instance_mask=gt_inst_mask,
                        predicted_mask=pred_mask,
                        mask_logits=mask_logits,
                        coarse_mask=coarse_mask,
                        use_gt=use_gt,
                        ref_idx=ref_idx,
                    )
                    if batch_idx < num_visual_samples and mode == active_modes[0]:
                        mode_outputs_for_strip[int(step)] = (pred, pred_mask)

                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
                timings[mode].append(time.perf_counter() - t0)

            if batch_idx < num_visual_samples and mode_outputs_for_strip:
                # Take the generated target frame (last frame in 2-frame window)
                frame_idx = truth.shape[1] - 1 if truth.ndim == 5 else None
                gt_f = truth[0, frame_idx] if frame_idx is not None else truth[0]
                in_f = (
                    model.y_t[0, frame_idx] if frame_idx is not None else model.y_t[0]
                )
                cm_f = (
                    coarse_mask[0, frame_idx]
                    if frame_idx is not None
                    else coarse_mask[0]
                )
                tiles = [
                    _tensor_to_rgb_u8(gt_f),
                    _tensor_to_rgb_u8(in_f),
                    _mask_to_rgb_u8(cm_f),
                ]
                for step in steps_list:
                    pred_t, pmask_t = mode_outputs_for_strip[int(step)]
                    p_f = pred_t[0, frame_idx] if frame_idx is not None else pred_t[0]
                    tiles.append(_tensor_to_rgb_u8(p_f))
                first_pmask = mode_outputs_for_strip[int(steps_list[0])][1]
                if first_pmask is not None:
                    pm_f = (
                        first_pmask[0, frame_idx]
                        if frame_idx is not None
                        else first_pmask[0]
                    )
                    tiles.append(_mask_to_rgb_u8(pm_f))
                visual_strips.append(np.concatenate(tiles, axis=1))
    finally:
        if predict_mask:
            net.use_predicted_mask_during_denoising = saved_use_pred
            net.apply_predicted_mask = saved_apply_pred
        model.opt.alg_b2b_denoise_timesteps = saved_steps

    report = OrderedDict()
    for mode in active_modes:
        mode_dict = OrderedDict()
        for step in steps_list:
            mode_dict[str(int(step))] = accumulators[(mode, int(step))].result()
        mode_dict["mean_seconds_per_batch"] = (
            float(np.mean(timings[mode])) if timings[mode] else None
        )
        report[mode] = mode_dict
    return report, visual_strips


def write_rgb_video_mp4(frames_rgb_u8, out_path, fps=25.0):
    """Write a list of HxWx3 uint8 RGB frames to an MP4 video."""
    if not frames_rgb_u8:
        return
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb_u8[0].shape[:2]
    writer = cv2.VideoWriter(
        str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )
    try:
        for frame in frames_rgb_u8:
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def evaluate_b2b_sequences(
    weights_path,
    train_config_path,
    sequence_manifest_path,
    device,
    *,
    steps=2,
    use_ema=False,
    smartbrush_mode="use_pred_only",
    seed=0,
    output_dir=None,
    save_videos=False,
    lpips_fn=None,
):
    """Run continuous autoregressive rollout over sequences listed in a JSON manifest.

    Manifest format (JSON list of objects):
        [
          {
            "name": "seq_01",
            "paths_file": "/abs/path/to/paths.txt",
            "dataset_root": "/abs/path/to/root",
            "start_index": 0,
            "num_frames": 64,
            "label": 0
          }
        ]
    """
    from models.modules import b2b_generator as b2b_generator_module
    from models.modules.vit import vit_vid as vit_vid_module
    from scripts import (
        b2b_onnx_denoiser_infer_autoregressive_progress_bbox as onnx_runner,
        b2b_pth_denoiser_infer_autoregressive_progress_bbox as pth_runner,
    )

    manifest = json.loads(Path(sequence_manifest_path).read_text())
    dev = torch.device(device)
    saved_sdpa = vit_vid_module.scaled_dot_product_attention
    saved_forward_sample = b2b_generator_module.B2BGenerator._forward_sample_restoration
    try:
        session, _, resolved_cfg_path = pth_runner.load_pth_session(
            str(weights_path), str(train_config_path), dev, use_ema=use_ema
        )
        train_json = json.loads(Path(resolved_cfg_path).read_text())
        crop_mode = (
            train_json.get("data", {})
            .get("online_creation", {})
            .get("crop_mode_A", "absolute")
        )
        use_pred_during = smartbrush_mode in ("use_pred_only", "apply_pred")
        apply_pred = smartbrush_mode == "apply_pred"

        per_seq = OrderedDict()
        for entry in manifest:
            seq_name = entry["name"]
            pairs = onnx_runner.read_paths_file(entry["paths_file"])
            start_idx = int(entry.get("start_index", 0))
            num_frames = int(entry.get("num_frames", len(pairs) - start_idx))
            selected_pairs = pairs[start_idx : start_idx + num_frames]
            if len(selected_pairs) < 2:
                continue
            dataset_root = entry.get(
                "dataset_root"
            ) or onnx_runner.resolve_dataset_root(entry["paths_file"], None)
            seq_out_dir = (
                Path(output_dir) / "sequences" / seq_name
                if output_dir is not None
                else Path("/tmp/b2b_eval_seq") / seq_name
            )
            seq_out_dir.mkdir(parents=True, exist_ok=True)

            written_indices = onnx_runner.run_sequence(
                session=session,
                pairs=selected_pairs,
                dataset_root=dataset_root,
                bbox_index=int(entry.get("bbox_index", 0)),
                label=int(entry.get("label", 0)),
                seed=seed,
                train_json=train_json,
                denoise_steps=int(steps),
                autoregressive_reinject_patch=True,
                fixed_temporal_init_noise=True,
                object_refs=None,
                temporal_frame_step=int(entry.get("temporal_frame_step", 1)),
                mask_precision_mode=entry.get("mask_precision_mode"),
                mask_precision_severity=entry.get("mask_precision_severity"),
                source_crop_size=entry.get("source_crop_size"),
                use_bbox_context_crop=(crop_mode == "bbox_context"),
                no_mandatory_bbox=False,
                output_dir=str(seq_out_dir),
                debug_dump_dir=None,
                apply_predicted_mask=apply_pred,
                use_predicted_mask_during_denoising=use_pred_during,
            )

            gen_frames = []
            region_masks = []
            side_by_side = []
            for frame_idx in written_indices:
                prefix = f"{int(frame_idx):06d}"
                gen_path = seq_out_dir / f"{prefix}_generated.png"
                if not gen_path.is_file():
                    continue
                gen_im = np.array(Image.open(gen_path).convert("RGB"))
                bbox_path = seq_out_dir / f"{prefix}_orig_bbox.json"
                h, w = gen_im.shape[:2]
                if bbox_path.is_file():
                    bdata = json.loads(bbox_path.read_text())
                    if isinstance(bdata, dict):
                        x0, y0, x1, y1 = (
                            bdata.get("x0", bdata.get("xmin", 0)),
                            bdata.get("y0", bdata.get("ymin", 0)),
                            bdata.get("x1", bdata.get("xmax", w)),
                            bdata.get("y1", bdata.get("ymax", h)),
                        )
                    else:
                        x0, y0, x1, y1 = bdata[:4]
                    x0, y0, x1, y1 = (
                        max(0, int(math.floor(x0))),
                        max(0, int(math.floor(y0))),
                        min(w, int(math.ceil(x1))),
                        min(h, int(math.ceil(y1))),
                    )
                else:
                    x0, y0, x1, y1 = 0, 0, w, h

                gen_frames.append((gen_im, (x0, y0, x1, y1)))
                if save_videos:
                    orig_path = seq_out_dir / f"{prefix}_orig.png"
                    if orig_path.is_file():
                        src_im = np.array(Image.open(orig_path).convert("RGB"))
                        if src_im.shape[:2] != (h, w):
                            src_im = cv2.resize(src_im, (w, h))
                        side_by_side.append(np.concatenate([src_im, gen_im], axis=1))

            if len(gen_frames) < 2:
                continue

            # Build ONE union crop around all bboxes (+25% margin) so frames share identical coordinates
            ux0 = min(b[0] for _, b in gen_frames)
            uy0 = min(b[1] for _, b in gen_frames)
            ux1 = max(b[2] for _, b in gen_frames)
            uy1 = max(b[3] for _, b in gen_frames)
            h_full, w_full = gen_frames[0][0].shape[:2]
            pad_x = int(round(0.25 * max(ux1 - ux0, 32)))
            pad_y = int(round(0.25 * max(uy1 - uy0, 32)))
            cx0 = max(0, ux0 - pad_x)
            cy0 = max(0, uy0 - pad_y)
            cx1 = min(w_full, ux1 + pad_x)
            cy1 = min(h_full, uy1 + pad_y)

            cropped_frames = []
            for frame_rgb, (x0, y0, x1, y1) in gen_frames:
                crop = frame_rgb[cy0:cy1, cx0:cx1]
                mask = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.float32)
                mask[
                    max(0, y0 - cy0) : max(0, y1 - cy0),
                    max(0, x0 - cx0) : max(0, x1 - cx0),
                ] = 1.0
                cropped_frames.append(crop)
                region_masks.append(mask)

            per_seq[seq_name] = compute_sequence_temporal_metrics(
                cropped_frames, region_masks=region_masks, lpips_fn=lpips_fn, device=dev
            )
            if save_videos and side_by_side and output_dir is not None:
                write_rgb_video_mp4(
                    side_by_side,
                    Path(output_dir) / "videos" / f"{seq_name}_steps{steps}.mp4",
                    fps=float(entry.get("fps", 25.0)),
                )
    finally:
        vit_vid_module.scaled_dot_product_attention = saved_sdpa
        b2b_generator_module.B2BGenerator._forward_sample_restoration = (
            saved_forward_sample
        )

    def _agg(field):
        vals = [d[field] for d in per_seq.values() if d.get(field) is not None]
        return float(np.mean(vals)) if vals else None

    summary = OrderedDict(
        num_sequences=len(per_seq),
        steps=int(steps),
        smartbrush_mode=smartbrush_mode,
        E_warp=_agg("E_warp"),
        E_warp_drift_ratio=_agg("E_warp_drift_ratio"),
        tLP=_agg("tLP"),
        sequences=per_seq,
    )
    return summary


def flatten_summary_row(summary):
    """Flatten one epoch summary JSON into a CSV-friendly dict."""
    row = OrderedDict()
    row["run_name"] = summary.get("run_name", "")
    row["epoch"] = summary.get("epoch", "")
    row["weights_path"] = summary.get("weights_path", "")
    row["timestamp"] = summary.get("timestamp", "")
    tier1 = summary.get("tier1", {})
    for mode, step_map in tier1.items():
        if not isinstance(step_map, dict):
            continue
        for step, metrics in step_map.items():
            if not isinstance(metrics, dict):
                continue
            prefix = f"t1_{mode}_s{step}"
            for k in (
                "masked_PSNR",
                "SSIM",
                "LPIPS",
                "DISTS",
                "DINO",
                "HF_deficit_dB",
                "HF_absolute_deficit_dB",
                "temporal_difference_MAE",
                "ref_copy_PSNR",
                "mask_IoU",
                "mask_Dice",
                "mask_entropy",
            ):
                if k in metrics:
                    row[f"{prefix}_{k}"] = metrics[k]
    tier2 = summary.get("tier2")
    if isinstance(tier2, dict):
        for k in ("E_warp", "E_warp_drift_ratio", "tLP", "num_sequences"):
            if k in tier2:
                row[f"t2_{k}"] = tier2[k]
    return row


def write_leaderboard_csv(summaries, csv_path):
    """Write all evaluated summary dicts to a sorted leaderboard CSV."""
    if not summaries:
        return
    rows = [flatten_summary_row(s) for s in summaries]
    fieldnames = list(OrderedDict.fromkeys(k for r in rows for k in r.keys()))
    out_p = Path(csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


class B2BVisdomReporter:
    """Publish offline checkpoint evaluation trajectories & visuals to Visdom."""

    def __init__(
        self,
        server="http://localhost",
        port=8097,
        env="main",
        win_prefix="b2b_offline_eval",
        vis_client=None,
    ):
        self.server = server
        self.port = int(port)
        self.env = env
        self.win_prefix = win_prefix
        if vis_client is not None:
            self.vis = vis_client
        else:
            import visdom

            self.vis = visdom.Visdom(
                server=self.server,
                port=self.port,
                env=self.env,
                raise_exceptions=False,
            )

    @staticmethod
    def _epoch_x(summary, fallback_index):
        ep = summary.get("epoch")
        if isinstance(ep, (int, float)):
            return float(ep)
        if isinstance(ep, str) and ep.isdigit():
            return float(int(ep))
        return float(fallback_index)

    def _plot_group(
        self,
        win_suffix,
        title,
        ylabel,
        epochs,
        series_map,
        baseline_map=None,
    ):
        legend = []
        cols = []
        for label, values in series_map.items():
            if any(v is not None for v in values):
                legend.append(label)
                cols.append([np.nan if v is None else float(v) for v in values])
        if baseline_map:
            for label, val in baseline_map.items():
                if val is not None:
                    legend.append(label)
                    cols.append([float(val)] * len(epochs))
        if not legend:
            return
        x_arr = np.asarray(epochs, dtype=np.float64)
        if len(legend) == 1:
            X = x_arr
            Y = np.asarray(cols[0], dtype=np.float64)
        else:
            X = np.stack([x_arr] * len(legend), axis=1)
            Y = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)
        self.vis.line(
            Y=Y,
            X=X,
            win=f"{self.win_prefix}_{win_suffix}",
            opts={
                "title": title,
                "xlabel": "epoch",
                "ylabel": ylabel,
                "legend": legend,
                "markers": True,
                "markersize": 6,
            },
        )

    def publish(
        self,
        summaries,
        *,
        baseline_summary=None,
        baseline_summaries=None,
        primary_mode="use_pred_only",
        steps_list=(2, 5),
        sample_strips=None,
        sample_title=None,
    ):
        """Redraw all offline evaluation charts in the target Visdom env."""
        baselines = []
        if baseline_summaries:
            baselines.extend([b for b in baseline_summaries if b is not None])
        if baseline_summary is not None and baseline_summary not in baselines:
            baselines.append(baseline_summary)

        numeric = [s for s in summaries if str(s.get("epoch", "")).isdigit()]
        if numeric:
            ordered = sorted(numeric, key=lambda s: int(s["epoch"]))
        else:
            ordered = list(summaries)
        if not ordered and not baselines:
            return

        if ordered:
            epochs = [self._epoch_x(s, i + 1) for i, s in enumerate(ordered)]
            if len(epochs) == 1 and baselines:
                # Span [0, ep] so baseline renders as a clear horizontal reference line
                epochs = [0.0, max(1.0, epochs[0])]
                pad_first = True
            else:
                pad_first = False
        else:
            # Baseline-only initial draw: place reference bar across [0, 1]
            epochs = [0.0, 1.0]
            pad_first = False

        def _series(vals):
            return ([None] + vals) if pad_first else vals

        def _extract(summary, mode, step, metric, require_valid_mask=True):
            if summary is None:
                return None
            t1 = summary.get("tier1", {})
            mode_dict = t1.get(mode) or (next(iter(t1.values())) if t1 else None)
            if not isinstance(mode_dict, dict):
                return None
            step_dict = mode_dict.get(str(step))
            if not isinstance(step_dict, dict):
                return None
            # In SmartBrush predicted-mask modes, an empty warmup mask (< 0.05 IoU)
            # projects source_image pixels back and creates trivial ~120 dB copies.
            if (
                require_valid_mask
                and mode in ("use_pred_only", "apply_pred")
                and step_dict.get("mask_IoU") is not None
                and float(step_dict["mask_IoU"]) < 0.05
            ):
                return None
            return step_dict.get(metric)

        def _bname(bs, idx):
            return bs.get("baseline_label") or bs.get("run_name") or f"baseline_{idx}"

        # 1. Perceptual metrics (LPIPS, DISTS, DINO)
        s_map, b_map = OrderedDict(), OrderedDict()
        for metric in ("LPIPS", "DISTS", "DINO"):
            for step in steps_list:
                if ordered:
                    s_map[f"{metric} ({step}s)"] = _series(
                        [_extract(s, primary_mode, step, metric) for s in ordered]
                    )
                for idx, bs in enumerate(baselines):
                    b_map[f"{_bname(bs, idx)} {metric} ({step}s)"] = _extract(
                        bs, primary_mode, step, metric
                    )
        self._plot_group(
            "perceptual",
            "Offline Eval: Perceptual (LPIPS / DISTS / DINO, lower better)",
            "distance",
            epochs,
            s_map,
            b_map,
        )

        # 2. Pixel fidelity (masked_PSNR, full_PSNR)
        s_map, b_map = OrderedDict(), OrderedDict()
        for metric in ("masked_PSNR", "full_PSNR"):
            for step in steps_list:
                if ordered:
                    s_map[f"{metric} ({step}s)"] = _series(
                        [_extract(s, primary_mode, step, metric) for s in ordered]
                    )
                for idx, bs in enumerate(baselines):
                    b_map[f"{_bname(bs, idx)} {metric} ({step}s)"] = _extract(
                        bs, primary_mode, step, metric
                    )
        self._plot_group(
            "psnr",
            "Offline Eval: Pixel Fidelity (PSNR dB, higher better)",
            "dB",
            epochs,
            s_map,
            b_map,
        )

        # 3. High-frequency sharpness (FFT deficit dB)
        s_map, b_map = OrderedDict(), OrderedDict()
        for metric in ("HF_deficit_dB", "HF_absolute_deficit_dB"):
            for step in steps_list:
                if ordered:
                    s_map[f"{metric} ({step}s)"] = _series(
                        [_extract(s, primary_mode, step, metric) for s in ordered]
                    )
                for idx, bs in enumerate(baselines):
                    b_map[f"{_bname(bs, idx)} {metric} ({step}s)"] = _extract(
                        bs, primary_mode, step, metric
                    )
        self._plot_group(
            "sharpness",
            "Offline Eval: High-Frequency Spectral Deficit (dB, closer to 0 better)",
            "dB",
            epochs,
            s_map,
            b_map,
        )

        # 4. SmartBrush mask quality (IoU, Dice, entropy)
        s_map, b_map = OrderedDict(), OrderedDict()
        for metric in ("mask_IoU", "mask_Dice", "mask_entropy"):
            for step in steps_list[:1]:
                if ordered:
                    s_map[f"{metric} ({step}s)"] = _series(
                        [
                            _extract(
                                s,
                                primary_mode,
                                step,
                                metric,
                                require_valid_mask=False,
                            )
                            for s in ordered
                        ]
                    )
                for idx, bs in enumerate(baselines):
                    b_map[f"{_bname(bs, idx)} {metric} ({step}s)"] = _extract(
                        bs,
                        primary_mode,
                        step,
                        metric,
                        require_valid_mask=False,
                    )
        self._plot_group(
            "mask",
            "Offline Eval: SmartBrush Mask (IoU/Dice up, Entropy down)",
            "score",
            epochs,
            s_map,
            b_map,
        )

        # 5. Temporal consistency (Tier 1 temporal MAE + Tier 2 E_warp / tLP)
        s_map, b_map = OrderedDict(), OrderedDict()
        for step in steps_list:
            if ordered:
                s_map[f"temporal_MAE ({step}s)"] = _series(
                    [
                        _extract(s, primary_mode, step, "temporal_difference_MAE")
                        for s in ordered
                    ]
                )
            for idx, bs in enumerate(baselines):
                b_map[f"{_bname(bs, idx)} temporal_MAE ({step}s)"] = _extract(
                    bs, primary_mode, step, "temporal_difference_MAE"
                )
        for t2_key in ("E_warp", "tLP"):
            if ordered:
                s_map[f"tier2_{t2_key}"] = _series(
                    [(s.get("tier2") or {}).get(t2_key) for s in ordered]
                )
            for idx, bs in enumerate(baselines):
                if isinstance(bs.get("tier2"), dict):
                    b_map[f"{_bname(bs, idx)} tier2_{t2_key}"] = bs["tier2"].get(t2_key)
        self._plot_group(
            "temporal",
            "Offline Eval: Temporal Consistency (lower better)",
            "error",
            epochs,
            s_map,
            b_map,
        )

        # 6. Fixed visual sample comparison grid
        if sample_strips:
            grid = np.concatenate(sample_strips, axis=0)
            self.vis.image(
                np.transpose(grid, (2, 0, 1)),
                win=f"{self.win_prefix}_samples",
                opts={
                    "title": sample_title
                    or "Offline Eval Samples (GT | Input | CoarseMask | Preds | PredMask)"
                },
            )
