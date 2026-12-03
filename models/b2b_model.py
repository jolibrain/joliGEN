import copy
import hashlib
import math
import os
import random
import warnings

import torch
import torchvision.transforms as T
import tqdm
from torch import nn

from util.network_group import NetworkGroup
from util.iter_calculator import IterCalculator
from models.modules.diffusion_utils import rearrange_5dto4d_bf, rearrange_4dto5d_bf

from util.mask_generation import random_edge_mask

from . import diffusion_networks
from .base_diffusion_model import BaseDiffusionModel
from .b2b_refiner_training import (
    B2BRefinerTrainingMixin,
    add_refiner_options,
    validate_refiner_options,
)
from .modules.loss import MultiScaleDiffusionLoss
from piq import DISTS, LPIPS
from torchvision.ops import masks_to_boxes
import torch.nn.functional as F
from data.base_dataset import transform_object_reference_images
from data.online_creation import (
    MASK_PRECISION_DILATED,
    MASK_PRECISION_EXACT,
    randomize_instance_mask,
)
from util.b2b_context import (
    B2B_VIDEO_BACKBONES,
    VALID_B2B_GLOBAL_CONTEXT_MODES,
    b2b_global_context_enabled,
    b2b_global_context_mode_from_opt,
    b2b_global_context_tokens_enabled,
)

class B2BModel(B2BRefinerTrainingMixin, BaseDiffusionModel):
    @staticmethod
    def _b2b_generation_visual_names(denoise_timesteps, mask_prediction):
        names = ["gt_image_", "y_t_"]
        if mask_prediction:
            names.extend(["augmented_mask_", "target_mask_"])
        else:
            names.append("mask_")
        for steps in denoise_timesteps:
            names.append(f"output_{steps}_steps_")
            if mask_prediction:
                names.append(f"predicted_mask_{steps}_steps_")
        return names

    @staticmethod
    def _b2b_mask_visual_tensor(mask):
        """Convert a class-valued mask to a black/white RGB visual tensor."""
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        if mask.ndim != 4:
            raise RuntimeError(
                f"Expected a mask visual with rank 3 or 4, got {tuple(mask.shape)}"
            )
        mask = (mask > 0).to(dtype=torch.float32)
        if mask.shape[1] == 1:
            mask = mask.repeat(1, 3, 1, 1)
        return mask * 2.0 - 1.0

    @staticmethod
    def _b2b_class_mask_visual_tensor(mask):
        """Keep semantic class IDs intact for palette-based visualization."""
        if mask.ndim == 4 and mask.shape[0] == 1:
            return mask.squeeze(0)
        if mask.ndim == 3:
            return mask
        raise RuntimeError(
            "Expected one class-mask visual with shape [1,1,H,W] or [1,H,W], "
            f"got {tuple(mask.shape)}"
        )

    def _b2b_visual_mask_tensor(self, name, mask):
        if name in {"mask_", "augmented_mask_"}:
            return self._b2b_class_mask_visual_tensor(mask)
        return self._b2b_mask_visual_tensor(mask)

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        # Base diffusion options
        parser = BaseDiffusionModel.modify_commandline_options(
            parser, is_train=is_train
        )
        parser = add_refiner_options(parser)

        # -------------------------
        # B2B diffusion parameters
        # -------------------------

        parser.add_argument(
            "--alg_b2b_minsnr",
            action="store_true",
            help="use min-SNR weighting",
        )
        parser.add_argument(
            "--alg_b2b_autoregressive",
            action="store_true",
            help="Autoregressive training: each batch is with one GT and the other is noisy image ",
        )
        parser.add_argument(
            "--alg_b2b_use_gt_prob",
            type=float,
            default=0.1,
            help="Probability of selecting a sample to use a GT frame in autoregressive B2B training.",
        )
        parser.add_argument(
            "--alg_b2b_reference_mask_precision_probs",
            type=float,
            nargs="+",
            default=[0.5, 0.5],
            metavar="P",
            help=(
                "Sampling probabilities for exact and dilated masks on the "
                "teacher-forced autoregressive reference frame."
            ),
        )
        parser.add_argument(
            "--alg_b2b_mask_as_channel",
            action="store_true",
            help="Concatenate the inpainting mask as an additional input channel in B2B.",
        )
        parser.add_argument(
            "--alg_b2b_mask_size_conditioning",
            action="store_true",
            help=(
                "Condition JiT/JiTViD B2B denoisers on normalized mask bbox "
                "geometry (center, size, area, aspect)."
            ),
        )
        parser.add_argument(
            "--alg_b2b_mask_prediction",
            action="store_true",
            help=("Jointly predict the target instance mask during B2B inpainting."),
        )
        parser.add_argument(
            "--alg_b2b_apply_predicted_mask",
            action="store_true",
            help=(
                "At inference only, composite generated pixels with the predicted "
                "mask instead of the coarse input mask. Disabled by default."
            ),
        )
        parser.add_argument(
            "--alg_b2b_use_predicted_mask_during_denoising",
            action="store_true",
            help=(
                "At inference only, feed each completed denoising interval's "
                "predicted mask into the following interval. Disabled by default."
            ),
        )
        parser.add_argument(
            "--alg_b2b_mask_prediction_threshold",
            type=float,
            default=0.5,
            help="Probability threshold for the final predicted inpainting mask.",
        )
        parser.add_argument(
            "--alg_b2b_mask_prediction_dilation",
            type=int,
            default=3,
            help="Predicted-mask dilation radius in model pixels.",
        )
        parser.add_argument(
            "--alg_b2b_temporal_frame_step_conditioning",
            action="store_true",
            help=(
                "Condition JiTViD B2B denoisers on the raw temporal frame stride "
                "used to build each video sample."
            ),
        )
        parser.add_argument(
            "--alg_b2b_global_context_conditioning",
            action="store_true",
            help=(
                "Condition JiTViD B2B denoisers on masked full-frame context "
                "encoded by a small CNN. Deprecated compatibility alias for "
                "--alg_b2b_global_context_mode adaln."
            ),
        )
        parser.add_argument(
            "--alg_b2b_global_context_mode",
            choices=VALID_B2B_GLOBAL_CONTEXT_MODES,
            default="none",
            help=(
                "Global context conditioning mode for JiTViD B2B. "
                "'adaln' uses the legacy small-CNN AdaLN path, 'tokens' inserts "
                "global context ViT prefix tokens, and 'both' enables both paths."
            ),
        )
        parser.add_argument(
            "--alg_b2b_global_context_size",
            type=int,
            default=128,
            help="Square input size for the masked full-frame B2B context encoder.",
        )
        parser.add_argument(
            "--alg_b2b_object_ref_paths",
            type=str,
            nargs="*",
            default=[],
            help=(
                "Static object reference image paths. Providing one or more paths "
                "enables object-reference token conditioning for vit_vid B2B."
            ),
        )
        parser.add_argument(
            "--alg_b2b_object_ref_size",
            type=int,
            default=64,
            help=(
                "Square padded input size for object-reference token conditioning. "
                "Must be divisible by the ViT patch size."
            ),
        )
        parser.add_argument(
            "--alg_b2b_multi_dataset_class_conditioning",
            action="store_true",
            help=(
                "Use multi_dataset dataset_index as the ViT class-token "
                "conditioning label instead of object class labels."
            ),
        )
        parser.add_argument(
            "--alg_b2b_force_class_token",
            type=int,
            default=-1,
            help=(
                "Force every B2B sample to use this ViT class-token label. "
                "Use -1 to keep dataset/object-label behavior."
            ),
        )
        parser.add_argument(
            "--alg_b2b_denoise_timesteps",
            type=int,
            nargs="+",
            default=[50],
            help="One or more denoising step counts to evaluate at inference (positive integers)",
        )
        parser.add_argument(
            "--alg_b2b_noise_scale",
            type=float,
            default=-1.0,
            help="Noise scale for B2B. Use <=0 for automatic JiT-like defaults (1.0 at <=256px, else 2.0).",
        )
        parser.add_argument(
            "--alg_b2b_P_mean",
            type=float,
            default=-0.8,
            help="Mean of the logistic-normal timestep distribution used at B2B training time.",
        )
        parser.add_argument(
            "--alg_b2b_P_std",
            type=float,
            default=0.8,
            help="Std of the logistic-normal timestep distribution used at B2B training time.",
        )
        parser.add_argument(
            "--alg_b2b_timestep_uniform_mix_prob",
            type=float,
            default=0.1,
            help=(
                "Probability of replacing a logistic-normal B2B training timestep "
                "with a uniform sample in [0, 1]."
            ),
        )
        parser.add_argument(
            "--alg_b2b_t_eps",
            type=float,
            default=5e-2,
            help="Minimum clamp value for (1-t) in velocity conversion v=(x_pred-x)/(1-t).",
        )
        parser.add_argument(
            "--alg_b2b_cfg_scale",
            type=float,
            default=1.0,
            help="Classifier-free guidance scale used at B2B inference time.",
        )
        parser.add_argument(
            "--alg_b2b_clip_denoised",
            action="store_true",
            help="Clip B2B denoised states to [-1, 1] during sampling (disabled by default to match JiT).",
        )
        parser.add_argument(
            "--alg_b2b_disable_inference_clipping",
            action="store_true",
            help="Disable inference-time denominator clipping in v=(x_pred-x)/(1-t), i.e. use raw (1-t) at sampling.",
        )

        # -------------------------
        # Perceptual losses
        # -------------------------
        parser.add_argument(
            "--alg_b2b_perceptual_loss",
            type=str,
            nargs="*",
            default=[""],
            choices=["", "LPIPS", "DISTS"],
            help="Optional perceptual losses",
        )

        parser.add_argument(
            "--alg_b2b_lambda_perceptual",
            type=float,
            default=1.0,
            help="Weight for perceptual loss",
        )

        parser.add_argument(
            "--alg_b2b_dists_mean",
            type=float,
            nargs="*",
            default=[0.485, 0.456, 0.406],
            help="Mean normalization for DISTS",
        )

        parser.add_argument(
            "--alg_b2b_dists_std",
            type=float,
            nargs="*",
            default=[0.229, 0.224, 0.225],
            help="Std normalization for DISTS",
        )

        # -------------------------
        # Evaluation options
        # -------------------------
        parser.add_argument(
            "--alg_b2b_metric_mask",
            action="store_true",
            help="Evaluate B2B PSNR over the exact input mask instead of the full crop",
        )

        if is_train:
            parser = B2BModel.modify_commandline_options_train(parser)

        return parser

    @staticmethod
    def modify_commandline_options_train(parser):
        parser = BaseDiffusionModel.modify_commandline_options_train(parser)

        parser.add_argument(
            "--alg_b2b_loss",
            type=str,
            default="MSE",
            choices=["L1", "MSE", "pseudo_huber", "multiscale_L1", "multiscale_MSE"],
            help="Loss type for B2B denoising",
        )
        parser.add_argument(
            "--alg_b2b_loss_masked_region_only",
            action="store_true",
            help="Normalize B2B loss over masked pixels only (instead of all image pixels).",
        )
        parser.add_argument(
            "--alg_b2b_lambda_ref_copy",
            type=float,
            default=0.0,
            help=(
                "Weight for an image-space copy loss on autoregressive B2B "
                "reference frames before mask projection. 0 disables it."
            ),
        )
        parser.add_argument(
            "--alg_b2b_lambda_mask",
            type=float,
            default=0.01,
            help="Weight of the joint instance-mask prediction loss.",
        )
        parser.add_argument(
            "--alg_b2b_mask_bce_weight",
            type=float,
            default=1.0,
            help="BCE contribution to the B2B mask prediction loss.",
        )
        parser.add_argument(
            "--alg_b2b_mask_dice_weight",
            type=float,
            default=1.0,
            help="Dice contribution to the B2B mask prediction loss.",
        )
        parser.add_argument(
            "--alg_b2b_ref_degrade_prob",
            type=float,
            default=0.0,
            help=(
                "Probability of adding Gaussian noise to selected autoregressive "
                "reference frames in the model input."
            ),
        )
        parser.add_argument(
            "--alg_b2b_ref_degrade_noise_std",
            type=float,
            default=0.05,
            help="Gaussian noise std for degraded autoregressive reference frames.",
        )
        parser.add_argument(
            "--alg_b2b_lora",
            action="store_true",
            help=(
                "Train B2B JiT/JiTViD with PEFT LoRA adapters while saving merged "
                "full checkpoints."
            ),
        )
        parser.add_argument(
            "--alg_b2b_lora_rank",
            type=int,
            default=8,
            help="LoRA rank for B2B JiT/JiTViD finetuning.",
        )
        parser.add_argument(
            "--alg_b2b_lora_alpha",
            type=int,
            default=16,
            help="LoRA alpha scaling for B2B JiT/JiTViD finetuning.",
        )
        parser.add_argument(
            "--alg_b2b_lora_dropout",
            type=float,
            default=0.05,
            help="LoRA dropout for B2B JiT/JiTViD finetuning.",
        )
        parser.add_argument(
            "--alg_b2b_lora_target_modules",
            type=str,
            nargs="+",
            default=["attn.qkv", "attn.proj", "mlp.w12", "mlp.w3"],
            help=(
                "Module suffixes targeted by B2B LoRA. Defaults to attention and "
                "MLP projections in JiT/JiTViD blocks."
            ),
        )

        return parser

    @staticmethod
    def after_parse(opt):
        validate_refiner_options(opt)
        if getattr(opt, "G_vit_vid_ujit_detail", False):
            if getattr(opt, "alg_b2b_lora", False) or getattr(
                opt, "alg_b2b_convrefiner_finetune", False
            ):
                raise ValueError(
                    "The U-JiT fine-tuning schedule trains full weights and requires LoRA and ConvRefiner fine-tuning disabled"
                )
            if getattr(opt, "train_finetune", False):
                raise ValueError(
                    "U-JiT requires strict checkpoint loading. Disable train_finetune and use the converted checkpoint."
                )
        if getattr(opt, "G_netG", "") == "ujit_vid":
            if getattr(opt, "G_vit_vid_motion_every", 0):
                raise ValueError(
                    "ujit_vid uses joint attention; set G_vit_vid_motion_every=0"
                )
            if getattr(opt, "data_temporal_number_frames", 2) not in (1, 2):
                raise ValueError("ujit_vid supports one or two frames")
            if getattr(opt, "train_finetune", False):
                raise ValueError(
                    "Use a scratch run or a strict ujit_vid checkpoint resume"
                )
        steps = getattr(opt, "alg_b2b_denoise_timesteps", [50])
        if isinstance(steps, int):
            steps = [steps]

        if len(steps) == 0:
            raise ValueError(
                "--alg_b2b_denoise_timesteps must contain at least one value"
            )

        if any(step <= 0 for step in steps):
            raise ValueError(
                "--alg_b2b_denoise_timesteps values must be positive integers"
            )

        p_std = getattr(opt, "alg_b2b_P_std", 0.8)
        if p_std <= 0:
            raise ValueError("--alg_b2b_P_std must be > 0")

        uniform_mix_prob = getattr(opt, "alg_b2b_timestep_uniform_mix_prob", 0.1)
        if not (0.0 <= uniform_mix_prob <= 1.0):
            raise ValueError("--alg_b2b_timestep_uniform_mix_prob must be in [0, 1]")

        t_eps = getattr(opt, "alg_b2b_t_eps", 5e-2)
        if t_eps <= 0:
            raise ValueError("--alg_b2b_t_eps must be > 0")
        if t_eps >= 1:
            raise ValueError("--alg_b2b_t_eps must be < 1")

        use_gt_prob = getattr(opt, "alg_b2b_use_gt_prob", 0.1)
        if not (0.0 <= use_gt_prob <= 1.0):
            raise ValueError("--alg_b2b_use_gt_prob must be in [0, 1]")

        reference_mask_probs = list(
            getattr(opt, "alg_b2b_reference_mask_precision_probs", [0.5, 0.5])
        )
        if (
            len(reference_mask_probs) != 2
            or any(prob < 0 for prob in reference_mask_probs)
            or sum(reference_mask_probs) <= 0
        ):
            raise ValueError(
                "--alg_b2b_reference_mask_precision_probs requires two "
                "non-negative values with a positive sum"
            )

        if (
            getattr(opt, "alg_b2b_multi_dataset_class_conditioning", False)
            and getattr(opt, "data_dataset_mode", "") != "multi_dataset"
        ):
            raise ValueError(
                "--alg_b2b_multi_dataset_class_conditioning requires "
                "--data_dataset_mode multi_dataset"
            )

        if getattr(opt, "alg_b2b_mask_size_conditioning", False) and getattr(
            opt, "G_netG", ""
        ) not in ("vit", *B2B_VIDEO_BACKBONES):
            raise ValueError(
                "--alg_b2b_mask_size_conditioning requires a B2B transformer backbone"
            )
        if getattr(opt, "alg_b2b_mask_prediction", False):
            if getattr(opt, "G_netG", "") not in ("vit", *B2B_VIDEO_BACKBONES):
                raise ValueError(
                    "--alg_b2b_mask_prediction requires a B2B transformer backbone"
                )
            if getattr(opt, "alg_diffusion_task", "") != "inpainting":
                raise ValueError(
                    "--alg_b2b_mask_prediction requires --alg_diffusion_task inpainting"
                )
            if not getattr(opt, "alg_b2b_mask_as_channel", False):
                raise ValueError(
                    "--alg_b2b_mask_prediction requires --alg_b2b_mask_as_channel"
                )
            threshold = float(getattr(opt, "alg_b2b_mask_prediction_threshold", 0.5))
            if not 0.0 < threshold < 1.0:
                raise ValueError(
                    "--alg_b2b_mask_prediction_threshold must be in (0, 1)"
                )
            if int(getattr(opt, "alg_b2b_mask_prediction_dilation", 3)) < 0:
                raise ValueError("--alg_b2b_mask_prediction_dilation must be >= 0")
            probs = list(
                getattr(
                    opt, "data_online_creation_mask_precision_probs", [0.2, 0.3, 0.5]
                )
            )
            if len(probs) != 3 or any(prob < 0 for prob in probs) or sum(probs) <= 0:
                raise ValueError(
                    "--data_online_creation_mask_precision_probs requires three "
                    "non-negative values with a positive sum"
                )
            if (
                float(getattr(opt, "data_online_creation_mask_dilate_ratio_max", 0.25))
                < 0
            ):
                raise ValueError(
                    "--data_online_creation_mask_dilate_ratio_max must be >= 0"
                )
            if (
                float(
                    getattr(
                        opt,
                        "data_online_creation_mask_bbox_margin_ratio_max",
                        0.5,
                    )
                )
                < 0
            ):
                raise ValueError(
                    "--data_online_creation_mask_bbox_margin_ratio_max must be >= 0"
                )
            if getattr(opt, "data_inverted_mask", False):
                raise ValueError(
                    "--alg_b2b_mask_prediction does not support --data_inverted_mask"
                )
        elif getattr(opt, "alg_b2b_apply_predicted_mask", False) or getattr(
            opt, "alg_b2b_use_predicted_mask_during_denoising", False
        ):
            raise ValueError(
                "predicted-mask inference options require --alg_b2b_mask_prediction"
            )
        forced_class_token = int(getattr(opt, "alg_b2b_force_class_token", -1))
        if forced_class_token < -1:
            raise ValueError("--alg_b2b_force_class_token must be -1 or >= 0")
        if forced_class_token >= 0:
            if getattr(opt, "G_netG", "") not in ("vit", *B2B_VIDEO_BACKBONES):
                raise ValueError(
                    "--alg_b2b_force_class_token requires a B2B transformer backbone"
                )
            num_classes = int(getattr(opt, "G_vit_num_classes", 1))
            if forced_class_token >= num_classes:
                raise ValueError(
                    "--alg_b2b_force_class_token must be < --G_vit_num_classes"
                )
        if getattr(opt, "alg_b2b_temporal_frame_step_conditioning", False):
            if getattr(opt, "G_netG", "") not in B2B_VIDEO_BACKBONES:
                raise ValueError(
                    "--alg_b2b_temporal_frame_step_conditioning is only supported "
                    "with a B2B video transformer"
                )
            if int(getattr(opt, "data_temporal_number_frames", 1)) < 2:
                raise ValueError(
                    "--alg_b2b_temporal_frame_step_conditioning requires "
                    "--data_temporal_number_frames >= 2"
                )
        global_context_mode = b2b_global_context_mode_from_opt(opt)
        opt.alg_b2b_global_context_mode = global_context_mode
        opt.alg_b2b_global_context_conditioning = b2b_global_context_enabled(
            global_context_mode
        )
        if b2b_global_context_enabled(global_context_mode):
            if getattr(opt, "G_netG", "") not in B2B_VIDEO_BACKBONES:
                raise ValueError(
                    "--alg_b2b_global_context_mode/"
                    "--alg_b2b_global_context_conditioning is only supported "
                    "with a B2B video transformer"
                )
            if getattr(opt, "alg_b2b_global_context_size", 128) <= 0:
                raise ValueError("--alg_b2b_global_context_size must be > 0")
            if b2b_global_context_tokens_enabled(global_context_mode):
                patch_size = (
                    16
                    if opt.G_netG == "ujit_vid"
                    else int(getattr(opt, "G_vit_patch_size", 16))
                )
                if int(getattr(opt, "alg_b2b_global_context_size", 128)) % patch_size:
                    raise ValueError(
                        "--alg_b2b_global_context_size must be divisible by "
                        "--G_vit_patch_size for token global context conditioning"
                    )
            if getattr(opt, "dataaug_affine", 0):
                raise ValueError(
                    "--alg_b2b_global_context_mode does not support dataaug_affine"
                )

        object_ref_paths = getattr(opt, "alg_b2b_object_ref_paths", []) or []
        if object_ref_paths:
            if getattr(opt, "G_netG", "") not in B2B_VIDEO_BACKBONES:
                raise ValueError(
                    "--alg_b2b_object_ref_paths is only supported with a B2B video transformer"
                )
            object_ref_size = int(getattr(opt, "alg_b2b_object_ref_size", 64))
            if object_ref_size <= 0:
                raise ValueError("--alg_b2b_object_ref_size must be > 0")
            patch_size = (
                16
                if opt.G_netG == "ujit_vid"
                else int(getattr(opt, "G_vit_patch_size", 16))
            )
            if object_ref_size % patch_size != 0:
                raise ValueError(
                    "--alg_b2b_object_ref_size must be divisible by --G_vit_patch_size"
                )

        if getattr(opt, "G_vit_vid_motion_every", 0) < 0:
            raise ValueError("--G_vit_vid_motion_every must be >= 0")

        if getattr(opt, "alg_b2b_lambda_ref_copy", 0.0) < 0:
            raise ValueError("--alg_b2b_lambda_ref_copy must be >= 0")
        for name in (
            "alg_b2b_lambda_mask",
            "alg_b2b_mask_bce_weight",
            "alg_b2b_mask_dice_weight",
        ):
            if getattr(opt, name, 0.0) < 0:
                raise ValueError(f"--{name} must be >= 0")
        ref_degrade_prob = getattr(opt, "alg_b2b_ref_degrade_prob", 0.0)
        if not (0.0 <= ref_degrade_prob <= 1.0):
            raise ValueError("--alg_b2b_ref_degrade_prob must be in [0, 1]")
        if getattr(opt, "alg_b2b_ref_degrade_noise_std", 0.05) < 0:
            raise ValueError("--alg_b2b_ref_degrade_noise_std must be >= 0")

        if getattr(opt, "alg_b2b_lora", False) and getattr(opt, "isTrain", False):
            if getattr(opt, "G_netG", "") not in ["vit", "vit_vid"]:
                raise ValueError(
                    "--alg_b2b_lora is only supported with vit/vit_vid B2B"
                )
            if getattr(opt, "alg_b2b_lora_rank", 8) <= 0:
                raise ValueError("--alg_b2b_lora_rank must be > 0")
            if getattr(opt, "alg_b2b_lora_alpha", 16) <= 0:
                raise ValueError("--alg_b2b_lora_alpha must be > 0")
            lora_dropout = getattr(opt, "alg_b2b_lora_dropout", 0.05)
            if not (0.0 <= lora_dropout < 1.0):
                raise ValueError("--alg_b2b_lora_dropout must be in [0, 1)")
            lora_targets = getattr(opt, "alg_b2b_lora_target_modules", [])
            if not lora_targets or any(not target for target in lora_targets):
                raise ValueError(
                    "--alg_b2b_lora_target_modules must contain at least one module"
                )

        opt.alg_b2b_denoise_timesteps = steps
        return opt

    def __init__(self, opt, rank):
        super().__init__(opt, rank)

        self.task = self.opt.alg_diffusion_task

        if opt.isTrain:
            batch_size = self.opt.train_batch_size
        else:
            batch_size = self.opt.test_batch_size

        if (
            self.opt.alg_diffusion_cond_embed != ""
            and self.opt.alg_diffusion_generate_per_class
        ):
            self.nb_classes_inference = (
                max(self.opt.f_s_semantic_nclasses, self.opt.cls_semantic_nclasses) - 1
            )

        # Visuals
        visual_outputs = []
        if (
            self.opt.alg_diffusion_cond_embed != ""
            and self.opt.alg_diffusion_generate_per_class
        ):
            for i in range(self.nb_classes_inference):
                self.gen_visual_names.append("output_" + str(i + 1) + "_")
        elif self.opt.model_type == "b2b":
            self.gen_visual_names = self._b2b_generation_visual_names(
                self.opt.alg_b2b_denoise_timesteps,
                self.opt.alg_b2b_mask_prediction,
            )

        else:
            self.gen_visual_names.append("output_")

        if opt.alg_diffusion_cond_image_creation != "y_t":
            self.gen_visual_names.append("cond_image_")
        if self.opt.alg_diffusion_cond_image_creation == "previous_frame":
            self.gen_visual_names.insert(0, "previous_frame_")

        if self.opt.G_netG in B2B_VIDEO_BACKBONES:
            max_visual_outputs = batch_size * self.opt.data_temporal_number_frames
            for k in range(max_visual_outputs):
                self.visual_names.append(
                    [temp + str(k) for temp in self.gen_visual_names]
                )
        else:
            for k in range(self.opt.train_batch_size):
                self.visual_names.append(
                    [temp + str(k) for temp in self.gen_visual_names]
                )
            self.visual_names.append(visual_outputs)

        # Define network
        if getattr(opt, "G_dropout", 0):
            warnings.warn(
                "B2B forces generator dropout to 0. Ignoring non-zero --G_dropout."
            )
        opt.G_dropout = 0.0
        opt.alg_palette_sampling_method = ""
        opt.alg_diffusion_cond_embed = opt.alg_diffusion_cond_image_creation
        opt.alg_diffusion_cond_embed_dim = 256
        self.netG_A = diffusion_networks.define_G(opt=opt, **vars(opt)).to(self.device)
        self.object_refs = self._load_b2b_object_references()
        self._apply_b2b_lora()
        if opt.isTrain:
            self.netG_A.current_t = max(self.netG_A.current_t, opt.total_iters)
        else:
            self.netG_A.current_t = 0  # placeholder
        print("Setting B2B current_iter to", self.netG_A.current_t)

        self.model_names = ["G_A"]
        self.model_names_export = ["G_A"]

        G_models = ["G_A"]
        G_parameters = self._iter_trainable_generator_parameters()

        # Define optimizer
        if opt.isTrain:
            if getattr(opt, "G_vit_vid_ujit_detail", False):
                detail = self.netG_A.b2b_model.detail
                detail_params = set(detail.parameters())
                G_parameters = [
                    {"params": list(detail.parameters())},
                    {
                        "params": [p for p in G_parameters if p not in detail_params],
                        "lr": opt.train_G_lr * 0.1,
                    },
                ]
            self.optimizer_G = opt.optim(
                opt,
                G_parameters,
                lr=opt.train_G_lr,
                betas=(opt.train_beta1, opt.train_beta2),
                weight_decay=opt.train_optim_weight_decay,
                eps=opt.train_optim_eps,
            )
            if getattr(opt, "G_vit_vid_ujit_detail", False):
                self.optimizer_G.register_step_pre_hook(self._warmup_detail)
                self.optimizer_G.register_step_post_hook(self._count_detail_update)
            self.optimizers.append(self.optimizer_G)

        # Define loss functions
        losses_G = ["G_tot"]
        if self.opt.alg_b2b_mask_prediction:
            losses_G.extend(["G_mask", "G_mask_bce", "G_mask_dice"])

        if "multiscale" in self.opt.alg_b2b_loss:
            img_size = self.opt.data_crop_size
            img_size_log = math.floor(math.log2(img_size))
            min_size = 32
            min_size_log = math.floor(math.log2(min_size))

            scales = []
            for k in range(min_size_log, img_size_log + 1):
                scales.append(2**k)
                losses_G.append("G_" + str(2**k))
            losses_G.append("G_" + str(img_size))

            self.loss_fn = MultiScaleDiffusionLoss(
                self.opt.alg_b2b_loss,
                img_size=self.opt.data_crop_size,
                scales=scales,
            )
        elif self.opt.alg_b2b_loss == "MSE":
            self.loss_fn = torch.nn.MSELoss()
        elif self.opt.alg_b2b_loss == "L1":
            self.loss_fn = torch.nn.L1Loss()
        elif self.opt.alg_b2b_loss == "pseudo_huber":
            self.loss_fn = self._pseudo_huber_loss

        self.loss_names_G = losses_G
        self.loss_names = self.loss_names_G

        # Make group
        self.networks_groups = []

        losses_backward = ["loss_G_tot"]
        self.group_G = NetworkGroup(
            networks_to_optimize=G_models,
            forward_functions=[],
            backward_functions=["compute_b2b_loss"],
            loss_names_list=["loss_names_G"],
            optimizer=["optimizer_G"],
            loss_backward=losses_backward,
            networks_to_ema=G_models,
        )
        self.networks_groups.append(self.group_G)

        losses_G = []
        if opt.alg_b2b_perceptual_loss != [""]:
            losses_G += ["G_perceptual"]
        if getattr(opt, "alg_b2b_lambda_ref_copy", 0.0) > 0:
            losses_G += ["G_ref_copy"]
        self.loss_names_G += losses_G
        self.loss_names = self.loss_names_G.copy()

        # perceptual losses
        if "LPIPS" in self.opt.alg_b2b_perceptual_loss:
            self.criterionLPIPS = LPIPS().to(self.device)
        if "DISTS" in self.opt.alg_b2b_perceptual_loss:
            self.criterionDISTS = DISTS(
                mean=self.opt.alg_b2b_dists_mean, std=self.opt.alg_b2b_dists_std
            ).to(self.device)
        self._init_refiner_training()
        self.iter_calculator_init()

    def _warmup_detail(self, optimizer, args, kwargs):
        detail = self._unwrap_net(self.netG_A).b2b_model.detail
        if detail.training_updates.item() < self.opt.ujit_warmup_updates:
            # Discard after DDP reduction and accumulation. Optimizers skip both
            # momentum and weight decay for parameters without a gradient.
            for parameter in optimizer.param_groups[1]["params"]:
                parameter.grad = None

    def _count_detail_update(self, optimizer, args, kwargs):
        self._unwrap_net(self.netG_A).b2b_model.detail.training_updates.add_(1)

    def _should_apply_b2b_lora(self):
        return bool(getattr(self.opt, "alg_b2b_lora", False)) and bool(
            getattr(self.opt, "isTrain", False)
        )

    def _apply_b2b_lora(self):
        if not self._should_apply_b2b_lora():
            return
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "--alg_b2b_lora requires the peft package to be installed"
            ) from exc

        config = LoraConfig(
            r=self.opt.alg_b2b_lora_rank,
            lora_alpha=self.opt.alg_b2b_lora_alpha,
            lora_dropout=self.opt.alg_b2b_lora_dropout,
            target_modules=list(self.opt.alg_b2b_lora_target_modules),
            bias="none",
        )
        self.netG_A.b2b_model = get_peft_model(self.netG_A.b2b_model, config)
        self.netG_A.b2b_lora_enabled = True
        self._set_b2b_lora_trainability(self.netG_A)

    def _unwrap_net(self, net):
        if hasattr(net, "module"):
            return net.module
        return net

    def _set_b2b_lora_trainability(self, net=None):
        if not self._should_apply_b2b_lora():
            return
        if net is None:
            net = self.netG_A
        net = self._unwrap_net(net)
        for param in net.parameters():
            param.requires_grad = False
        trainable = []
        for name, param in net.named_parameters():
            is_mask_module = any(
                module_name in name
                for module_name in (
                    "mask_final_layer",
                    "mask_precision_mode_embedder",
                    "mask_precision_severity_embedder",
                )
            )
            if "lora_" in name or (self.opt.alg_b2b_mask_prediction and is_mask_module):
                param.requires_grad = True
                trainable.append(name)
        if not trainable:
            raise RuntimeError(
                "B2B LoRA is enabled but no LoRA parameters were found on netG_A"
            )

    def _iter_trainable_generator_parameters(self):
        if self._should_apply_b2b_lora():
            self._set_b2b_lora_trainability(self.netG_A)
        params = [param for param in self.netG_A.parameters() if param.requires_grad]
        if not params:
            raise RuntimeError("No trainable B2B generator parameters found")
        return params

    def parallelize(self, rank):
        if not self._should_apply_b2b_lora():
            super().parallelize(rank)
            return

        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, "net" + name).to(self.gpu_ids[rank])
                self._set_b2b_lora_trainability(net)
                net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
                self._set_b2b_lora_trainability(net)
                setattr(
                    self,
                    "net" + name,
                    torch.nn.parallel.DistributedDataParallel(
                        net, device_ids=[self.gpu_ids[rank]], broadcast_buffers=False
                    ),
                )

    def single_gpu(self):
        super().single_gpu()
        self._set_b2b_lora_trainability(self.netG_A)

    def _b2b_lora_target_modules(self):
        return list(getattr(self.opt, "alg_b2b_lora_target_modules", []))

    def _is_b2b_lora_target(self, module_path):
        return any(
            module_path.endswith(target) for target in self._b2b_lora_target_modules()
        )

    def _map_raw_b2b_key_to_lora_key(self, key):
        prefix = "b2b_model."
        if not key.startswith(prefix):
            return key

        rest = key[len(prefix) :]
        for suffix in [".weight", ".bias"]:
            if rest.endswith(suffix):
                module_path = rest[: -len(suffix)]
                if self._is_b2b_lora_target(module_path):
                    return (
                        "b2b_model.base_model.model."
                        + module_path
                        + ".base_layer"
                        + suffix
                    )
        return "b2b_model.base_model.model." + rest

    def _checkpoint_has_b2b_lora_keys(self, state_dict):
        return any(
            "base_model.model" in key or "base_layer" in key or "lora_" in key
            for key in state_dict.keys()
        )

    def _load_raw_b2b_checkpoint_into_lora(self, net, state_dict, name):
        model_dict = net.state_dict()
        mapped_state = {}
        skipped = []
        for key, value in state_dict.items():
            new_key = self._map_raw_b2b_key_to_lora_key(key)
            if new_key in model_dict and value.shape == model_dict[new_key].shape:
                mapped_state[new_key] = value
            else:
                skipped.append((key, new_key))

        self._adjust_positional_embeddings(mapped_state, model_dict, name)
        missing = set(model_dict.keys()) - set(mapped_state.keys())
        non_lora_missing = [key for key in missing if "lora_" not in key]

        print(
            f"\n===== B2B LoRA raw checkpoint load report for {name} =====",
            flush=True,
        )
        print(f"Model params keys: {len(model_dict)}")
        print(f"Checkpoint keys:   {len(state_dict)}")
        print(f"Mapped keys:       {len(mapped_state)}")
        print(f"Missing LoRA keys: {len(missing) - len(non_lora_missing)}")
        print(f"Missing base keys: {len(non_lora_missing)}")
        print(f"Skipped ckpt keys: {len(skipped)}")
        print("=====================================================\n")

        if self.opt.model_load_no_strictness and non_lora_missing:
            preview = "\n".join(sorted(non_lora_missing)[:20])
            raise RuntimeError(
                "Missing non-LoRA keys while loading raw B2B checkpoint into LoRA "
                f"model:\n{preview}"
            )
        net.load_state_dict(mapped_state, strict=False)

    def _merged_b2b_lora_state_dict(self, net):
        net = self._unwrap_net(net)
        net_to_save = copy.deepcopy(net).to("cpu")
        if hasattr(net_to_save.b2b_model, "merge_and_unload"):
            net_to_save.b2b_model = net_to_save.b2b_model.merge_and_unload()
        return net_to_save.state_dict()

    def save_networks(self, epoch):
        if not self._should_apply_b2b_lora():
            super().save_networks(epoch)
            return

        for name in self.model_names:
            if not isinstance(name, str):
                continue
            save_filename = "%s_net_%s.pth" % (epoch, name)
            save_path = os.path.join(self.save_dir, save_filename)
            net = getattr(self, "net" + name)
            torch.save(self._merged_b2b_lora_state_dict(net), save_path)

            if self.opt.train_G_ema:
                net_ema = getattr(self, "net" + name + "_ema", None)
                if net_ema is not None:
                    ema_save_filename = "%s_net_%s_ema.pth" % (epoch, name)
                    ema_save_path = os.path.join(self.save_dir, ema_save_filename)
                    torch.save(self._merged_b2b_lora_state_dict(net_ema), ema_save_path)

    def load_networks(self, epoch, load_dir=None):
        if (
            getattr(self.opt, "G_vit_vid_ujit_detail", False)
            or getattr(self.opt, "G_netG", "") == "ujit_vid"
        ):
            directory = load_dir or self.save_dir
            path = os.path.join(directory, f"{epoch}_net_G_A.pth")
            ema = os.path.join(directory, f"{epoch}_net_G_A_ema.pth")
            if not self.isTrain and self.opt.train_G_ema and os.path.isfile(ema):
                path = ema
            state = torch.load(path, map_location="cpu", weights_only=True)
            self._unwrap_net(self.netG_A).load_state_dict(
                state.get("_ema", state), strict=True
            )
            if self.isTrain and self.opt.train_G_ema:
                self.netG_A_ema = copy.deepcopy(self._unwrap_net(self.netG_A)).eval()
                if self.opt.train_continue and os.path.isfile(ema):
                    ema_state = torch.load(ema, map_location="cpu", weights_only=True)
                    self.netG_A_ema.load_state_dict(
                        ema_state.get("_ema", ema_state), strict=True
                    )
            print(f"Loaded complete U-JiT checkpoint {path}")
            return
        if not self._should_apply_b2b_lora():
            strict_option = self.opt.model_load_no_strictness
            if self.opt.alg_b2b_mask_prediction:
                # Existing B2B checkpoints do not contain the new precision
                # embeddings or mask head. They retain their zero initialization.
                self.opt.model_load_no_strictness = False
            try:
                super().load_networks(epoch, load_dir=load_dir)
            finally:
                self.opt.model_load_no_strictness = strict_option
            return

        if load_dir is None:
            load_dir = self.save_dir
        for name in self.model_names:
            if not isinstance(name, str):
                continue

            load_filename = "%s_net_%s.pth" % (epoch, name)
            load_path = os.path.join(load_dir, load_filename)
            print("loading the model from %s" % load_path)

            net = self._unwrap_net(getattr(self, "net" + name))
            state_dict = torch.load(load_path, map_location=str(self.device))
            if hasattr(state_dict, "_metadata"):
                del state_dict._metadata
            if isinstance(state_dict, dict) and "_ema" in state_dict:
                state_dict = state_dict["_ema"]

            if self._checkpoint_has_b2b_lora_keys(state_dict):
                net.load_state_dict(
                    state_dict, strict=self.opt.model_load_no_strictness
                )
                continue

            self._load_raw_b2b_checkpoint_into_lora(net, state_dict, name)

    def _adjust_positional_embeddings(self, loaded_state, model_state, net_name):
        super()._adjust_positional_embeddings(loaded_state, model_state, net_name)
        states = [loaded_state]
        if isinstance(loaded_state, dict) and isinstance(
            loaded_state.get("_ema"), dict
        ):
            super()._adjust_positional_embeddings(
                loaded_state["_ema"], model_state, net_name
            )
            states.append(loaded_state["_ema"])
        if not getattr(self.opt, "alg_b2b_mask_prediction", False):
            return
        for state in states:
            for key in list(state.keys()):
                if (
                    not key.endswith("x_embedder.proj1.weight")
                    or key not in model_state
                ):
                    continue
                source = state[key]
                target = model_state[key]
                if source.ndim != 4 or target.ndim != 4:
                    continue
                same_convolution = (
                    source.shape[0] == target.shape[0]
                    and source.shape[2:] == target.shape[2:]
                )
                if not same_convolution or source.shape[1] + 1 != target.shape[1]:
                    continue
                expanded = torch.zeros_like(target)
                expanded[:, -source.shape[1] :] = source.to(
                    device=expanded.device, dtype=expanded.dtype
                )
                state[key] = expanded
                print(
                    f"Expanded {key} from {source.shape[1]} to {target.shape[1]} "
                    f"input channels for {net_name}"
                )

    def _b2b_global_context_from_data(self, data):
        if not b2b_global_context_enabled(b2b_global_context_mode_from_opt(self.opt)):
            return None
        global_context = data.get("B_global_context", data.get("A_global_context"))
        if global_context is None:
            if getattr(self.opt, "isTrain", False):
                raise RuntimeError(
                    "--alg_b2b_global_context_conditioning requires "
                    "B_global_context or A_global_context from the dataset"
                )
            return None
        return global_context.to(self.device)

    def _b2b_temporal_frame_step_from_data(self, data):
        if not getattr(self.opt, "alg_b2b_temporal_frame_step_conditioning", False):
            return None

        frame_step = data.get(
            "temporal_frame_step",
            data.get("B_temporal_frame_step", data.get("A_temporal_frame_step")),
        )
        if frame_step is None:
            if getattr(self.opt, "isTrain", False):
                raise RuntimeError(
                    "--alg_b2b_temporal_frame_step_conditioning requires "
                    "temporal_frame_step from the dataset"
                )
            frame_step = torch.full(
                (self.batch_size,),
                int(getattr(self.opt, "data_temporal_frame_step", 1)),
                device=self.device,
                dtype=torch.float32,
            )
        elif not torch.is_tensor(frame_step):
            frame_step = torch.as_tensor(frame_step)

        frame_step = frame_step.to(device=self.device, dtype=torch.float32)
        if frame_step.ndim == 0:
            frame_step = frame_step.reshape(1).expand(self.batch_size)
        return frame_step

    def _load_b2b_object_references(self):
        paths = getattr(self.opt, "alg_b2b_object_ref_paths", []) or []
        if not paths:
            return None
        refs = transform_object_reference_images(
            list(paths), int(getattr(self.opt, "alg_b2b_object_ref_size", 64))
        )
        return refs.to(self.device)

    def set_input(self, data):
        if self.opt.G_netG == "ujit_vid" and data["A"].ndim == 4:
            data = dict(data)
            for field in (
                "A",
                "B",
                "B_label_mask",
                "B_source",
                "B_instance_mask",
                "B_mandatory_mask",
            ):
                if field in data:
                    data[field] = data[field].unsqueeze(1)
        self.global_context = self._b2b_global_context_from_data(data)
        if data["A"].ndim == 5 and self.opt.G_netG not in B2B_VIDEO_BACKBONES:
            self.previous_frame = data["A"].to(self.device)[:, 0]
            self.y_t = data["A"].to(self.device)[:, 1]
            self.gt_image = data["B"].to(self.device)[:, 1]
            self.previous_frame_mask = data["B_label_mask"].to(self.device)[:, 0]
            self.mask = data["B_label_mask"].to(self.device)[:, 1]
            if self.opt.alg_b2b_mask_prediction:
                self.source_image = data["B_source"].to(self.device)[:, 1]
                self.instance_mask = data["B_instance_mask"].to(self.device)[:, 1]
                self.mandatory_mask = data["B_mandatory_mask"].to(self.device)[:, 1]
                self.mask_precision_mode = data["B_mask_precision_mode"].to(
                    self.device
                )[:, 1]
                self.mask_precision_severity = data["B_mask_precision_severity"].to(
                    self.device
                )[:, 1]
                self.projection_mask = self.mask
                self.conditioning_mask = self.mask.clone()
                self.mask_loss_valid = torch.ones(
                    self.instance_mask.shape[0],
                    device=self.device,
                    dtype=torch.bool,
                )
        else:
            if self.task == "inpainting":
                # inpainting only
                self.y_t = data["A"].to(self.device)
                self.gt_image = data["B"].to(self.device)
                self.mask = data["B_label_mask"].to(self.device)
                if self.opt.alg_b2b_mask_prediction:
                    required = (
                        "B_source",
                        "B_instance_mask",
                        "B_mandatory_mask",
                        "B_mask_precision_mode",
                        "B_mask_precision_severity",
                    )
                    missing = [name for name in required if name not in data]
                    if missing:
                        raise RuntimeError(
                            "B2B mask prediction dataset fields are missing: "
                            + ", ".join(missing)
                        )
                    self.source_image = data["B_source"].to(self.device)
                    self.instance_mask = data["B_instance_mask"].to(self.device)
                    self.mandatory_mask = data["B_mandatory_mask"].to(self.device)
                    self.mask_precision_mode = data["B_mask_precision_mode"].to(
                        self.device
                    )
                    self.mask_precision_severity = data["B_mask_precision_severity"].to(
                        self.device
                    )
                    self.projection_mask = self.mask
                    self.conditioning_mask = self.mask.clone()
                    self.mask_loss_valid = torch.ones(
                        (
                            self.instance_mask.shape[:2]
                            if self.instance_mask.ndim == 5
                            else self.instance_mask.shape[:1]
                        ),
                        device=self.device,
                        dtype=torch.bool,
                    )
            elif self.task == "pix2pix":
                self.y_t = data["A"].to(self.device)
                self.gt_image = data["B"].to(self.device)
                self.mask = None

        if self.opt.alg_b2b_mask_prediction and self.gt_image.ndim == 5:
            self.mask_precision_mode = self._b2b_per_frame_precision_tensor(
                self.mask_precision_mode,
                self.gt_image.shape[0],
                self.gt_image.shape[1],
                torch.long,
                "mask_precision_mode",
            )
            self.mask_precision_severity = self._b2b_per_frame_precision_tensor(
                self.mask_precision_severity,
                self.gt_image.shape[0],
                self.gt_image.shape[1],
                torch.float32,
                "mask_precision_severity",
            )

        if self.opt.alg_diffusion_cond_image_creation == "y_t":
            if (
                self.opt.alg_b2b_autoregressive
                and self.opt.G_netG in B2B_VIDEO_BACKBONES
            ):
                B, T, C, H, W = self.gt_image.shape
                gt_image_mix = self.y_t.clone()

                # per-sample decision: True for ~P of samples in the batch
                use_gt = (
                    torch.rand((B,), device=self.device) < self.opt.alg_b2b_use_gt_prob
                )
                # SmartBrush windows are causal: frame 0 is always the previous
                # clean reference. Keep the legacy random-reference behavior for
                # B2B models without joint mask prediction.
                if self.opt.alg_b2b_mask_prediction:
                    idx = torch.zeros(B, dtype=torch.long, device=self.device)
                else:
                    idx = torch.randint(0, T, (B,), device=self.device)
                if self.opt.G_netG == "ujit_vid" and T == 1:
                    use_gt.zero_()  # Keep the singleton frame available for generation.
                self.use_gt = use_gt  # (B,) bool
                self.ref_idx = idx  # (B,) long, valid even if use_gt False
                if use_gt.any():
                    batch_idx = torch.arange(B, device=self.device)
                    sel = batch_idx[use_gt]  # selected samples only

                    # replace y_t frame by GT for selected samples
                    gt_image_mix[sel, idx[use_gt]] = self.gt_image[sel, idx[use_gt]]
                    if not self.opt.alg_b2b_mask_prediction:
                        gt_image_mix = self._degrade_b2b_reference_frames(
                            gt_image_mix, use_gt, idx
                        )
                    self.y_t = gt_image_mix

                    # mask: keep that GT frame clean (0), diffuse the rest (1)
                    mask_ar = torch.ones((B, T, 1, 1, 1), device=self.device)
                    mask_ar[sel, idx[use_gt]] = 0.0
                    self.mask = self.mask * mask_ar
                    if self.opt.alg_b2b_mask_prediction:
                        self.projection_mask = self.mask
                        self._set_b2b_reference_conditioning(sel)
                        self.mandatory_mask = self.mandatory_mask * mask_ar
                        self.mask_loss_valid[sel, 0] = False

                # else: nobody selected -> do nothing
        self._apply_b2b_diff_augment()
        if self.opt.alg_diffusion_cond_image_creation == "y_t":
            if self.opt.alg_b2b_mask_as_channel:
                if self.mask is None:
                    raise RuntimeError(
                        "--alg_b2b_mask_as_channel requires inpainting masks."
                    )
                conditioning_mask = getattr(self, "conditioning_mask", self.mask)
                self.cond_image = conditioning_mask.to(dtype=self.y_t.dtype)
            else:
                self.cond_image = None

        if self.opt.alg_b2b_mask_prediction:
            self.augmented_mask = self.conditioning_mask
            self.target_mask = self.instance_mask

        self.batch_size = self.y_t.shape[0]
        self.temporal_frame_step = self._b2b_temporal_frame_step_from_data(data)
        self.image_paths = data.get("A_img_paths", [])

        self.real_A = self.y_t
        self.real_B = self.gt_image
        self.num_classes = getattr(self.opt, "G_vit_num_classes", 1) if self.opt else 1

        self.label_cls = self._select_b2b_labels(data)

    def _default_b2b_labels(self):
        return torch.zeros(self.batch_size, dtype=torch.long, device=self.device)

    def _select_b2b_labels(self, data):
        forced_class_token = int(getattr(self.opt, "alg_b2b_force_class_token", -1))
        if forced_class_token >= 0:
            return torch.full(
                (self.batch_size,),
                forced_class_token,
                dtype=torch.long,
                device=self.device,
            )

        if getattr(self.opt, "alg_b2b_multi_dataset_class_conditioning", False):
            return self._prepare_b2b_dataset_labels(data.get("dataset_index"))

        label_cls = data.get("B_label_cls", data.get("A_label_cls"))
        return self._prepare_b2b_labels(label_cls)

    def _prepare_b2b_labels(self, labels):
        if labels is None:
            return self._default_b2b_labels()

        labels = labels.to(torch.long).to(self.device)
        is_video = self.y_t.ndim == 5
        if labels.ndim == 0:
            labels = labels.unsqueeze(0)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        if labels.ndim == 1:
            if labels.shape[0] != self.batch_size:
                raise RuntimeError(
                    f"Expected class labels batch dim {self.batch_size}, got {tuple(labels.shape)}"
                )
            return labels
        if labels.ndim == 2 and is_video:
            if labels.shape[0] != self.batch_size:
                raise RuntimeError(
                    f"Expected video class labels batch dim {self.batch_size}, got {tuple(labels.shape)}"
                )
            if labels.shape[1] != self.y_t.shape[1]:
                raise RuntimeError(
                    f"Expected per-frame class labels with {self.y_t.shape[1]} frames, got {tuple(labels.shape)}"
                )
            return labels
        if labels.ndim != 1:
            raise RuntimeError(
                f"Expected class labels with shape [B] or [B, F] for video, got {tuple(labels.shape)}"
            )
        return labels

    def _prepare_b2b_dataset_labels(self, labels):
        if labels is None:
            raise RuntimeError(
                "--alg_b2b_multi_dataset_class_conditioning requires "
                "multi_dataset samples with dataset_index"
            )

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        labels = self._prepare_b2b_labels(labels)
        if torch.any(labels < 0) or torch.any(labels >= self.num_classes):
            raise RuntimeError(
                "multi_dataset dataset_index labels must be in "
                f"[0, G_vit_num_classes - 1], got min={labels.min().item()} "
                f"max={labels.max().item()} with G_vit_num_classes={self.num_classes}"
            )
        return labels

    def _apply_b2b_diff_augment(self):
        if not self.opt.isTrain or not hasattr(self, "diff_augment"):
            return

        image_tensors = [self.gt_image, self.y_t]
        image_exclusion_masks = [None, None]
        mask_tensors = [self.mask] if self.mask is not None else []
        source_image_index = None
        if self.opt.alg_b2b_mask_prediction:
            source_image_index = len(image_tensors)
            image_tensors.append(self.source_image)
            image_exclusion_masks.append(None)
            mask_tensors = [
                self.projection_mask,
                self.conditioning_mask,
                self.instance_mask,
                self.mandatory_mask,
            ]

        global_context_index = None
        global_context = getattr(self, "global_context", None)
        if global_context is not None:
            global_context_index = len(image_tensors)
            image_tensors.append(global_context)
            global_context_exclusion = torch.all(
                global_context <= -1.0 + 1e-6,
                dim=-3,
                keepdim=True,
            ).to(dtype=global_context.dtype)
            image_exclusion_masks.append(global_context_exclusion)

        diff_augment_kwargs = {}
        if getattr(
            self.opt,
            "dataaug_diff_aug_camera_color_pre_crop",
            False,
        ):
            diff_augment_kwargs["excluded_policies"] = {"camera_color"}
        aug_images, aug_masks = self.diff_augment.apply_synchronized(
            image_tensors=image_tensors,
            mask_tensors=mask_tensors,
            image_exclusion_masks=image_exclusion_masks,
            **diff_augment_kwargs,
        )
        self.gt_image = aug_images[0]
        self.y_t = aug_images[1]
        if global_context_index is not None:
            self.global_context = aug_images[global_context_index]
        if self.mask is not None and not self.opt.alg_b2b_mask_prediction:
            self.mask = aug_masks[0]
        if self.opt.alg_b2b_mask_prediction:
            assert source_image_index is not None
            self.source_image = aug_images[source_image_index]
            self.projection_mask = aug_masks[0]
            self.conditioning_mask = aug_masks[1]
            self.instance_mask = (aug_masks[2] > 0.5).to(self.projection_mask.dtype)
            self.mandatory_mask = (aug_masks[3] > 0.5).to(self.projection_mask.dtype)
            self.mask = self.projection_mask

    def _set_b2b_reference_conditioning(self, selected_batch_indices):
        """Sample exact/dilated class masks for teacher-forced frame zero."""
        probs = list(
            getattr(
                self.opt,
                "alg_b2b_reference_mask_precision_probs",
                [0.5, 0.5],
            )
        )
        if len(probs) != 2 or any(prob < 0 for prob in probs) or sum(probs) <= 0:
            raise ValueError(
                "alg_b2b_reference_mask_precision_probs must contain two "
                "non-negative values with a positive sum"
            )

        for batch_idx_tensor in selected_batch_indices:
            batch_idx = int(batch_idx_tensor.item())
            mode = random.choices(
                [MASK_PRECISION_EXACT, MASK_PRECISION_DILATED],
                weights=probs,
                k=1,
            )[0]
            severity = random.random() if mode == MASK_PRECISION_DILATED else 0.0
            current_class_mask = self.conditioning_mask[batch_idx, 0]
            mask_class = current_class_mask.max()
            state = {"mode": mode}
            if mode == MASK_PRECISION_DILATED:
                state["dilate_fraction"] = severity
            reference_mask, _, mode, severity = randomize_instance_mask(
                self.instance_mask[batch_idx, 0],
                state,
                self.opt,
                mask_class=mask_class,
            )
            self.conditioning_mask[batch_idx, 0] = reference_mask.to(
                dtype=self.conditioning_mask.dtype
            )
            self.mask_precision_mode[batch_idx, 0] = mode
            self.mask_precision_severity[batch_idx, 0] = severity

    def _b2b_per_frame_precision_tensor(self, value, batch, frames, dtype, name):
        value = value.to(device=self.device, dtype=dtype)
        if value.shape == (batch, frames):
            return value
        if value.numel() == batch:
            return value.reshape(batch, 1).expand(batch, frames).clone()
        if value.numel() == batch * frames:
            return value.reshape(batch, frames)
        raise RuntimeError(
            f"{name} must have shape [B] or [B,F] with B={batch}, F={frames}; "
            f"got {tuple(value.shape)}"
        )

    def _degrade_b2b_reference_frames(self, y_t, use_gt, ref_idx):
        prob = getattr(self.opt, "alg_b2b_ref_degrade_prob", 0.0)
        std = getattr(self.opt, "alg_b2b_ref_degrade_noise_std", 0.05)
        if prob <= 0.0 or std <= 0.0 or use_gt is None or ref_idx is None:
            return y_t

        degrade = use_gt & (torch.rand(use_gt.shape, device=use_gt.device) < prob)
        if not degrade.any():
            return y_t

        y_t = y_t.clone()
        batch_idx = torch.arange(y_t.shape[0], device=y_t.device)
        sel = batch_idx[degrade]
        frame_idx = ref_idx[degrade]
        noisy_ref = y_t[sel, frame_idx] + torch.randn_like(y_t[sel, frame_idx]) * std
        y_t[sel, frame_idx] = noisy_ref.clamp(-1.0, 1.0)
        return y_t

    def _b2b_reference_copy_loss(self, raw_x_pred, target, use_gt, ref_idx):
        if raw_x_pred is None or use_gt is None or ref_idx is None or target.ndim != 5:
            return torch.zeros(size=(), device=target.device)

        use_gt = use_gt.to(device=target.device, dtype=torch.bool).reshape(-1)
        ref_idx = ref_idx.to(device=target.device, dtype=torch.long).reshape(-1)
        if not use_gt.any():
            return torch.zeros(size=(), device=target.device)
        batch_idx = torch.arange(target.shape[0], device=target.device)
        sel = batch_idx[use_gt]
        if sel.numel() == 0:
            return torch.zeros(size=(), device=target.device)

        pred_ref = raw_x_pred[sel, ref_idx[use_gt]]
        target_ref = target[sel, ref_idx[use_gt]]
        if self.opt.alg_b2b_loss in ["MSE", "multiscale_MSE"]:
            return F.mse_loss(pred_ref, target_ref)
        if self.opt.alg_b2b_loss in ["L1", "multiscale_L1"]:
            return F.l1_loss(pred_ref, target_ref)
        if self.opt.alg_b2b_loss == "pseudo_huber":
            return self._pseudo_huber_loss(pred_ref, target_ref)
        raise NotImplementedError(
            f"Unsupported alg_b2b_loss for reference copy loss: {self.opt.alg_b2b_loss}"
        )

    def compute_b2b_loss(self):
        y_0 = self.gt_image
        y_cond = self.cond_image
        mask = self.mask
        predict_mask = bool(getattr(self.opt, "alg_b2b_mask_prediction", False))
        B = y_0.shape[0]
        use_perceptual = self.opt.alg_b2b_perceptual_loss != [""]
        ref_copy_use_gt = getattr(self, "use_gt", None)
        ref_copy_idx = getattr(self, "ref_idx", None)
        use_ref_copy = (
            getattr(self.opt, "alg_b2b_lambda_ref_copy", 0.0) > 0
            and y_0.ndim == 5
            and ref_copy_use_gt is not None
            and ref_copy_idx is not None
            and bool(ref_copy_use_gt.any().item())
        )

        if self.num_classes > 0:
            labels = self.label_cls
        else:
            labels = None

        net_kwargs = {}
        if getattr(self.opt, "alg_b2b_temporal_frame_step_conditioning", False):
            net_kwargs["temporal_frame_step"] = getattr(
                self, "temporal_frame_step", None
            )
        if b2b_global_context_enabled(b2b_global_context_mode_from_opt(self.opt)):
            net_kwargs["global_context"] = getattr(self, "global_context", None)
        if getattr(self, "object_refs", None) is not None:
            net_kwargs["object_refs"] = self.object_refs
        if predict_mask:
            net_kwargs["mask_precision_mode"] = self.mask_precision_mode
            net_kwargs["mask_precision_severity"] = self.mask_precision_severity

        net_out = self.netG_A(
            y_0,
            mask,
            y_cond,
            label=labels,
            use_gt=getattr(self, "use_gt", None),
            ref_idx=getattr(self, "ref_idx", None),
            return_x_pred=use_perceptual or use_ref_copy,
            return_raw_x_pred=use_ref_copy,
            **net_kwargs,
        )
        raw_x_pred = None
        mask_logits = None
        if use_ref_copy:
            if predict_mask:
                v_pred, v, x_pred, raw_x_pred, mask_logits = net_out
            else:
                v_pred, v, x_pred, raw_x_pred = net_out
        elif use_perceptual:
            if predict_mask:
                v_pred, v, x_pred, mask_logits = net_out
            else:
                v_pred, v, x_pred = net_out
        else:
            if predict_mask:
                v_pred, v, mask_logits = net_out
            else:
                v_pred, v = net_out
            x_pred = None

        if not self.opt.alg_b2b_minsnr:
            min_snr_loss_weight = 1.0

        if mask is not None:
            mask_binary = torch.clamp(mask, min=0, max=1)
            weighted_pred = min_snr_loss_weight * v_pred
            weighted_target = min_snr_loss_weight * v
            if self.opt.alg_b2b_loss_masked_region_only:
                if isinstance(self.loss_fn, MultiScaleDiffusionLoss):
                    loss = self.loss_fn(
                        weighted_pred,
                        weighted_target,
                        mask=mask_binary,
                        masked_region_only=True,
                    )
                else:
                    loss = self._masked_region_loss(
                        weighted_pred, weighted_target, mask_binary
                    )
            else:
                loss = self.loss_fn(
                    mask_binary * weighted_pred,
                    mask_binary * weighted_target,
                )
        else:
            loss = self.loss_fn(min_snr_loss_weight * v_pred, min_snr_loss_weight * v)

        if isinstance(loss, dict):
            loss_tot = torch.zeros(size=(), device=y_0.device)

            for cur_size, cur_loss in loss.items():
                setattr(self, "loss_G_" + cur_size, cur_loss)
                loss_tot += cur_loss

            loss = loss_tot

        self.loss_G_tot = self.opt.alg_diffusion_lambda_G * loss

        if predict_mask:
            target_mask = self.instance_mask.to(dtype=mask_logits.dtype).clamp(0, 1)
            mask_loss_valid = getattr(self, "mask_loss_valid", None)
            if mask_loss_valid is None:
                mask_loss_valid = torch.ones(
                    (
                        target_mask.shape[:2]
                        if target_mask.ndim == 5
                        else target_mask.shape[:1]
                    ),
                    device=target_mask.device,
                    dtype=torch.bool,
                )
            else:
                mask_loss_valid = mask_loss_valid.to(
                    device=target_mask.device, dtype=torch.bool
                )
            valid_logits = mask_logits[mask_loss_valid]
            valid_targets = target_mask[mask_loss_valid]
            if valid_logits.numel() == 0:
                self.loss_G_mask_bce = mask_logits.sum() * 0.0
                self.loss_G_mask_dice = mask_logits.sum() * 0.0
            else:
                self.loss_G_mask_bce = F.binary_cross_entropy_with_logits(
                    valid_logits, valid_targets
                )
                probability = torch.sigmoid(valid_logits)
                reduce_dims = tuple(range(1, probability.ndim))
                intersection = (probability * valid_targets).sum(dim=reduce_dims)
                denominator = (probability + valid_targets).sum(dim=reduce_dims)
                self.loss_G_mask_dice = (
                    1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
                ).mean()
            mask_loss = (
                self.opt.alg_b2b_mask_bce_weight * self.loss_G_mask_bce
                + self.opt.alg_b2b_mask_dice_weight * self.loss_G_mask_dice
            )
            self.loss_G_mask = self.opt.alg_b2b_lambda_mask * mask_loss
            self.loss_G_tot += self.loss_G_mask

        self.loss_G_perceptual_lpips = torch.zeros(size=(), device=y_0.device)
        self.loss_G_perceptual_dists = torch.zeros(size=(), device=y_0.device)
        self.loss_G_perceptual = torch.zeros(size=(), device=y_0.device)
        self.loss_G_ref_copy = torch.zeros(size=(), device=y_0.device)

        if use_perceptual and x_pred is not None:
            if mask is not None:
                mask_binary = torch.clamp(mask, min=0, max=1)
                target_for_perceptual = y_0 * mask_binary
                pred_for_perceptual = x_pred * mask_binary
            else:
                target_for_perceptual = y_0
                pred_for_perceptual = x_pred

            (
                self.loss_G_perceptual_lpips,
                self.loss_G_perceptual_dists,
            ) = self._compute_perceptual_losses(
                target_for_perceptual, pred_for_perceptual
            )
            self.loss_G_perceptual = self.opt.alg_b2b_lambda_perceptual * (
                self.loss_G_perceptual_lpips + self.loss_G_perceptual_dists
            )
            self.loss_G_tot += self.loss_G_perceptual

        if use_ref_copy:
            ref_copy_loss = self._b2b_reference_copy_loss(
                raw_x_pred,
                y_0,
                ref_copy_use_gt,
                ref_copy_idx,
            )
            self.loss_G_ref_copy = self.opt.alg_b2b_lambda_ref_copy * ref_copy_loss
            self.loss_G_tot += self.loss_G_ref_copy

    def _masked_region_loss(self, pred, target, mask, eps=1e-8):
        if self.opt.alg_b2b_loss in ["MSE", "multiscale_MSE"]:
            loss_elem = (pred - target) ** 2
        elif self.opt.alg_b2b_loss in ["L1", "multiscale_L1"]:
            loss_elem = torch.abs(pred - target)
        elif self.opt.alg_b2b_loss == "pseudo_huber":
            c = 0.00054 * math.sqrt(math.prod(pred.shape[1:]))
            loss_elem = torch.sqrt((pred - target) ** 2 + c**2) - c
        else:
            raise NotImplementedError(
                f"Unsupported alg_b2b_loss for masked-region loss: {self.opt.alg_b2b_loss}"
            )

        reduce_dims = tuple(range(1, loss_elem.ndim))
        num = (loss_elem * mask).sum(dim=reduce_dims)
        den = mask.sum(dim=reduce_dims).clamp_min(eps)
        return (num / den).mean()

    def _pseudo_huber_loss(self, pred, target):
        c = 0.00054 * math.sqrt(math.prod(pred.shape[1:]))
        return torch.mean(torch.sqrt((pred - target) ** 2 + c**2) - c)

    def _compute_perceptual_losses(self, target, pred):
        if target.ndim == 5:
            target, pred = rearrange_5dto4d_bf(target, pred)

        lpips_loss = torch.zeros(size=(), device=target.device)
        dists_loss = torch.zeros(size=(), device=target.device)

        if "LPIPS" in self.opt.alg_b2b_perceptual_loss:
            lpips_loss = self._perceptual_loss_by_channel(
                self.criterionLPIPS, target, pred
            )
        if "DISTS" in self.opt.alg_b2b_perceptual_loss:
            dists_loss = self._perceptual_loss_by_channel(
                self.criterionDISTS, target, pred
            )

        return lpips_loss, dists_loss

    def _perceptual_loss_by_channel(self, criterion, target, pred):
        if pred.size(1) > 3:
            loss = torch.zeros(size=(), device=pred.device)
            for c in range(pred.size(1)):
                loss += torch.mean(
                    criterion(
                        target[:, c : c + 1, :, :],
                        pred[:, c : c + 1, :, :],
                    )
                )
            return loss
        return torch.mean(criterion(target, pred))

    def inference(self, nb_imgs, offset=0, init_noise=None):
        offset = 0
        if (
            not self.opt.isTrain
            and getattr(self.opt, "train_G_ema", False)
            and hasattr(self, "netG_A_ema")
        ):
            netG = self.netG_A_ema
        else:
            netG = self.netG_A

        if hasattr(netG, "module"):
            netG = netG.module

        if len(self.opt.gpu_ids) > 1 and self.opt.G_unet_mha_norm_layer == "batchnorm":
            netG = revert_sync_batchnorm(netG)

        # XXX: inpainting only for now
        if self.mask is not None:
            mask = self.mask[:nb_imgs]
        else:
            mask = self.mask
        # restoration call
        if not self.cond_image is None:
            y_cond = self.cond_image[:nb_imgs]
        else:
            y_cond = None
        global_context = getattr(self, "global_context", None)
        if global_context is not None:
            global_context = global_context[:nb_imgs]
        temporal_frame_step = getattr(self, "temporal_frame_step", None)
        if temporal_frame_step is not None:
            temporal_frame_step = temporal_frame_step[:nb_imgs]
        object_refs = getattr(self, "object_refs", None)
        source_image = getattr(self, "source_image", None)
        if source_image is not None:
            source_image = source_image[:nb_imgs]
        mandatory_mask = getattr(self, "mandatory_mask", None)
        if mandatory_mask is not None:
            mandatory_mask = mandatory_mask[:nb_imgs]
        mask_precision_mode = getattr(self, "mask_precision_mode", None)
        if mask_precision_mode is not None:
            mask_precision_mode = mask_precision_mode[:nb_imgs]
        mask_precision_severity = getattr(self, "mask_precision_severity", None)
        if mask_precision_severity is not None:
            mask_precision_severity = mask_precision_severity[:nb_imgs]
        if self.task == "pix2pix":  #
            out_shape = list(y_cond.shape)
            out_shape[1] = netG.b2b_model.out_channel
            y_t = torch.zeros(out_shape, device=y_cond.device, dtype=y_cond.dtype)
        else:  # e.g. inpainting
            y_t = self.y_t[:nb_imgs]

        if self.task in ["inpainting"]:
            if (
                self.opt.alg_diffusion_cond_embed != ""
                and self.opt.alg_diffusion_generate_per_class
            ):
                for i in range(self.nb_classes_inference):
                    if "mask" in self.opt.alg_diffusion_cond_embed:
                        cur_mask = self.mask[:nb_imgs].clone().clamp(min=0, max=1) * (
                            i + 1
                        )
                    else:
                        cur_mask = self.mask[:nb_imgs]
                    self.output = netG.restoration(
                        y_t,
                        y_cond,
                        self.opt.alg_b2b_denoise_timesteps,
                        cur_mask,
                        temporal_frame_step=temporal_frame_step,
                        global_context=global_context,
                        object_refs=object_refs,
                        source_image=source_image,
                        mandatory_mask=mandatory_mask,
                        mask_precision_mode=mask_precision_mode,
                        mask_precision_severity=mask_precision_severity,
                    )
                    name = "output_" + str(i + 1)
                    setattr(self, name, self.output)
            else:
                self.outputs_per_step = {}
                self.predicted_masks_per_step = {}
                self.projection_masks_per_step = {}
                self.fake_B_dilated_per_step = {}
                self.gt_image_dilated_per_step = {}
                use_gt = getattr(self, "use_gt", None)
                ref_idx = getattr(self, "ref_idx", None)
                shared_init_noise = init_noise
                if (
                    init_noise is None
                    and not self.opt.isTrain
                    and isinstance(self.opt.alg_b2b_denoise_timesteps, list)
                    and len(self.opt.alg_b2b_denoise_timesteps) > 1
                ):
                    shared_init_noise = self._build_fixed_validation_noise(y_t)
                for steps in self.opt.alg_b2b_denoise_timesteps:
                    self.output = netG.restoration(
                        y_t,
                        y_cond,
                        steps,
                        mask,
                        self.label_cls,
                        use_gt=use_gt,
                        ref_idx=ref_idx,
                        init_noise=shared_init_noise,
                        temporal_frame_step=temporal_frame_step,
                        global_context=global_context,
                        object_refs=object_refs,
                        source_image=source_image,
                        mandatory_mask=mandatory_mask,
                        mask_precision_mode=mask_precision_mode,
                        mask_precision_severity=mask_precision_severity,
                    )
                    self.outputs_per_step[steps] = self.output
                    if self.opt.alg_b2b_mask_prediction:
                        if netG.last_predicted_mask is None:
                            raise RuntimeError(
                                "B2B sampler did not return a predicted mask"
                            )
                        predicted_mask = netG.last_predicted_mask.clone()
                        self.predicted_masks_per_step[steps] = predicted_mask
                        setattr(
                            self,
                            f"predicted_mask_{steps}_steps",
                            predicted_mask,
                        )
                        projection_mask = netG.last_projection_mask
                        if projection_mask is None:
                            raise RuntimeError(
                                "B2B sampler did not return its final projection mask"
                            )
                        projection_mask = projection_mask.clone()
                        self.projection_masks_per_step[steps] = projection_mask
                        setattr(
                            self,
                            f"projection_mask_{steps}_steps",
                            projection_mask,
                        )
                    name = "output_" + str(steps) + "_steps"
                    setattr(self, name, self.output)

        num_steps = len(self.outputs_per_step)
        if num_steps > 0:
            self.fake_B = torch.cat(list(self.outputs_per_step.values()), dim=0)
            if self.opt.alg_b2b_mask_prediction:
                self.predicted_mask = torch.cat(
                    list(self.predicted_masks_per_step.values()), dim=0
                )
                self.projection_mask = torch.cat(
                    list(self.projection_masks_per_step.values()), dim=0
                )
            if num_steps > 1:
                repeat_dims = [num_steps] + [1] * (self.gt_image.dim() - 1)
                self.gt_image = self.gt_image.repeat(*repeat_dims)
        else:
            self.fake_B = self.output

        self.visuals = self.fake_B  # self.output

        if self.opt.G_netG not in B2B_VIDEO_BACKBONES:
            for name in self.gen_visual_names:
                whole_tensor = getattr(self, name[:-1])  # i.e. self.output, ...
                for k in range(min(nb_imgs, self.get_current_batch_size())):
                    cur_name = name + str(offset + k)
                    cur_tensor = whole_tensor[k : k + 1]
                    if "mask" in name:
                        cur_tensor = self._b2b_visual_mask_tensor(name, cur_tensor)
                    setattr(self, cur_name, cur_tensor)
        else:
            for name in self.gen_visual_names:
                whole_tensor = getattr(self, name[:-1])  # i.e. self.output, ...
                for bs in range(min(nb_imgs, self.get_current_batch_size())):
                    for k in range(self.opt.data_temporal_number_frames):
                        cur_name = name + str(
                            offset + bs * (self.opt.data_temporal_number_frames) + k
                        )
                        if k >= whole_tensor.shape[1]:
                            if hasattr(self, cur_name):
                                delattr(self, cur_name)
                            continue
                        cur_tensor = whole_tensor[bs, k, :, :, :].unsqueeze(0)
                        if "mask" in name:
                            cur_tensor = self._b2b_visual_mask_tensor(name, cur_tensor)
                        setattr(self, cur_name, cur_tensor)

    def compute_visuals(self, nb_imgs):
        super().compute_visuals(nb_imgs)
        with torch.no_grad():
            self.inference(nb_imgs)

    def get_current_visuals(self, nb_imgs, phase="train", test_name=""):
        # hide noisy columns in test mode
        old_visual_names = self.visual_names.copy()
        if phase == "test":
            self.visual_names = [
                [x for x in visual_name if "noisy" not in x]
                for visual_name in self.visual_names
            ]
        x = super().get_current_visuals(nb_imgs, phase, test_name)
        self.visual_names = old_visual_names
        return x

    def _normalize_image_paths_for_batch(self, batch_size):
        paths = getattr(self, "image_paths", [])

        if isinstance(paths, str):
            paths_list = [paths]
        elif isinstance(paths, (list, tuple)):
            paths_list = list(paths)
        else:
            paths_list = []

        if len(paths_list) == batch_size:
            return [str(p) for p in paths_list]

        if len(paths_list) == 1 and batch_size > 1:
            base = str(paths_list[0])
            return [f"{base}#b{i}" for i in range(batch_size)]

        return [f"batch_item_{i}" for i in range(batch_size)]

    def _stable_seed_from_path(self, path):
        digest = hashlib.sha256(path.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="little", signed=False)

    def _build_fixed_validation_noise(self, y):
        batch_size = y.shape[0]
        paths = self._normalize_image_paths_for_batch(batch_size)

        per_sample_noise = []
        for i, path in enumerate(paths):
            seed = self._stable_seed_from_path(path)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            sample_noise = torch.randn(
                tuple(y[i].shape),
                generator=gen,
                device="cpu",
                dtype=y.dtype,
            )
            per_sample_noise.append(sample_noise)

        noise = torch.stack(per_sample_noise, dim=0).to(device=y.device, dtype=y.dtype)
        return noise
