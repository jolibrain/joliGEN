# Training a native U-JiT video inpainter

Select `model_type=b2b`, `G_netG=ujit_vid` and `G_vit_vid_motion_every=0`. Train from scratch or resume a complete native checkpoint. For fine-tuning an existing motion-module checkpoint, use the [hybrid conversion workflow](b2b_ujit.md).

## Architecture and inputs

The denoiser processes a tensor of shape `[batch, frames, channels, height, width]`. It supports one or two frames and a square crop divisible by 16. The video adaptation keeps a token grid per frame so a clean reference at time 1 and a noisy target at time *t* can use different conditioning throughout the network. All three levels attend across the frames. The native widths and depths are fixed.

| Level | Pixels per spatial token | Width | Blocks and attention |
| --- | --- | --- | --- |
| Fine | 2 × 2 | 32 | Two encoder and two decoder blocks. Each attention branch packs 4 × 4 tokens, projects to width 128 and attends in windows. |
| Middle | 8 × 8 | 192 | Two encoder and two decoder blocks with joint window attention. |
| Coarse | 16 × 16 | 768 | Eight global joint-attention blocks, each with 12 heads. Global context and object-reference tokens enter here when enabled. |

Each spatial merge has a corresponding learned expansion and an encoder skip with a zero-initialized projection. The attention windows cover up to 8 × 8 compressed spatial positions across both frames. The RGB head and optional SmartBrush mask-logit head read the fine grid. B2B supplies the loss, per-frame noise levels, class and mask conditioning, sampler, mask feedback and known-pixel projection. The progressive patchification, encoder skips and efficient fine attention follow the paper. Keeping the temporal dimension at full resolution and using learned frame embeddings are adaptations for short inpainting windows. [Pixel-space video generation with U-JiT, §3.2](https://arxiv.org/pdf/2611.04764#page=4)

## Matched scratch runs

From the repository root, generate the pair from an existing two-frame B2B training config. Choose a source with the desired train and held-out manifests. Use a plain B2B source for RGB-only training or a SmartBrush source for joint RGB and mask prediction.

```bash
python -m scripts.prepare_b2b_ujit_scratch checkpoints/source/train_config.json checkpoints/native_recipes
python train.py --config_json checkpoints/native_recipes/ujit_vid_smoke.json --gpu_ids 0 --save_config
python train.py --config_json checkpoints/native_recipes/vit_vid_smoke.json --gpu_ids 0 --save_config
```

The smoke recipes take one minibatch on a single GPU, write a checkpoint and disable displays and test metrics. The full recipes train all denoiser weights under the source optimizer, learning rate and EMA settings for ten uncapped epochs. They share dataset weights, augmentations, mask settings, batch size, accumulation, sampling and validation settings. Each has its own experiment name and Visdom environment. Choose a free GPU for each command.

```bash
python train.py --config_json checkpoints/native_recipes/ujit_vid.json --gpu_ids 0 --save_config
python train.py --config_json checkpoints/native_recipes/vit_vid.json --gpu_ids 0 --save_config
```

The local SmartBrush experiment uses nine training recordings and two held-out recordings, a 256 × 256 crop, a batch of two windows and eight accumulation steps. Its native generator has 92.2M parameters. The source JiT-B/16 control with motion every two blocks has 282.0M. The comparison therefore measures the two configured systems at equal data exposure. Both recipes write epoch wall time, windows per second, GPU-hours and peak rank-zero CUDA allocation to `epoch_cost.jsonl` in the run directory. These figures include validation, display and checkpoint work during the epoch.

## Paired evaluation

Use the same checkpoint epoch and weight type for both models. The evaluator shares each held-out window, conditioning, editable region and initial noise across models and sampling step counts. For autoregressive two-frame windows, it supplies one ground-truth reference. The output includes masked high-pass MAE, PSNR, radial power, LPIPS, temporal-difference MAE, known-region maximum error and inference time. In SmartBrush mode it also measures mask IoU and boundary F1 with a one-pixel tolerance on generated frames. Pass `--reference` to include a pretrained generator compatible with the control config.

```bash
python -m scripts.eval_b2b_ujit checkpoints/native_recipes/ujit_vid.json \
  checkpoints/control/latest_net_G_A_ema.pth checkpoints/native/latest_net_G_A_ema.pth \
  --baseline-config checkpoints/native_recipes/vit_vid.json --device cuda:0 \
  --seed 42 --max-batches 16 --examples-dir results/native_ujit/examples \
  --output results/native_ujit/paired.json
```

Replace the two checkpoint paths with the actual run directories. The batch limit applies to each held-out set. Compare several seeds and inspect the paired editable-region crops for texture and mask boundaries. The two-frame temporal score measures adjacent-frame error with a supplied reference. Longer autoregressive rollouts are needed to assess accumulated flicker and drift.
