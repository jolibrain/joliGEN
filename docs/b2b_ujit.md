# Fine-tuning B2B video checkpoints with U-JiT detail blocks

The opt-in `G_vit_vid_ujit_detail` architecture adds a framewise encoder and decoder around the existing `vit_vid` trunk. Both use half-sized patches, half the trunk width and two timestep-conditioned JiT blocks with local attention. A learned merge feeds fine features into the coarse grid. After the final motion module, a learned expansion and an encoder skip feed the RGB correction. Both residual outputs start at zero. The original motion schedule, optional mask head and restoration sampler run on the same inputs as before. The paper uses temporal packing and joint spacetime attention. This hybrid keeps each frame separate in the detail path to support existing B2B weights and per-frame conditioning. [U-JiT, section 3.2 and Table S4](https://arxiv.org/pdf/2611.04764#page=4)

## Convert and train

From the repository root, pass a full generator checkpoint and a new seed directory. The converter reads the adjacent `train_config.json`. Supply `--source-config` if it lives elsewhere. To initialize from EMA, pass the EMA weight file directly. Keep the seed separate from the training run.

```sh
python -m scripts.convert_b2b_ujit checkpoints/source/latest_net_G_A.pth checkpoints/ujit_seed
python train.py --config_json checkpoints/ujit_seed/train_config.json --name b2b_ujit_pilot --train_n_epochs 10 --train_n_epochs_decay 0 --save_config
```

The epoch count above is an example pilot budget. The seed config inherits the source dataset, crop, frame count, loss, sampler, optimizer settings and training duration. The converter validates every legacy key and tensor shape and writes a full generator checkpoint. Use the exact configuration that produced the weights because shapes alone cannot distinguish settings such as attention head count. Merged full LoRA weights can initialize the hybrid. Adapter-only checkpoints require merging with their base first.

Training starts with a new optimizer. During the first 10% of planned optimizer updates, only the new parameters take a step. Then the imported parameters take updates at one tenth of the detail learning rate. The update counter is part of the saved generator. EMA starts from the loaded generator when enabled. To resume the pilot, use the run's saved config with `--train_continue --train_continue_from "" --train_epoch latest`. This follows conventional B2B network resume semantics, including fresh optimizer moments.

## Measure quality and cost

Fine-tune a legacy control on the same clips, masks, update budget and sampling settings. Point the hybrid config at recording-disjoint held-out manifests. Compare the same weight type (raw or EMA) on fixed noise and shared conditioning.

```sh
python -m scripts.eval_b2b_ujit checkpoints/b2b_ujit_pilot/train_config.json \
  checkpoints/b2b_control/latest_net_G_A.pth checkpoints/b2b_ujit_pilot/latest_net_G_A.pth \
  --max-batches 16 --seed 42 --output ujit_eval.json
```

The report includes masked high-pass MAE against the target, masked PSNR, radial spectra, LPIPS, temporal-difference MAE, known-region maximum error and inference time. High-pass MAE subtracts a 3×3 box average before evaluating the residual on editable pixels in the [0,1] image range. Inspect texture, mask boundaries and flicker across autoregressive window transitions. Repeat with additional seeds. The adoption criterion is a reproducible reduction in paired high-pass error with acceptable temporal quality and cost. The fine level has four times as many spatial tokens as the coarse grid. Compare peak training allocation on the intended hardware, crop and window length, and record GPU-hours alongside updates.
