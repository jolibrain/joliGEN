import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from util.b2b_eval import (
    B2BPairedMetrics,
    B2BVisdomReporter,
    binary_mask_entropy,
    compute_mask_iou_dice,
    compute_sequence_temporal_metrics,
    discover_saved_epochs,
    write_leaderboard_csv,
)


def test_discover_saved_epochs_filters_ema_and_sorts(tmp_path):
    for name in (
        "10_net_G_A_ema.pth",
        "5_net_G_A_ema.pth",
        "20_net_G_A.pth",
        "latest_net_G_A_ema.pth",
        "train_config.json",
    ):
        (tmp_path / name).write_bytes(b"x")

    assert discover_saved_epochs(tmp_path, use_ema=True) == [5, 10]
    assert discover_saved_epochs(tmp_path, use_ema=False) == [20]


def test_binary_mask_entropy_and_iou_dice():
    confident = torch.full((1, 8, 8), 10.0)
    uncertain = torch.zeros((1, 8, 8))
    assert binary_mask_entropy(confident) < 1e-3
    assert binary_mask_entropy(uncertain) == pytest.approx(1.0, abs=1e-4)

    gt = torch.zeros((1, 8, 8))
    gt[:, 2:6, 2:6] = 1.0
    pred_same = gt.clone()
    iou, dice = compute_mask_iou_dice(pred_same, gt)
    assert iou == pytest.approx(1.0)
    assert dice == pytest.approx(1.0)

    pred_half = torch.zeros((1, 8, 8))
    pred_half[:, 2:6, 2:4] = 1.0
    iou_h, dice_h = compute_mask_iou_dice(pred_half, gt)
    assert iou_h == pytest.approx(0.5, abs=1e-4)
    assert dice_h == pytest.approx(2.0 / 3.0, abs=1e-4)


def test_b2b_paired_metrics_perfect_vs_corrupted():
    torch.manual_seed(0)
    B, T, C, H, W = 1, 2, 3, 64, 64
    target = torch.rand(B, T, C, H, W) * 2.0 - 1.0
    mask = torch.zeros(B, T, 1, H, W)
    mask[:, :, :, 16:48, 16:48] = 1.0
    logits = torch.where(
        mask > 0.5, torch.full_like(mask, 8.0), torch.full_like(mask, -8.0)
    )
    use_gt = torch.tensor([True])
    ref_idx = torch.tensor([0])

    perfect = B2BPairedMetrics()
    perfect.add(
        target.clone(),
        target,
        mask,
        gt_instance_mask=mask,
        predicted_mask=mask,
        mask_logits=logits,
        coarse_mask=mask,
        use_gt=use_gt,
        ref_idx=ref_idx,
    )
    res_p = perfect.result()
    assert res_p["masked_PSNR"] > 60.0
    assert res_p["ref_copy_PSNR"] > 60.0
    assert res_p["temporal_difference_MAE"] == pytest.approx(0.0, abs=1e-6)
    assert res_p["mask_IoU"] == pytest.approx(1.0)
    assert res_p["mask_entropy"] < 0.05
    assert res_p["HF_absolute_deficit_dB"] == pytest.approx(0.0, abs=1e-4)

    blurred = target.clone()
    blurred[:, 1] = 0.0  # wipe out generated frame
    degraded = B2BPairedMetrics()
    degraded.add(
        blurred,
        target,
        mask,
        gt_instance_mask=mask,
        predicted_mask=mask,
        mask_logits=logits,
        coarse_mask=mask,
        use_gt=use_gt,
        ref_idx=ref_idx,
    )
    res_d = degraded.result()
    assert res_d["masked_PSNR"] < 15.0
    assert res_d["ref_copy_PSNR"] > 60.0  # frame 0 stayed clean
    assert res_d["temporal_difference_MAE"] > 0.1
    assert res_d["HF_deficit_dB"] < -5.0


def test_sequence_temporal_metrics_static_vs_flicker():
    rng = np.random.default_rng(7)
    base = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    static_frames = [base.copy() for _ in range(6)]
    res_static = compute_sequence_temporal_metrics(static_frames)
    assert res_static["E_warp"] == pytest.approx(0.0, abs=1e-4)

    flicker_frames = [
        base.copy() if i % 2 == 0 else (255 - base).astype(np.uint8) for i in range(6)
    ]
    res_flicker = compute_sequence_temporal_metrics(flicker_frames)
    assert res_flicker["E_warp"] > 0.05


def test_visdom_reporter_and_leaderboard(tmp_path):
    class FakeVis:
        def __init__(self):
            self.lines = []
            self.images = []

        def line(self, Y, X, win, opts):
            self.lines.append((win, X.shape, Y.shape, list(opts["legend"]), Y.copy()))

        def image(self, img, win, opts):
            self.images.append((win, img.shape))

    baseline = {
        "run_name": "ft3",
        "baseline_label": "ft3_ep600",
        "epoch": 600,
        "tier1": {
            "use_pred_only": {
                "2": {
                    "masked_PSNR": 25.0,
                    "full_PSNR": 32.0,
                    "ref_copy_PSNR": 120.0,
                    "LPIPS": 0.14,
                    "DISTS": 0.12,
                    "DINO": 0.18,
                    "HF_deficit_dB": -2.5,
                    "HF_absolute_deficit_dB": 2.5,
                    "mask_IoU": 0.85,
                    "mask_Dice": 0.91,
                    "mask_entropy": 0.08,
                    "temporal_difference_MAE": 0.03,
                }
            }
        },
        "tier2": {"E_warp": 0.012, "tLP": 0.04, "E_warp_drift_ratio": 1.05},
    }
    ep5 = {
        "run_name": "new_run",
        "epoch": 5,
        "tier1": {
            "use_pred_only": {
                "2": {
                    "masked_PSNR": 120.0,
                    "full_PSNR": 120.0,
                    "ref_copy_PSNR": 120.0,
                    "LPIPS": 0.0,
                    "DISTS": 0.0,
                    "DINO": 0.0,
                    "HF_deficit_dB": 0.0,
                    "HF_absolute_deficit_dB": 0.0,
                    "mask_IoU": 0.0,
                    "mask_Dice": 0.0,
                    "mask_entropy": 0.92,
                    "temporal_difference_MAE": 0.0,
                }
            }
        },
        "tier2": None,
    }
    ep10 = {
        "run_name": "new_run",
        "epoch": 10,
        "tier1": {
            "use_pred_only": {
                "2": {
                    "masked_PSNR": 24.5,
                    "full_PSNR": 31.8,
                    "ref_copy_PSNR": 120.0,
                    "LPIPS": 0.13,
                    "DISTS": 0.11,
                    "DINO": 0.15,
                    "HF_deficit_dB": -1.8,
                    "HF_absolute_deficit_dB": 1.8,
                    "mask_IoU": 0.88,
                    "mask_Dice": 0.93,
                    "mask_entropy": 0.06,
                    "temporal_difference_MAE": 0.025,
                }
            }
        },
        "tier2": {"E_warp": 0.009, "tLP": 0.03, "E_warp_drift_ratio": 1.01},
    }
    latest_snap = json.loads(json.dumps(ep10))
    latest_snap["epoch"] = "latest"

    baseline2 = json.loads(json.dumps(baseline))
    baseline2["run_name"] = "sb4"
    baseline2["baseline_label"] = "sb4_latest"
    baseline2["tier1"]["use_pred_only"]["2"]["masked_PSNR"] = 24.8

    fake_vis = FakeVis()
    reporter = B2BVisdomReporter(vis_client=fake_vis)
    strip = np.zeros((32, 128, 3), dtype=np.uint8)
    reporter.publish(
        [ep10, latest_snap, ep5],
        baseline_summaries=[baseline, baseline2],
        primary_mode="use_pred_only",
        steps_list=(2,),
        sample_strips=[strip],
    )
    wins = {w for w, _, _, _, _ in fake_vis.lines}
    assert wins == {
        "b2b_offline_eval_perceptual",
        "b2b_offline_eval_psnr",
        "b2b_offline_eval_sharpness",
        "b2b_offline_eval_mask",
        "b2b_offline_eval_temporal",
    }
    # Numeric epochs only once numeric checkpoints exist (no backwards x-axis jump)
    for win, x_shape, _, legend, y_arr in fake_vis.lines:
        assert x_shape[0] == 2
        if win == "b2b_offline_eval_psnr":
            # Empty-mask ep5 (mask_IoU=0.0) should be NaN on PSNR, while ep10 is finite
            assert np.isnan(y_arr[0, 0])
            assert y_arr[1, 0] == pytest.approx(24.5)
            assert any("ft3_ep600" in item for item in legend)
            assert any("sb4_latest" in item for item in legend)
        if win == "b2b_offline_eval_mask":
            # Mask panel still shows ep5 warmup IoU = 0.0
            assert y_arr[0, 0] == pytest.approx(0.0)
    assert len(fake_vis.images) == 1
    assert fake_vis.images[0][1] == (3, 32, 128)

    csv_path = tmp_path / "leaderboard.csv"
    write_leaderboard_csv([baseline, ep5, ep10], csv_path)
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 4
    assert "t1_use_pred_only_s2_DINO" in lines[0]
    assert "t2_E_warp" in lines[0]


def test_evaluate_b2b_sequences_reads_written_frame_indices(tmp_path, monkeypatch):
    from PIL import Image
    from scripts import (
        b2b_onnx_denoiser_infer_autoregressive_progress_bbox as onnx_runner,
        b2b_pth_denoiser_infer_autoregressive_progress_bbox as pth_runner,
    )
    from util.b2b_eval import evaluate_b2b_sequences

    paths_file = tmp_path / "paths.txt"
    paths_file.write_text("a.png a.txt\nb.png b.txt\nc.png c.txt\n")
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            [
                {
                    "name": "demo_seq",
                    "paths_file": str(paths_file),
                    "dataset_root": str(tmp_path),
                    "num_frames": 3,
                }
            ]
        )
    )

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(
        json.dumps({"data": {"online_creation": {"crop_mode_A": "bbox_context"}}})
    )

    def fake_load_pth_session(weights, cfg, dev, use_ema=False):
        from models.modules import b2b_generator as b2b_generator_module
        from models.modules.vit import vit_vid as vit_vid_module

        # Simulate b2b_export_onnx monkeypatching both globals during load
        b2b_generator_module.B2BGenerator._forward_sample_restoration = (
            lambda self, x, t, y_cond, mask, labels, y_known: x
        )
        vit_vid_module.scaled_dot_product_attention = lambda q, k, v, dropout_p=0.0: v
        return object(), str(weights), str(cfg_file)

    from models.modules import b2b_generator as b2b_generator_module
    from models.modules.vit import vit_vid as vit_vid_module

    orig_forward_sample = b2b_generator_module.B2BGenerator._forward_sample_restoration
    orig_sdpa = vit_vid_module.scaled_dot_product_attention

    rng = np.random.default_rng(123)
    base = rng.integers(40, 210, size=(64, 64, 3), dtype=np.uint8)

    def fake_run_sequence(**kwargs):
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            Image.fromarray(base).save(out_dir / f"{i:06d}_generated.png")
            Image.fromarray(base).save(out_dir / f"{i:06d}_orig.png")
            (out_dir / f"{i:06d}_orig_bbox.json").write_text(
                json.dumps([16, 16, 48, 48])
            )
        return [0, 1, 2]

    monkeypatch.setattr(pth_runner, "load_pth_session", fake_load_pth_session)
    monkeypatch.setattr(onnx_runner, "run_sequence", fake_run_sequence)

    res = evaluate_b2b_sequences(
        weights_path=tmp_path / "w.pth",
        train_config_path=tmp_path / "cfg.json",
        sequence_manifest_path=manifest_file,
        device="cpu",
        steps=2,
        output_dir=tmp_path / "out",
        save_videos=True,
    )
    assert res["num_sequences"] == 1
    assert res["E_warp"] == pytest.approx(0.0, abs=1e-4)
    assert (tmp_path / "out" / "videos" / "demo_seq_steps2.mp4").is_file()
    assert (
        b2b_generator_module.B2BGenerator._forward_sample_restoration
        is orig_forward_sample
    )
    assert vit_vid_module.scaled_dot_product_attention is orig_sdpa
