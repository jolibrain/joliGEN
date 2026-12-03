import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from models.modules.b2b_generator import B2BGenerator
from models.modules.vit.native_ujit import NativeUJiT, pack, unpack
from scripts.prepare_b2b_ujit_scratch import prepare


def test_space_to_depth_preserves_frame_and_pixel_order():
    grid = torch.arange(2 * 8 * 8 * 3).reshape(1, 2, 8, 8, 3)
    patches = pack(grid, 4)
    torch.testing.assert_close(patches[0, 1, 0, 1], grid[0, 1, :4, 4:].reshape(-1))
    torch.testing.assert_close(unpack(patches, 4), grid)


@pytest.mark.parametrize("smartbrush", [False, True])
def test_joint_video_training_and_restoration(smartbrush):
    torch.manual_seed(11)
    # The 10x10 compressed grid exercises partial 8x8 windows along both edges.
    side = 80
    opt = SimpleNamespace(
        G_netG="ujit_vid",
        alg_b2b_mask_prediction=smartbrush,
        alg_b2b_apply_predicted_mask=smartbrush,
        alg_b2b_use_predicted_mask_during_denoising=smartbrush,
    )
    model = NativeUJiT(side, 4 if smartbrush else 3, 3, mask_prediction=smartbrush)
    net = B2BGenerator(model, "", side, 16, opt)
    clip = torch.rand(1, 2, 3, side, side) * 2 - 1
    mask = torch.zeros_like(clip[:, :, :1])
    mask[:, 1, :, 10:50, 20:70] = 1
    mandatory = mask.clone()
    mandatory[..., 20:, :] = 0
    labels = torch.zeros(1, dtype=torch.long)
    reference = dict(use_gt=torch.tensor([True]), ref_idx=torch.tensor([0]))
    cond = mask if smartbrush else None

    v_pred, v, *logits = net(clip, mask, x_cond=cond, label=labels, **reference)
    loss = F.mse_loss(v_pred, v)
    if smartbrush:
        assert logits[0].shape == mask.shape
        loss = loss + F.binary_cross_entropy_with_logits(logits[0], mandatory)
    loss.backward()
    for head in (
        model.rgb_head,
        model.trunk[0].attention.attention.qkv,
        model.fine.skip,
    ):
        assert (
            torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
        )
    if smartbrush:
        assert model.mask_head.weight.grad.abs().sum() > 0
    before = model.rgb_head.weight.detach().clone()
    torch.optim.SGD(net.parameters(), lr=1e-3).step()
    assert not torch.equal(before, model.rgb_head.weight)
    net.zero_grad(set_to_none=True)

    with torch.inference_mode():
        net.eval()
        image = torch.cat([cond, clip], dim=2) if smartbrush else clip
        times = torch.tensor([1.0, 0.5])

        def rgb(x, t):
            out = model(x, t, labels)
            return out[0] if smartbrush else out

        target = rgb(image, times)[:, 1]
        changed = image.clone()
        changed[:, 0, -3:] *= -1
        assert (target - rgb(changed, times)[:, 1]).abs().max() > 1e-5
        assert rgb(image[:, :1], times[:1]).shape == clip[:, :1].shape
        restored = net.restoration(
            clip,
            cond,
            denoise_timesteps=2,
            mask=mask,
            source_image=clip,
            mandatory_mask=mandatory,
            **reference
        )
        assert torch.isfinite(restored).all()
        known = (1 - net.last_applied_mask).bool().expand_as(clip)
        assert torch.equal(restored[known], clip[known])
        assert (net.last_applied_mask >= mandatory).all()

    state = net.state_dict()
    net.load_state_dict(state)
    del state["b2b_model.fine.skip.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        net.load_state_dict(state, strict=False)


def test_matched_scratch_recipes(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            dict(
                name="test",
                model_type="b2b",
                G_netG="vit_vid",
                G_vit_vid_motion_every=3,
                train_continue_from="old",
                data_max_dataset_size=42,
                data_multi_dataset_config="recordings.json",
                alg_b2b_mask_prediction=True,
                train_batch_size=2,
                train_iter_size=8,
            )
        )
    )
    folder = tmp_path / "recipes"
    prepare(source, folder)

    def read(label):
        return json.loads((folder / (label + ".json")).read_text())

    control, native = read("vit_vid"), read("ujit_vid")
    assert {k for k in control if control[k] != native[k]} == {
        "G_vit_vid_motion_every",
        "name",
        "G_netG",
        "output_display_env",
    }
    assert (
        control["G_vit_vid_motion_every"] == 3 and native["G_vit_vid_motion_every"] == 0
    )
    assert native["train_continue_from"] == "" and not native["train_continue"]
    assert native["alg_b2b_mask_prediction"] and native["train_iter_size"] == 8
    assert "data_max_dataset_size" not in native
    assert read("ujit_vid_smoke")["train_n_epochs"] == 1


def test_single_image_batch_retains_generation_region():
    from models.b2b_model import B2BModel

    model = B2BModel.__new__(B2BModel)
    model.device = torch.device("cpu")
    model.opt = SimpleNamespace(
        G_netG="ujit_vid",
        alg_b2b_mask_prediction=False,
        alg_b2b_autoregressive=True,
        alg_b2b_use_gt_prob=1.0,
        alg_diffusion_cond_image_creation="y_t",
        alg_b2b_mask_as_channel=True,
        isTrain=False,
    )
    model.task = "inpainting"
    x = torch.zeros(1, 3, 16, 16)
    mask = torch.ones_like(x[:, :1])
    model.set_input({"A": x, "B": x, "B_label_mask": mask})
    assert model.y_t.shape == (1, 1, 3, 16, 16)
    assert not model.use_gt.any()
    torch.testing.assert_close(model.cond_image, mask[:, None])


def test_mask_metrics_exclude_reference_and_allow_one_pixel():
    from scripts.eval_b2b_ujit import DetailMetrics

    mask = torch.zeros(1, 2, 1, 16, 16)
    mask[..., 4:10, 4:10] = 1
    pred = mask.roll(1, dims=-1)
    pred[:, 0] = 0
    metrics = DetailMetrics(None)
    metrics.add_masks(pred, mask, torch.tensor([[False, True]]))
    result = metrics.result()
    assert result["mask_IoU"] == pytest.approx(5 / 7)
    assert result["mask_boundary_F1_1px"] == 1
