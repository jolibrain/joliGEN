from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.b2b_model import B2BModel
from models.modules.b2b_generator import B2BGenerator
from models.modules.vit.ujit_detail import JiTViDDetail
from models.modules.vit.vit_vid import JiTViD
from scripts.convert_b2b_ujit import import_legacy_weights


def pair(motion=0, masks=False):
    kwargs = dict(
        input_size=40,
        patch_size=8,
        hidden_size=32,
        depth=2,
        num_heads=2,
        in_channels=3,
        bottleneck_dim=16,
        in_context_start=1,
        in_context_len=1,
        num_classes=2,
        num_register_tokens=2,
        motion_every=motion,
        mask_prediction=masks,
        object_ref_num_images=1,
        object_ref_size=8,
    )

    def wrap(model):
        return B2BGenerator(model(**kwargs), "", 40, 16, SimpleNamespace())

    old, new = wrap(JiTViD), wrap(JiTViDDetail)
    # Fresh heads predict zero, which would make parity checks vacuous.
    nn.init.normal_(old.b2b_model.final_layer.linear.weight, std=0.1)
    if masks:
        nn.init.normal_(old.b2b_model.mask_final_layer.linear.weight, std=0.1)
    import_legacy_weights(new, old.state_dict())
    return old, new


@pytest.mark.parametrize("frames,motion", [(1, 0), (2, 1)])
def test_converted_video_parity(frames, motion):
    old, new = pair(motion, masks=True)
    x = torch.randn(1, frames, 3, 40, 40)
    args = (x, torch.rand(frames), torch.arange(frames))
    refs = torch.randn(1, 1, 3, 8, 8)
    with torch.no_grad():
        baseline = old.eval().b2b_model(*args, object_refs=refs)
        converted = new.eval().b2b_model(*args, object_refs=refs)
        for a, b in zip(baseline, converted):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_restore_and_finetune(tmp_path):
    old, new = pair()
    x = torch.rand(1, 2, 3, 40, 40) * 2 - 1
    mask = torch.zeros_like(x[:, :, :1])
    mask[..., 5:30, 7:25] = 1
    args = dict(y=x, mask=mask, init_noise=torch.randn_like(x), denoise_timesteps=3)
    with torch.no_grad():
        a, b = old.eval().restoration(**args), new.eval().restoration(**args)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(b * (1 - mask), x * (1 - mask))

    detail = new.b2b_model.detail
    imported = [
        p for n, p in new.named_parameters() if not n.startswith("b2b_model.detail.")
    ]
    optimizer = torch.optim.AdamW(
        [{"params": detail.parameters()}, {"params": imported, "lr": 1e-4}], lr=1e-3
    )
    owner = B2BModel.__new__(B2BModel)
    owner.netG_A = new
    owner.opt = SimpleNamespace(ujit_warmup_updates=1)
    optimizer.register_step_pre_hook(owner._warmup_detail)
    optimizer.register_step_post_hook(owner._count_detail_update)
    trained_head = new.b2b_model.final_layer.linear.weight
    original = trained_head.detach().clone()
    inputs = (x, torch.rand(1), torch.zeros(1, dtype=torch.long))
    for step in range(2):
        optimizer.zero_grad()
        new.b2b_model(*inputs).square().mean().backward()
        assert detail.predict.weight.grad.abs().sum() > 0
        assert detail.merge.weight.grad.abs().sum() > 0
        if step:
            assert detail.embed.weight.grad.abs().sum() > 0
        optimizer.step()
        assert torch.equal(original, trained_head) == (step == 0)
    assert detail.training_updates.item() == 2
    path = tmp_path / "hybrid.pth"
    torch.save(new.state_dict(), path)
    _, resumed = pair()
    resumed.load_state_dict(torch.load(path, weights_only=True), strict=True)
    torch.testing.assert_close(resumed.b2b_model(*inputs), new.b2b_model(*inputs))
    assert resumed.b2b_model.detail.training_updates.item() == 2
    bad = old.state_dict()
    bad.pop("b2b_model.final_layer.linear.weight")
    with pytest.raises(ValueError, match="final_layer.linear.weight"):
        import_legacy_weights(resumed, bad)


def test_hybrid_rejects_partial_load_even_with_lenient_inference():
    old, new = pair()
    with pytest.raises(RuntimeError, match="Missing key"):
        new.load_state_dict(old.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="G_vit_vid_ujit_detail"):
        old.load_state_dict(new.state_dict(), strict=False)


def test_highpass_distinguishes_edge_error_from_brightness():
    from scripts.eval_b2b_ujit import DetailMetrics

    truth = torch.zeros(1, 2, 3, 32, 32)
    mask = torch.ones_like(truth[:, :, :1])
    flat = DetailMetrics(None)
    flat.add(truth + 0.5, truth, mask)
    edges = DetailMetrics(None)
    pred = truth.clone()
    pred[:, 1, :, ::2] = 0.5
    edges.add(pred, truth, mask)
    assert flat.result()["masked_highpass_MAE"] == 0
    assert edges.result()["masked_highpass_MAE"] > 0
    assert edges.result()["temporal_difference_MAE"] > 0


def test_hybrid_load_initializes_ema_and_restores_saved_ema(tmp_path):
    _, net = pair()
    torch.save(net.state_dict(), tmp_path / "latest_net_G_A.pth")
    model = B2BModel.__new__(B2BModel)
    model.netG_A = net
    model.isTrain = True
    model.opt = SimpleNamespace(
        G_vit_vid_ujit_detail=True, train_G_ema=True, train_continue=False
    )
    model.load_networks("latest", str(tmp_path))
    original = net.b2b_model.final_layer.linear.weight.detach().clone()
    torch.testing.assert_close(
        model.netG_A_ema.b2b_model.final_layer.linear.weight, original
    )
    with torch.no_grad():
        model.netG_A_ema.b2b_model.final_layer.linear.weight.add_(1)
    torch.save(model.netG_A_ema.state_dict(), tmp_path / "latest_net_G_A_ema.pth")
    model.opt.train_continue = True
    model.load_networks("latest", str(tmp_path))
    torch.testing.assert_close(
        model.netG_A_ema.b2b_model.final_layer.linear.weight, original + 1
    )
    torch.testing.assert_close(net.b2b_model.final_layer.linear.weight, original)
