import argparse
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.append(sys.path[0] + "/..")

from models.b2b_model import B2BModel
from models.modules.perceptual_dino import DINOPerceptualLoss


class FakeDINOBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = 3
        self.scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    def forward_features(self, img):
        pooled = F.adaptive_avg_pool2d(img * self.scale, (2, 2))
        tokens = pooled.flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": F.normalize(tokens, dim=-1)}


def test_b2b_parser_accepts_dino_perceptual_loss():
    parser = argparse.ArgumentParser()
    parser = B2BModel.modify_commandline_options(parser, is_train=True)

    opt = parser.parse_args(
        [
            "--alg_b2b_perceptual_loss",
            "DINO",
            "--alg_b2b_dino_model",
            "dinov2_vitb14_reg",
            "--alg_b2b_dino_resize_resolution",
            "112",
        ]
    )

    assert opt.alg_b2b_perceptual_loss == ["DINO"]
    assert opt.alg_b2b_dino_model == "dinov2_vitb14_reg"
    assert opt.alg_b2b_dino_resize_resolution == 112


def test_dino_perceptual_loss_zero_for_identical_inputs(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDINOBackbone())
    criterion = DINOPerceptualLoss(resize_resolution=16)

    target = torch.ones(2, 3, 8, 8)
    pred = target.clone().requires_grad_(True)

    loss = criterion(target, pred)

    assert torch.isclose(loss, torch.zeros_like(loss), atol=1e-6)
    loss.backward()
    assert pred.grad is not None


def test_dino_perceptual_loss_positive_for_different_inputs(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDINOBackbone())
    criterion = DINOPerceptualLoss(resize_resolution=16)

    target = torch.ones(2, 3, 8, 8)
    pred = -torch.ones(2, 3, 8, 8)

    loss = criterion(target, pred)

    assert loss > 0.5


def test_dino_perceptual_loss_rejects_non_rgb_inputs(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDINOBackbone())
    criterion = DINOPerceptualLoss(resize_resolution=16)

    with pytest.raises(ValueError, match="3-channel"):
        criterion(torch.ones(1, 1, 8, 8), torch.ones(1, 1, 8, 8))


def test_b2b_compute_perceptual_losses_includes_dino():
    class ConstantCriterion(torch.nn.Module):
        def forward(self, target, pred):
            return torch.tensor(0.25, device=target.device)

    model = B2BModel.__new__(B2BModel)
    model.opt = SimpleNamespace(alg_b2b_perceptual_loss=["DINO"])
    model.criterionDINO = ConstantCriterion()

    lpips_loss, dists_loss, dino_loss = B2BModel._compute_perceptual_losses(
        model,
        torch.ones(1, 3, 8, 8),
        torch.zeros(1, 3, 8, 8),
    )

    assert lpips_loss.item() == 0.0
    assert dists_loss.item() == 0.0
    assert dino_loss.item() == pytest.approx(0.25)


def test_dino_encoder_ddp_loads_rank0_before_barrier_and_uses_nccl_device_ids(
    monkeypatch,
):
    from models.modules.perceptual_dino import DINOEncoder

    for rank, expected_events in [
        (0, [("load", "dinov2_vitb14_reg"), ("barrier", [2])]),
        (1, [("barrier", [2]), ("load", "dinov2_vitb14_reg")]),
    ]:
        events = []

        def fake_load(repo, name, trust_repo=True):
            events.append(("load", name))
            return FakeDINOBackbone()

        def fake_barrier(device_ids=None):
            events.append(("barrier", device_ids))

        monkeypatch.setattr(torch.hub, "load", fake_load)
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        monkeypatch.setattr(torch.distributed, "get_backend", lambda: "nccl")
        monkeypatch.setattr(torch.distributed, "barrier", fake_barrier)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

        encoder = DINOEncoder(model="dinov2_vitb14_reg")
        assert isinstance(encoder.model, FakeDINOBackbone)
        assert events == expected_events


def test_dino_encoder_ddp_gloo_barrier_omits_device_ids(monkeypatch):
    from models.modules.perceptual_dino import DINOEncoder

    barrier_kwargs = []

    def fake_barrier(*args, **kwargs):
        barrier_kwargs.append((args, kwargs))

    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakeDINOBackbone())
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(torch.distributed, "barrier", fake_barrier)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    DINOEncoder(model="dinov2_vitb14_reg")
    assert barrier_kwargs == [((), {})]


def test_util_mkdir_is_race_safe(tmp_path):
    from util import util

    target = tmp_path / "web" / "images"
    util.mkdir(str(target))
    # Calling again when directory already exists must not raise FileExistsError
    util.mkdir(str(target))
    util.mkdirs([str(target), str(tmp_path / "web")])
    assert target.is_dir()


def test_train_step_batch_size_stays_rank_consistent_under_ddp():
    from train import get_step_batch_size

    ddp_opt = SimpleNamespace(gpu_ids=[0, 1, 2], train_batch_size=4)
    # Even if collate_fn dropped a sample on one rank (current_batch_size=3),
    # DDP step batch size must stay identical across all ranks.
    assert get_step_batch_size(ddp_opt, current_batch_size=4) == 12
    assert get_step_batch_size(ddp_opt, current_batch_size=3) == 12

    single_opt = SimpleNamespace(gpu_ids=[0], train_batch_size=4)
    assert get_step_batch_size(single_opt, current_batch_size=3) == 3
