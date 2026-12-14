"""Tests for nrdk.framework.callbacks."""

import math
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from lightning import LightningModule, Trainer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nrdk.framework.callbacks import GradientStats, PerformanceMonitor, ZClip


class _RecordingGradModule(nn.Module):
    """`pl_module` stand-in with real parameters and a recording `log_dict`."""

    def __init__(self, n_params: int = 1) -> None:
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.zeros(4)) for _ in range(n_params)])
        self.log_dict_calls: list[tuple[dict, dict]] = []

    def log_dict(self, values: dict, **kwargs) -> None:
        self.log_dict_calls.append((dict(values), kwargs))


class _AccumulatingModule(LightningModule):
    """Trainable `LightningModule` with a recording `log_dict`.

    Used to exercise `GradientStats` through a real `Trainer` run; the
    recording `log_dict` intercepts the callback's logging without needing
    a logger to be attached.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(4, 1)
        self.log_dict_calls: list[tuple[dict, dict]] = []

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        (inputs,) = batch
        return self.layer(inputs).square().mean()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def log_dict(self, dictionary, *args, **kwargs) -> None:
        self.log_dict_calls.append((dict(dictionary), kwargs))


def _before_optimizer_step(
    callback: GradientStats, step: int, pl_module: _RecordingGradModule
) -> None:
    """Call `on_before_optimizer_step` with a lightweight `trainer` stand-in.

    `trainer`/`pl_module` are cast to `Trainer`/`LightningModule` purely to
    satisfy static typing -- `on_before_optimizer_step`'s real signature
    expects those types, but only reads a couple of duck-typed attributes
    from each, so a lightweight stand-in is enough at runtime. `optimizer`
    is unused by the callback, so a placeholder is sufficient.
    """
    trainer = SimpleNamespace(global_step=step)
    callback.on_before_optimizer_step(
        cast(Trainer, trainer), cast(LightningModule, pl_module),
        cast(torch.optim.Optimizer, object()))


# PerformanceMonitor

def test_performance_monitor_logs_cpu_tensors(monkeypatch):
    """Memory stats are logged as CPU tensors, scaled by `units`."""
    monkeypatch.setattr(
        torch.cuda, "memory_stats",
        lambda device: {
            f"{k}_bytes.all.current": 2e9
            for k in ["allocated", "reserved", "active", "inactive_split"]})
    callback = PerformanceMonitor()
    pl_module = _RecordingGradModule()
    trainer = cast(Trainer, SimpleNamespace(global_rank=1))
    callback.on_train_batch_end(
        trainer, cast(LightningModule, pl_module), None, None, 0)

    (logged, _), = pl_module.log_dict_calls
    assert set(logged) == {
        "perf/allocated.1", "perf/reserved.1", "perf/active.1",
        "perf/inactive_split.1"}
    for value in logged.values():
        assert isinstance(value, torch.Tensor)
        assert value.device.type == "cpu"
        assert value.item() == pytest.approx(2.0)


# GradientStats

def test_gradient_stats_does_not_log_before_interval_reached():
    """No stats are logged until `interval` steps have elapsed."""
    callback = GradientStats(interval=4)
    pl_module = _RecordingGradModule()

    for step in range(3):
        pl_module.weights[0].grad = torch.tensor(
            [float(step + 1), 0.0, 0.0, 0.0])
        _before_optimizer_step(callback, step, pl_module)

    assert pl_module.log_dict_calls == []


def test_gradient_stats_logs_analytical_mean_std_min_max():
    """Logged mean/std/min/max match hand-computed values from the norms."""
    interval = 4
    callback = GradientStats(interval=interval, name="grad_norm")
    pl_module = _RecordingGradModule()

    norms = [1.0, 2.0, 3.0, 4.0]
    for step, norm in enumerate(norms):
        # A single nonzero component gives an exact L2 norm of `norm`.
        pl_module.weights[0].grad = torch.tensor([norm, 0.0, 0.0, 0.0])
        _before_optimizer_step(callback, step, pl_module)

    assert len(pl_module.log_dict_calls) == 1
    logged, kwargs = pl_module.log_dict_calls[0]
    assert kwargs == {"on_step": True, "sync_dist": False}

    expected_mean = sum(norms) / len(norms)
    expected_m2 = sum(n**2 for n in norms) / len(norms)
    expected_std = math.sqrt(expected_m2 - expected_mean**2)

    assert logged["grad_norm/mean"] == pytest.approx(expected_mean)
    assert logged["grad_norm/std"] == pytest.approx(expected_std)
    assert logged["grad_norm/min"] == pytest.approx(min(norms))
    assert logged["grad_norm/max"] == pytest.approx(max(norms))


def test_gradient_stats_resets_accumulators_after_logging():
    """The buffered window is cleared after logging."""
    callback = GradientStats(interval=2)
    pl_module = _RecordingGradModule()

    for step, norm in enumerate([1.0, 2.0]):
        pl_module.weights[0].grad = torch.tensor([norm, 0.0, 0.0, 0.0])
        _before_optimizer_step(callback, step, pl_module)

    assert len(pl_module.log_dict_calls) == 1
    assert callback.norms == []


def test_gradient_stats_ignores_parameters_without_grad():
    """Parameters with `grad is None` are excluded from the norm computation."""
    callback = GradientStats(interval=1)
    pl_module = _RecordingGradModule(n_params=2)

    pl_module.weights[0].grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm 5
    pl_module.weights[1].grad = None

    _before_optimizer_step(callback, 0, pl_module)

    logged, _ = pl_module.log_dict_calls[0]
    assert logged["grad_norm/mean"] == pytest.approx(5.0)
    assert logged["grad_norm/min"] == pytest.approx(5.0)
    assert logged["grad_norm/max"] == pytest.approx(5.0)


def test_gradient_stats_combines_norms_across_multiple_parameters():
    """The total norm is computed across all parameters' grads jointly."""
    callback = GradientStats(interval=1)
    pl_module = _RecordingGradModule(n_params=2)

    pl_module.weights[0].grad = torch.tensor([3.0, 0.0, 0.0, 0.0])
    pl_module.weights[1].grad = torch.tensor([4.0, 0.0, 0.0, 0.0])

    _before_optimizer_step(callback, 0, pl_module)

    logged, _ = pl_module.log_dict_calls[0]
    # Concatenated vector norm: sqrt(3^2 + 4^2) == 5.
    assert logged["grad_norm/mean"] == pytest.approx(5.0)


def test_gradient_stats_logs_once_per_optimizer_step_under_accumulation():
    """Gradient accumulation yields one measurement per optimizer step."""
    torch.manual_seed(0)
    pl_module = _AccumulatingModule()
    callback = GradientStats(interval=2, name="grad_norm")
    trainer = Trainer(
        accumulate_grad_batches=4, max_epochs=1, callbacks=[callback],
        accelerator="cpu", devices=1, logger=False,
        enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False)

    dataset = TensorDataset(torch.randn(8, 4))
    trainer.fit(pl_module, DataLoader(dataset, batch_size=1))

    # 8 batches accumulated 4 at a time is 2 optimizer steps, so `interval=2`
    # closes exactly one window. Measuring on a backward hook would instead
    # see 8 measurements, and close four.
    assert trainer.global_step == 2
    assert len(pl_module.log_dict_calls) == 1

    logged, kwargs = pl_module.log_dict_calls[0]
    assert kwargs == {"on_step": True, "sync_dist": False}
    # The two steps have distinct norms, and for a two-sample window the mean
    # and std are exactly the midpoint and half-spread of the extremes.
    assert logged["grad_norm/min"] < logged["grad_norm/max"]
    assert logged["grad_norm/mean"] == pytest.approx(
        (logged["grad_norm/min"] + logged["grad_norm/max"]) / 2)
    assert logged["grad_norm/std"] == pytest.approx(
        (logged["grad_norm/max"] - logged["grad_norm/min"]) / 2)


# ZClip

def _norm_sequence(n: int, seed: int) -> list[float]:
    """Gradient norms with a noisy baseline and occasional spikes."""
    g = torch.Generator().manual_seed(seed)
    norms = 0.5 + 0.1 * torch.randn(n, generator=g).abs()
    spikes = torch.rand(n, generator=g) < 0.1
    scale = 3 + 10 * torch.rand(n, generator=g)
    return torch.where(spikes, norms * scale, norms).tolist()


@pytest.mark.parametrize("kwargs", [
    {"mode": "zscore", "clip_option": "adaptive_scaling",
     "skip_update_on_spike": True, "z_thresh": 2.0},
    {"mode": "zscore", "clip_option": "adaptive_scaling", "clip_factor": 0.7},
    {"mode": "zscore", "clip_option": "mean", "skip_update_on_spike": True},
    {"mode": "percentile"},
    {"mode": "zscore", "max_grad_norm": None},
])
def test_zclip_matches_reference(kwargs):
    """Clipped gradients and EMA statistics match the `zclip` package."""
    zclip = pytest.importorskip("zclip")
    kwargs: dict[str, Any] = {"warmup_steps": 10, "alpha": 0.9, **kwargs}
    ours = ZClip(**kwargs)
    reference = zclip.ZClip(**kwargs)

    model = nn.Linear(8, 4)
    params = list(model.parameters())
    g = torch.Generator().manual_seed(0)
    for norm in _norm_sequence(200, seed=1):
        grads = [torch.randn(p.shape, generator=g) for p in params]
        total = torch.cat([x.flatten() for x in grads]).norm()
        grads = [x * (norm / total) for x in grads]

        clipped = [x.clone() for x in grads]
        ours.clip(clipped)
        for p, x in zip(params, grads):
            p.grad = x.clone()
        reference.step(model)

        for p, x in zip(params, clipped):
            assert p.grad is not None
            assert torch.allclose(x, p.grad, rtol=1e-4, atol=1e-6)
        if reference.initialized:
            assert ours.mean is not None and ours.var is not None
            assert ours.mean.item() == pytest.approx(reference.mean, rel=1e-4)
            assert ours.var.item() == pytest.approx(reference.var, rel=1e-3)


def test_zclip_ignores_nonfinite_norms():
    """A non-finite step neither poisons the statistics nor stops clipping."""
    callback = ZClip(warmup_steps=4, alpha=0.9, z_thresh=2.0)
    param = nn.Parameter(torch.zeros(4))
    for norm in [0.5, 0.6, float("nan"), 0.5, 0.55, float("inf"), 0.5]:
        param.grad = torch.full((4,), norm / 2)
        callback.clip([param.grad])
        if callback.mean is not None and callback.var is not None:
            assert math.isfinite(callback.mean.item())
            assert math.isfinite(callback.var.item())

    # A spike is still clipped after the non-finite steps.
    param.grad = torch.full((4,), 50.0)
    callback.clip([param.grad])
    assert param.grad.norm().item() < 1.0


def test_zclip_rejects_unknown_options():
    """Unknown modes and clip options raise."""
    with pytest.raises(ValueError):
        ZClip(mode="foo")
    with pytest.raises(ValueError):
        ZClip(mode="zscore", clip_option="foo")
