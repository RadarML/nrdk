"""Pytorch lightning callbacks."""

from time import perf_counter

import torch
from lightning.pytorch.callbacks import Callback


class PerformanceMonitor(Callback):
    """Callback to log performance statistics.

    Logs the following metrics (namespaced with the specified `name`):

    - `step_time`: duration of each step, in seconds
    - `throughput`: training step throughput, in steps per second.
    - `{allocated|reserved|active|inactive_split}.{global_rank}`: memory usage
        statistics for each GPU, in the specified `units` (default: GB).

    !!! info

        This is equivalent to
        [`DeviceStatsMonitor`][lightning.pytorch.callbacks.], though with a
        bit more polish and only recording at the end of each batch.

    Args:
        units: memory units to use for logging; defaults to 1e9 (GB).
        name: namespace to log metric under (i.e., `{name}/{metric}`).
    """

    def __init__(self, units: float = 1e9, name: str = "perf") -> None:
        self.units = units
        self.name = name

    def on_train_batch_start(
        self, trainer, pl_module, batch, batch_idx
    ) -> None:
        if trainer.global_rank == 0:
            self._start = perf_counter()

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx
    ) -> None:
        if trainer.global_rank == 0:
            duration = perf_counter() - self._start
            pl_module.log_dict({
                f"{self.name}/step_time": torch.tensor(duration),
                f"{self.name}/throughput": torch.tensor(1 / duration)
            }, on_step=True)

        # Logged as CPU tensors: Lightning copies Python floats to the GPU
        # with a blocking copy, which would sync with the GPU every step.
        stats = torch.cuda.memory_stats(device=trainer.global_rank)
        stats = {
            f"{self.name}/{k}.{trainer.global_rank}":
            torch.tensor(stats[f"{k}_bytes.all.current"] / self.units)
            for k in ["allocated", "reserved", "active", "inactive_split"]
        }
        pl_module.log_dict(stats, on_step=True)


class GradientStats(Callback):
    """Callback to log gradient statistics.

    Logs the following metrics with respect to the l2 norm of gradients
    (namespaced with the specified `name`), calculated across the specified
    `interval`:

    - `mean`: mean across the specified interval
    - `std`: standard deviation
    - `min`, `max`: minimum and maximum values

    Args:
        interval: interval (in steps) over which to calculate statistics.
        name: namespace to log metric under (i.e., `{name}/{metric}`).
    """

    def __init__(self, interval: int = 100, name: str = "grad_norm") -> None:
        self.interval = interval
        self.name = name

        # Buffer (instead of accumulating) for numerical stability
        # The memory overhead should be negligible.
        self.norms: list[torch.Tensor] = []

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        # We use the `on_before_optimizer_step` hook instead of a backward hook
        # so that gradient accumulation gives a single measurement per logical
        # step.
        # - Gradients should be synchronized across shards already.
        # - If AMP is used, the gradients are unscaled at this point, and are
        #   not yet clipped.
        # Norms stay on the device until the end of the interval; calling
        # `.item()` every step would block on the GPU every step.
        self.norms.append(torch.nn.utils.get_total_norm(
            p.grad for p in pl_module.parameters() if p.grad is not None
        ).detach())

        if len(self.norms) >= self.interval:
            norms = torch.stack(self.norms).float().cpu().numpy()
            stats = {
                f"{self.name}/mean": float(norms.mean()),
                f"{self.name}/std": float(norms.std()),
                f"{self.name}/min": float(norms.min()),
                f"{self.name}/max": float(norms.max()),
            }
            # Synchronization not necessary!
            pl_module.log_dict(stats, on_step=True, sync_dist=False)

            self.norms.clear()


class ZClip(Callback):
    """Adaptive gradient clipping (ZClip) without host-device syncs.

    Reimplements [ZClip](https://github.com/bluorion-com/ZClip) with the
    same parameters and behavior, but keeps the gradient norm and its running
    statistics on the device, so the training loop never waits on the GPU.

    For the first `warmup_steps` steps, gradients are only clipped to
    `max_grad_norm`; the EMA mean and variance of the gradient norm are then
    initialized from those steps. Afterwards, a norm is a spike if its
    z-score exceeds `z_thresh` (`mode="zscore"`), or if it exceeds
    `mean + z_thresh * std` (`mode="percentile"`). Spikes are clipped to:

    - `mode="percentile"`: `mean + z_thresh * std`.
    - `clip_option="adaptive_scaling"`:
        `(mean + z_thresh * std / (z / z_thresh)) * clip_factor`.
    - `clip_option="mean"`: `mean`.

    `max_grad_norm` is applied on top of this.

    !!! info

        Unlike the reference implementation, non-finite gradient norms are
        excluded from the EMA statistics (and from the warmup initialization),
        so that a single non-finite step does not disable clipping for the
        rest of training.

    Args:
        alpha: EMA smoothing factor.
        z_thresh: spike threshold.
        max_grad_norm: maximum gradient norm; `None` to disable.
        eps: added to the standard deviation when computing z-scores.
        warmup_steps: number of steps before EMA initialization.
        mode: `zscore` or `percentile`.
        clip_option: `adaptive_scaling` or `mean`; only used by `zscore`.
        clip_factor: threshold multiplier for `adaptive_scaling`.
        skip_update_on_spike: do not update the EMA statistics on spikes.
    """

    def __init__(
        self, alpha: float = 0.97, z_thresh: float = 2.5,
        max_grad_norm: float | None = 1.0, eps: float = 1e-6,
        warmup_steps: int = 25, mode: str = "zscore",
        clip_option: str = "adaptive_scaling", clip_factor: float = 1.0,
        skip_update_on_spike: bool = False
    ) -> None:
        mode = mode.lower()
        clip_option = clip_option.lower()
        if mode not in ("zscore", "percentile"):
            raise ValueError(f"Unknown ZClip mode: {mode}")
        if mode == "zscore" and clip_option not in ("adaptive_scaling", "mean"):
            raise ValueError(f"Unknown ZClip clip_option: {clip_option}")

        self.alpha = alpha
        self.z_thresh = z_thresh
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.warmup_steps = warmup_steps
        self.mode = mode
        self.clip_option = clip_option
        self.clip_factor = clip_factor
        self.skip_update_on_spike = skip_update_on_spike

        self.buffer: list[torch.Tensor] = []
        self.mean: torch.Tensor | None = None
        self.var: torch.Tensor | None = None

    def _threshold(
        self, norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the spike mask and the clipping threshold for spikes."""
        if self.mode == "percentile":
            threshold = mean + self.z_thresh * std
            return norm > threshold, threshold

        z = (norm - mean) / (std + self.eps)
        if self.clip_option == "mean":
            threshold = mean
        else:
            # `eta` is only meaningful (positive) for spikes; other values
            # are discarded by the caller.
            eta = z / self.z_thresh
            threshold = (
                mean + self.z_thresh * std / eta) * self.clip_factor
        return z > self.z_thresh, threshold

    def clip(self, grads: list[torch.Tensor]) -> torch.Tensor:
        """Clip gradients in place and update the statistics.

        Args:
            grads: gradients to clip.

        Returns:
            Gradient norm before clipping.
        """
        norm = torch.nn.utils.get_total_norm(grads).float()

        if self.mean is None or self.var is None:
            self.buffer.append(norm.detach())
            if len(self.buffer) >= self.warmup_steps:
                norms = torch.stack(self.buffer)
                finite = torch.isfinite(norms)
                n = finite.sum()
                safe = torch.where(finite, norms, 0.0)
                self.mean = safe.sum() / n
                self.var = torch.where(
                    finite, (safe - self.mean) ** 2, 0.0).sum() / n
                self.buffer = []
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grads_with_norm_(
                    grads, self.max_grad_norm, norm)
            return norm

        spike, threshold = self._threshold(
            norm, self.mean, self.var.sqrt())
        clip_val = torch.where(spike, threshold, norm)
        effective = (
            clip_val if self.max_grad_norm is None
            else clip_val.clamp(max=self.max_grad_norm))
        coef = torch.where(
            norm > effective, effective / (norm + 1e-6), 1.0)
        torch._foreach_mul_(grads, coef)  # type: ignore

        update = torch.isfinite(norm)
        if self.skip_update_on_spike:
            update = update & ~spike
        mean = self.alpha * self.mean + (1 - self.alpha) * clip_val
        var = (
            self.alpha * self.var
            + (1 - self.alpha) * (clip_val - mean) ** 2)
        self.mean = torch.where(update, mean, self.mean)
        self.var = torch.where(update, var, self.var)
        return norm

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        if len(grads) > 0:
            self.clip(grads)
