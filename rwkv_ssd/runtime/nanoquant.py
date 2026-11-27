"""Bounded NanoQuant LB-ADMM initialization for individual RWKV matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from rwkv_ssd.runtime.littlebit import PackedLittleBitPath, _rank_one_magnitudes, packed_factor_bytes


def nano_rank(rows: int, cols: int, bpw: float) -> int:
    if not 0 < bpw <= 2:
        raise ValueError("expected a bit budget in (0, 2]")
    return next((r for r in range(min(rows, cols), 0, -1)
                 if 8 * packed_factor_bytes(rows, cols, r, latent_scales=False) <= rows * cols * bpw), 0)


def _project(x: torch.Tensor, *, magnitude_iterations: int = 12) -> torch.Tensor:
    row, column = _rank_one_magnitudes(x, iterations=magnitude_iterations)
    return (row[:, None] * column) * x.ge(0).float().mul_(2).sub_(1)


def _solve(other: torch.Tensor, target: torch.Tensor, prior: torch.Tensor,
           dual: torch.Tensor, rho: float) -> torch.Tensor:
    # Ridge-stabilized least squares with the other factor's latent columns normalized.
    normalized = other / other.norm(dim=0).clamp_min(1e-8)
    system = normalized.T @ normalized
    system.diagonal().add_(rho * float(system.diagonal().mean()) + 0.03)
    rhs = target @ normalized + rho * (prior - dual)
    return torch.cholesky_solve(rhs.T, torch.linalg.cholesky(system)).T.contiguous()


@dataclass(frozen=True)
class CurvatureSketch:
    """Tempered second moment with flat complement and measured top directions."""

    basis: torch.Tensor
    eigenvalues: torch.Tensor
    floor: float

    @classmethod
    def from_samples(cls, samples: torch.Tensor, rank: int = 12) -> CurvatureSketch:
        x = samples.cpu().float()
        if x.ndim != 2 or not x.shape[0] or not x.shape[1] or rank < 1:
            raise ValueError("curvature samples must be a non-empty matrix and rank must be positive")
        if not bool(x.isfinite().all()):
            raise ValueError("curvature samples must be finite")
        # Calibration usually has far fewer rows than RWKV has features. In
        # that regime the sample Gram matrix is much smaller than an SVD of
        # the rectangular activation matrix; recover only the right basis we
        # need for the curvature sketch.
        if x.shape[0] <= x.shape[1]:
            gram = x @ x.T
            gram = (gram + gram.T) * 0.5
            values, vectors = torch.linalg.eigh(gram)
            order = values.argsort(descending=True)
            values = values[order].clamp_min_(0)
            vectors = vectors[:, order]
            k = min(rank, values.numel())
            singular = values[:k].sqrt()
            basis = x.T @ vectors[:, :k]
            basis = basis / singular.clamp_min(torch.finfo(x.dtype).eps)[None, :]
            # Remove tiny numerical components from zero singular directions.
            basis = torch.where(singular[None, :] > torch.finfo(x.dtype).eps, basis, 0.)
            total_energy = gram.diagonal().sum()
        else:
            _, singular, vh = torch.linalg.svd(x, full_matrices=False)
            k = min(rank, singular.numel())
            basis = vh[:k].T.contiguous()
            values = singular.square()
            total_energy = values.sum()
        mean = float(total_energy.clamp_min(1e-12)) / x.shape[1]
        # Temper after shrinkage; use the mean as the background curvature.
        # Cap the ratio because this small sample is not a full Fisher fit.
        eigenvalues = (0.5 + 0.5 * values[:k] / mean).clamp(1, 16).sqrt()
        return cls(basis.contiguous(), eigenvalues, 1.)

    def apply(self, matrix: torch.Tensor) -> torch.Tensor:
        return self.floor * matrix + self.basis @ ((self.eigenvalues - self.floor)[:, None] * (self.basis.T @ matrix))


def _sylvester(other, target, prior, dual, rho, left, right):
    normalized = other / other.norm(dim=0).clamp_min(1e-8)
    r_other = right.apply(normalized)
    gram = normalized.T @ r_other
    nu, basis = torch.linalg.eigh((gram + gram.T) * 0.5)
    nu.clamp_min_(0)
    rhs = (target @ normalized + rho * (prior - dual)) @ basis
    alpha = rho + 0.03
    flat = 1. / (alpha + left.floor * nu)
    correction = 1. / (alpha + left.eigenvalues[:, None] * nu) - flat
    return ((rhs * flat + left.basis @ ((left.basis.T @ rhs) * correction)) @ basis.T).contiguous()


@torch.no_grad()
def fit_nanoquant(
    weight: torch.Tensor, rank: int, *, input_scale: torch.Tensor,
    output_scale: torch.Tensor | None = None, steps: int = 40, seed: int = 0,
    curvature: tuple[CurvatureSketch, CurvatureSketch] | None = None,
    max_weights: int = 4_000_000,
    magnitude_iterations: int = 12,
) -> tuple[PackedLittleBitPath, float]:
    """Solve the bounded LB-ADMM initialization, with two stored FP16 scale vectors.

    Scales are square roots of regularized diagonal metrics. There is no latent
    scale on disk: the compatible execution path synthesizes a vector of ones.
    """
    w = weight.detach().cpu().float()
    if (w.ndim != 2 or w.numel() > max_weights or not 1 <= rank <= min(w.shape)
            or not 1 <= steps <= 400 or not 1 <= magnitude_iterations <= 64):
        raise ValueError("LB-ADMM requires a valid rank, 1–400 steps, 1–64 magnitude iterations and an in-limit matrix")
    rows, cols = w.shape
    act = input_scale.cpu().float()
    grad = torch.ones(rows) if output_scale is None else output_scale.cpu().float()
    if act.shape != (cols,) or grad.shape != (rows,) or not all(
        bool((s.isfinite() & (s > 0)).all()) for s in (act, grad)
    ) or not bool(w.isfinite().all()):
        raise ValueError("invalid LB-ADMM weights or diagonal scales")
    norm = float(w.norm())
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(rows, rank, generator=generator)
    b = torch.randn(cols, rank, generator=generator)
    za, zb = (_project(a, magnitude_iterations=magnitude_iterations),
              _project(b, magnitude_iterations=magnitude_iterations))
    da, db = a - za, b - zb
    target = (w * act) * grad[:, None]
    if curvature is not None:
        ci, co = curvature
        metric_target = co.apply(ci.apply(target.T).T)
    for step in range(steps):
        rho = 0.1 + 0.9 * step / max(steps - 1, 1)
        if curvature is None:
            a = _solve(zb, target, za, da, rho)
            b = _solve(za, target.T, zb, db, rho)
        else:
            a = _sylvester(zb, metric_target, za, da, rho, co, ci)
            b = _sylvester(za, metric_target.T, zb, db, rho, ci, co)
        za, zb = (_project(a + da, magnitude_iterations=magnitude_iterations),
                  _project(b + db, magnitude_iterations=magnitude_iterations))
        da.add_(a - za)
        db.add_(b - zb)

    a = za / grad[:, None]
    b = zb / act[:, None]
    balance = (b.norm().clamp_min(1e-8) / a.norm().clamp_min(1e-8)).sqrt()
    a = (a * balance) / za.norm(dim=0).clamp_min(1e-8)
    b = b / balance
    h = a.abs().mean(1)
    g = b.abs().mean(1)
    a_sign, b_sign = a.ge(0), b.ge(0)
    u = a_sign.float().mul_(2).sub_(1)
    v = b_sign.float().mul_(2).sub_(1)
    # Fit one global gain in the same preconditioned norm after exporting to
    # NanoQuant's scale/binary/binary/scale format. Fold it into h for free.
    reconstructed = ((u * h[:, None]) @ (v * g[:, None]).T)
    scaled = (reconstructed * act) * grad[:, None]
    metric_scaled = scaled if curvature is None else co.apply(ci.apply(scaled.T).T)
    h = (h * ((metric_scaled * target).sum() / (metric_scaled * scaled).sum().clamp_min(1e-12))).half()
    g = g.half()
    if not bool(h.isfinite().all() and g.isfinite().all()):
        raise ValueError("LB-ADMM export scales overflowed")
    decoded = (u * h.float()[:, None]) @ (v * g.float()[:, None]).T
    error = float((decoded - w).norm()) / norm if norm else 0.0
    return PackedLittleBitPath(rows, cols, rank, np.packbits(a_sign.numpy()).tobytes(),
                               np.packbits(b_sign.numpy()).tobytes(), h, g,
                               torch.ones(rank, dtype=torch.float16)), error
