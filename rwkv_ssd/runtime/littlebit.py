"""LittleBit initialization and direct factor execution for ordinary RWKV-7 FFNs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass(frozen=True)
class PackedLittleBitPath:
    """One path of Eq. 4: signs stored one bit each, scales stored as FP16."""

    out_features: int
    in_features: int
    rank: int
    u_bits: bytes
    v_bits: bytes
    h: torch.Tensor
    g: torch.Tensor
    latent: torch.Tensor

    @property
    def payload_bytes(self) -> int:
        return len(self.u_bits) + len(self.v_bits) + 2 * (
            self.out_features + self.in_features + self.rank
        )

    def prepare(self, device: torch.device) -> LittleBitPath:
        def unpack(bits: bytes, rows: int) -> torch.Tensor:
            signs = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), count=rows * self.rank)
            signs = signs.astype(np.float32).reshape(rows, self.rank)
            signs *= 2
            signs -= 1
            return torch.from_numpy(signs).to(device=device)

        return LittleBitPath(
            unpack(self.u_bits, self.out_features).T,
            unpack(self.v_bits, self.in_features),
            self.h.to(device=device, dtype=torch.float32),
            self.g.to(device=device, dtype=torch.float32),
            self.latent.to(device=device, dtype=torch.float32),
        )


@dataclass(frozen=True)
class LittleBitPath:
    u_t: torch.Tensor
    v: torch.Tensor
    h: torch.Tensor
    g: torch.Tensor
    latent: torch.Tensor

    @property
    def resident_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (
            self.u_t, self.v, self.h, self.g, self.latent
        ))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((((x * self.g) @ self.v) * self.latent) @ self.u_t) * self.h


@dataclass(frozen=True)
class LittleBitProjection:
    input_factor: torch.Tensor
    output_factor: torch.Tensor

    @classmethod
    def prepare(
        cls, paths: tuple[PackedLittleBitPath, ...], device: torch.device,
        *, dtype: torch.dtype = torch.float32,
    ) -> LittleBitProjection:
        """Fold fixed scales and concatenate paths before uploading the factors."""
        inputs, outputs = [], []
        for packed in paths:
            path = packed.prepare(torch.device("cpu"))
            inputs.append(path.v * path.g[:, None])
            outputs.append(path.u_t * (path.latent[:, None] * path.h))
        # For W = A1 @ B1 + A2 @ B2, stacking the input factors side by
        # side and the output factors vertically keeps the sum in two matmuls.
        left = inputs[0] if len(inputs) == 1 else torch.cat(inputs, dim=1)
        right = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return cls(
            left.contiguous().to(device=device, dtype=dtype),
            right.contiguous().to(device=device, dtype=dtype),
        )

    @property
    def resident_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.input_factor, self.output_factor))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        latent = x.to(dtype=self.input_factor.dtype) @ self.input_factor
        return (latent @ self.output_factor).to(dtype=x.dtype)


def packed_factor_bytes(rows: int, cols: int, rank: int, *, latent_scales: bool = True) -> int:
    return (rows * rank + 7) // 8 + (cols * rank + 7) // 8 + 2 * (
        rows + cols + (rank if latent_scales else 0)
    )


def ranks_for_budget(shape: tuple[int, int], bpw: float, *, residual_fraction: float) -> tuple[int, int]:
    """Largest rank pair within a bit budget including both paths' FP16 scales."""
    rows, cols = shape
    if not 0 < bpw <= 2 or not 0 <= residual_fraction < 1:
        raise ValueError("invalid bit budget or residual fraction")
    best: tuple[int, int] | None = None
    for total in range(1, 2 * min(rows, cols) + 1):
        tail = max(1, round(total * residual_fraction)) if residual_fraction else 0
        head = total - tail
        if not 1 <= head <= min(rows, cols) or tail > min(rows, cols):
            continue
        size = packed_factor_bytes(rows, cols, head)
        if tail:
            size += packed_factor_bytes(rows, cols, tail)
        if 8 * size <= bpw * rows * cols:
            best = (head, tail)
    if best is None:
        raise ValueError("bit budget cannot fit the minimum rank and scales")
    return best


def _rank_one_magnitudes(
    factor: torch.Tensor, *, iterations: int = 12
) -> tuple[torch.Tensor, torch.Tensor]:
    # Positive power iteration for the leading singular vectors.  Normalize
    # the row scale to at most one and carry the remaining magnitude in latent.
    if not 1 <= iterations <= 64:
        raise ValueError("magnitude power iterations must be in 1..64")
    magnitude = factor.abs()
    axis = magnitude.new_ones((magnitude.shape[1],))
    for _ in range(iterations):
        row = magnitude @ axis
        axis = magnitude.T @ row
        axis = axis / axis.norm().clamp_min(torch.finfo(axis.dtype).tiny)
    row = magnitude @ axis
    peak = row.max().clamp_min(torch.finfo(row.dtype).tiny)
    return row / peak, axis * peak


@torch.no_grad()
def fit_projection(
    weight: torch.Tensor,
    rank: int,
    *,
    residual_rank: int = 0,
    seed: int = 0,
    input_scale: torch.Tensor | None = None,
    alignment_steps: int = 0,
) -> tuple[tuple[PackedLittleBitPath, ...], float]:
    """Fit Dual-SVID and optionally fit a second path to the rounded residual.

    Consumes checkpoint layout [out, in]. Uses randomized truncated SVD on
    CPU. An optional diagonal input metric weights errors by activation
    energy without changing the stored layout or the number of factors.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("LittleBit expects a floating-point matrix [out, in]")
    if not 1 <= rank <= min(weight.shape) or not 0 <= residual_rank <= min(weight.shape):
        raise ValueError("LittleBit ranks must fit within the projection dimensions")
    if not 0 <= alignment_steps <= 50 or (alignment_steps and max(rank, residual_rank) > 384):
        raise ValueError("latent alignment supports up to 50 iterations and rank 384")
    remaining = weight.detach().to(device="cpu", dtype=torch.float32, copy=True)
    if input_scale is not None:
        input_scale = input_scale.detach().to(device="cpu", dtype=torch.float32)
        if input_scale.shape != remaining.shape[1:] or not bool(
            (input_scale.isfinite() & (input_scale > 0)).all()
        ):
            raise ValueError("input scales must be finite positive values, one per input feature")
        remaining.mul_(input_scale)
    original_norm = float(torch.linalg.vector_norm(remaining))
    if not np.isfinite(original_norm):
        raise ValueError("LittleBit cannot fit a non-finite projection")
    paths: list[PackedLittleBitPath] = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for path_index, path_rank in enumerate((rank, residual_rank)):
            if path_rank == 0:
                continue
            u, singular, v = torch.svd_lowrank(
                remaining, q=min(min(weight.shape), path_rank + 8), niter=3
            )
            root = singular[:path_rank].sqrt()
            left = u[:, :path_rank] * root
            right = v[:, :path_rank] * root
            if alignment_steps:
                # LittleBit-2 initialization only: the same orthogonal
                # rotation on both factors preserves their unrounded product.
                generator = torch.Generator(device="cpu").manual_seed(seed + 104729 + path_index)
                rotation = torch.linalg.qr(torch.randn(path_rank, path_rank, generator=generator)).Q
                joint = torch.cat((left, right), dim=0)
                for _ in range(alignment_steps):
                    signs = (joint @ rotation).ge(0).float().mul_(2).sub_(1)
                    a, _, b = torch.linalg.svd(joint.T @ signs, full_matrices=False)
                    rotation = a @ b
                left, right = left @ rotation, right @ rotation
            h, latent_u = _rank_one_magnitudes(left)
            g, latent_v = _rank_one_magnitudes(right)
            latent = (latent_u * latent_v).half()
            if not bool(torch.isfinite(latent).all()):
                raise ValueError("LittleBit latent scales exceed FP16 range")
            paths.append(PackedLittleBitPath(
                weight.shape[0], weight.shape[1], path_rank,
                np.packbits(left.ge(0).numpy()).tobytes(),
                np.packbits(right.ge(0).numpy()).tobytes(),
                h.half(), g.half(), latent,
            ))
            path = paths[-1].prepare(torch.device("cpu"))
            right_scaled = path.v.T * path.g
            # Subtract the effective weight using row blocks; never allocate
            # a second full matrix for the approximation, even during fit.
            for start in range(0, remaining.shape[0], 256):
                rows = slice(start, start + 256)
                left_scaled = (path.u_t.T[rows] * path.h[rows, None]) * path.latent
                remaining[rows].addmm_(left_scaled, right_scaled, alpha=-1.0)
    error = float(torch.linalg.vector_norm(remaining)) / original_norm if original_norm else 0.0
    if input_scale is not None:
        paths = [replace(path, g=(path.g.float() / input_scale).half()) for path in paths]
        if not all(bool(path.g.isfinite().all()) for path in paths):
            raise ValueError("unweighted input scales exceed FP16 range")
    return tuple(paths), error


def cmix_factored(
    x: torch.Tensor,
    previous: torch.Tensor,
    mix: torch.Tensor,
    projections: tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ordinary RWKV-7 channel mix with factored key and value projections."""
    if x.ndim == 1:
        shifted, last = previous, x
    else:
        shifted, last = torch.cat((previous.unsqueeze(0), x[:-1]), dim=0), x[-1]
    key, value = projections
    return value(torch.relu(key(x + (shifted - x) * mix)).square()), last
