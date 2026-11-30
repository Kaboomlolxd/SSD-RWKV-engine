"""Layer-wise bridge to the external Albatross faster3a_2607 CUDA kernels."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType
from uuid import uuid4

import torch
from torch.nn import functional as F

from rwkv_ssd.runtime.errors import BackendNotAvailableError


_EXTENSION_LOCK = Lock()
_LOADED_EXTENSIONS: dict[Path, set[str]] = {}
_PROJECTIONS = ("receptance.weight", "key.weight", "value.weight", "output.weight")


def _load_runner(source: Path) -> ModuleType:
    # The runner keeps width, layer count, dispatch tables and WKV mode in
    # module globals. A private module namespace makes those settings per model.
    name = f"_ssd_albatross_2607_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise BackendNotAvailableError(f"Could not import Albatross runner from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


@dataclass
class _Activation:
    hidden: torch.Tensor
    path: object
    ffn_residual: torch.Tensor | None = None
    first_value: torch.Tensor | None = None


class Albatross2607:
    # Limit transient activation memory and keep cancellation points between
    # chunks for long prompts. Each chunk reads each block only once.
    prefill_chunk_tokens = 128

    def __init__(self, source: Path, metadata: dict, device: torch.device) -> None:
        upstream = _load_runner(source)
        upstream.L = int(metadata["n_layer"])
        upstream.C = int(metadata["n_embd"])
        upstream.V = int(metadata["vocab_size"])
        upstream.H, remainder = divmod(upstream.C, upstream.HEAD_SIZE)
        if remainder or upstream.H == 0:
            raise BackendNotAvailableError(
                f"Albatross requires width divisible by {upstream.HEAD_SIZE}, got {upstream.C}"
            )
        with torch.cuda.device(device):
            capability = torch.cuda.get_device_capability(device)
            mode = os.environ.get("ALBATROSS_WKV_MODE", "").strip() or (
                "fp16" if capability >= (8, 0) else "fp32io16"
            )
            if mode not in {"fp16", "fp32io16"}:
                raise BackendNotAvailableError("ALBATROSS_WKV_MODE must be fp16 or fp32io16")
            if mode == "fp16" and capability < (8, 0):
                raise BackendNotAvailableError("Albatross FP16 WKV requires CUDA capability 8.0 or later")
            upstream.ROWS_CUTLASS_MODE = "off"
            upstream.WKV_MODE = mode
            with _EXTENSION_LOCK:
                loaded = _LOADED_EXTENSIONS.setdefault(source.parent.resolve(), set())
                upstream._LOADED_WKV_MODES.update(loaded)
                try:
                    upstream.load_extensions(mode)
                except (OSError, RuntimeError) as exc:
                    raise BackendNotAvailableError(
                        f"Albatross CUDA extension build or load failed for {mode}: {exc}"
                    ) from exc
                loaded.add(mode)
            upstream.select_gemm_profile()
        self.upstream = upstream
        self.device = device
        self.wkv_mode = mode
        try:
            self.gpu_cache_limit_bytes = max(
                0, int(os.environ.get("RWKV_ALBATROSS_GPU_CACHE_BYTES", "0"))
            )
        except ValueError as exc:
            raise BackendNotAvailableError(
                "RWKV_ALBATROSS_GPU_CACHE_BYTES must be a non-negative integer"
            ) from exc
        self._gpu_layer_cache: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()
        self.gpu_cache_bytes = 0
        # The upstream constructor loads an entire checkpoint. The reused
        # kernel dispatch methods only need z, which is bound per operation.
        self.runner = object.__new__(upstream.RWKV7)
        self.runner.z = {}
        self.runner.wkv_state_layout = upstream.WKV_STATE_LAYOUT

    @torch.inference_mode()
    def zero_state(self) -> list[torch.Tensor]:
        with torch.cuda.device(self.device):
            return self.runner.zero_state(1)

    @torch.inference_mode()
    def configure(self, global_tensors: dict[str, torch.Tensor]) -> None:
        head = global_tensors["head.weight"]
        if head.shape != (self.upstream.V, self.upstream.C):
            head = head.T
        global_tensors["head.weight"] = head.to(dtype=torch.float16).contiguous()
        for name in ("ln_out.weight", "ln_out.bias"):
            global_tensors[name] = global_tensors[name].to(dtype=torch.float16)

    def embed(self, token_id: int, global_tensors: dict[str, torch.Tensor]) -> _Activation:
        return self.embed_tokens([token_id], global_tensors)

    @torch.inference_mode()
    def embed_tokens(self, token_ids: list[int], global_tensors: dict[str, torch.Tensor]) -> _Activation:
        with torch.cuda.device(self.device):
            table = global_tensors["emb.weight"]
            if len(token_ids) == 1:
                rows = table.narrow(0, token_ids[0], 1)
            else:
                ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
                rows = table.index_select(0, ids)
            scale = global_tensors["blocks.0.ln0.weight"]
            bias = global_tensors["blocks.0.ln0.bias"]
            if all(tensor.dtype == torch.bfloat16 for tensor in (rows, scale, bias)):
                hidden = torch.ops.rwkv7_v3a_ops.emb_ln0_bf16_to_f16(rows, scale, bias)
            else:
                hidden = F.layer_norm(rows.float(), (self.upstream.C,), scale.float(), bias.float())
                hidden = hidden.to(dtype=torch.float16)
            return _Activation(hidden.unsqueeze(0), self.upstream.select_path(1, len(token_ids)))

    def _prepare_block(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result = {}
        for name, tensor in weights.items():
            value = tensor.squeeze()
            if name.endswith("att.r_k"):
                value = value.flatten()
            if name.endswith(_PROJECTIONS) and not self.upstream.is_orig_linear_weight(name):
                value = value.T
            value = value.to(dtype=torch.float16, memory_format=torch.contiguous_format,
                             copy=not value.is_contiguous())
            result[name] = value
            if self.upstream.is_lowrank_weight(name):
                result[name + ".t"] = value.T.contiguous()
        return result

    def get_cached_layer(self, layer_id: int) -> dict[str, torch.Tensor] | None:
        return self._gpu_layer_cache.get(int(layer_id))

    def _retain_layer(self, layer_id: int, weights: dict[str, torch.Tensor]) -> None:
        if self.gpu_cache_limit_bytes <= self.gpu_cache_bytes:
            return
        storages = {}
        for tensor in weights.values():
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        size_bytes = sum(storages.values())
        if size_bytes == 0 or self.gpu_cache_bytes + size_bytes > self.gpu_cache_limit_bytes:
            return
        self._gpu_layer_cache[int(layer_id)] = weights
        self.gpu_cache_bytes += size_bytes

    @torch.inference_mode()
    def forward_layer(self, layer_id: int, x: _Activation, state: list[torch.Tensor],
                      weights: dict[str, torch.Tensor]) -> tuple[_Activation, list[torch.Tensor]]:
        with torch.cuda.device(self.device):
            return self._forward_layer(layer_id, x, state, weights)

    def _forward_layer(self, layer_id, activation, state, weights):
        runner = self.runner
        z = self.get_cached_layer(layer_id)
        retain_after_forward = z is None and self.gpu_cache_limit_bytes > self.gpu_cache_bytes
        if z is None:
            z = self._prepare_block(weights)
        runner.z = z
        try:
            prefix = f"blocks.{layer_id}."
            x = activation.hidden
            residual = activation.ffn_residual
            path = activation.path
            shift, wkv, elapsed = state
            scale, bias = z[prefix + "ln1.weight"], z[prefix + "ln1.bias"]
            pre_mix = None
            single = x.shape[1] == 1
            if residual is None:
                attention_in = runner.ln(x, scale, bias)
            elif single and self.upstream.LN1_TMIX_FUSE:
                attention_prefix = prefix + "att."
                outputs = torch.ops.rwkv7_v3a_ops.add_layer_norm_tmix_mix6_f16(
                    x, residual, shift[layer_id][0], scale, bias,
                    *(z[attention_prefix + f"x_{key}"] for key in "rwkvag"),
                )
                x = attention_in = outputs[0]
                pre_mix = outputs[1:]
            else:
                x, attention_in = runner.add_ln(x, residual, scale, bias)
            first_value = activation.first_value
            if first_value is None:
                first_value = x
            attention, first_value = runner.tmix(
                layer_id, attention_in, shift[layer_id], wkv[layer_id], elapsed,
                first_value, prefix + "att.", path, pre_mix,
            )
            scale, bias = z[prefix + "ln2.weight"], z[prefix + "ln2.bias"]
            if single:
                x, mixed = runner.add_ln_cmix_mix(
                    x, attention, shift[layer_id][1], scale, bias, z[prefix + "ffn.x_k"],
                )
                ffn = runner.cmix_from_mixed(mixed, prefix + "ffn.", path)
            else:
                x, normalized = runner.add_ln(x, attention, scale, bias)
                ffn = runner.cmix(normalized, shift[layer_id], prefix + "ffn.", path)
            if layer_id + 1 == self.upstream.L:
                torch.ops.rwkv7_v3a_ops.advance_i32(elapsed, x.shape[1])
            if retain_after_forward:
                self._retain_layer(layer_id, z)
            return _Activation(x, path, ffn, first_value), state
        finally:
            runner.z = {}

    @torch.inference_mode()
    def logits(self, x: _Activation, global_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        runner = self.runner
        with torch.cuda.device(self.device):
            runner.z = global_tensors
            try:
                hidden = runner.add_last_ln(
                    x.hidden, x.ffn_residual, global_tensors["ln_out.weight"], global_tensors["ln_out.bias"],
                )
                return runner.linear_head_last(hidden, x.hidden.shape[1]).reshape(-1)
            finally:
                runner.z = {}
