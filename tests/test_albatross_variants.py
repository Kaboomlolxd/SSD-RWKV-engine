from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rwkv_ssd.backends import albatross_2607
from rwkv_ssd.backends.albatross import AlbatrossBackend, _AlbatrossAdapter, resolve_albatross_variant
from rwkv_ssd.backends.albatross_2607 import Albatross2607, _Activation
from rwkv_ssd.runtime.errors import BackendNotAvailableError
from rwkv_ssd.runtime.metrics import MetricsCollector


@pytest.mark.parametrize("requested", [None, "faster3a_2607"])
def test_stock_albatross_2607_selects_builtin_bridge(tmp_path: Path, monkeypatch, requested):
    monkeypatch.delenv("ALBATROSS_VARIANT", raising=False)
    runner = tmp_path / "faster3a_2607" / "rwkv7_fast_v3a.py"
    runner.parent.mkdir()
    runner.touch()

    assert resolve_albatross_variant(tmp_path, requested) == "faster3a_2607"


def test_older_stock_albatross_needs_its_own_adapter(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ALBATROSS_VARIANT", raising=False)
    runner = tmp_path / "faster3a_2605" / "rwkv7_fast_v3a.py"
    runner.parent.mkdir()
    runner.touch()

    with pytest.raises(BackendNotAvailableError, match="resident CUDA runner.*layer-wise SSD adapter"):
        resolve_albatross_variant(tmp_path, "faster3a_2605")


def test_stock_albatross_does_not_shadow_existing_adapter(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ALBATROSS_VARIANT", raising=False)
    runner = tmp_path / "faster3a_2607" / "rwkv7_fast_v3a.py"
    runner.parent.mkdir()
    runner.touch()
    (tmp_path / "faster3a_2605.py").touch()

    assert resolve_albatross_variant(tmp_path) == "faster3a_2605"
    (runner.parent / "__init__.py").touch()
    assert resolve_albatross_variant(tmp_path) == "faster3a_2607"


def test_explicit_dotted_adapter_module_can_be_a_nested_file(tmp_path: Path):
    package = tmp_path / "faster3a_2607"
    package.mkdir()
    (package / "ssd_adapter.py").touch()

    assert resolve_albatross_variant(tmp_path, "faster3a_2607.ssd_adapter") == "faster3a_2607.ssd_adapter"


def test_albatross_distinguishes_cuda_build_failure_from_adapter_protocol(tmp_path: Path, monkeypatch):
    build_error = RuntimeError("Error building extension 'rwkv7_v3a_ops'")

    def load_extensions(mode):
        assert mode == "fp16"
        raise build_error

    runner = SimpleNamespace(HEAD_SIZE=64, _LOADED_WKV_MODES=set(), load_extensions=load_extensions)
    monkeypatch.setattr(albatross_2607, "_load_runner", lambda source: runner)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.delenv("ALBATROSS_WKV_MODE", raising=False)
    with pytest.raises(BackendNotAvailableError, match="CUDA extension build or load failed") as caught:
        Albatross2607(tmp_path / "runner.py", {"n_layer": 1, "n_embd": 64, "vocab_size": 5}, torch.device("cuda"))
    assert caught.value.__cause__ is build_error


def test_albatross_prepares_layer_in_upstream_layout():
    adapter = object.__new__(Albatross2607)
    adapter.upstream = SimpleNamespace(
        is_orig_linear_weight=lambda name: ".att." in name,
        is_lowrank_weight=lambda name: name.endswith("att.a1"),
    )
    prefix = "blocks.1."
    matrix = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    tensors = {
        prefix + "att.key.weight": matrix,
        prefix + "ffn.value.weight": matrix,
        prefix + "att.a1": matrix.to(torch.bfloat16),
        prefix + "att.r_k": matrix.unsqueeze(0),
    }
    block = adapter._prepare_block(tensors)
    assert block[prefix + "att.key.weight"].data_ptr() == matrix.data_ptr()
    torch.testing.assert_close(block[prefix + "ffn.value.weight"], matrix.T)
    torch.testing.assert_close(block[prefix + "att.a1.t"], matrix.T)
    torch.testing.assert_close(block[prefix + "att.r_k"], matrix.flatten())
    assert all(t.is_contiguous() and t.dtype == torch.float16 for t in block.values())


@pytest.mark.parametrize("tokens", [1, 2])
def test_albatross_layer_handoff_preserves_residual_and_state(monkeypatch, tokens):
    forwarded = []

    def tmix(layer_id, x, shift, wkv, elapsed, first_value, prefix, path, pre_mix):
        forwarded.append((layer_id, x.clone(), first_value.clone(), elapsed.item()))
        if layer_id == 0:
            first_value = x + 10
        return x + 1, first_value

    def advance(elapsed, tokens):
        elapsed.add_(tokens)

    def fused(x, residual, shift, scale, bias, *mix):
        assert len(mix) == 6
        combined = x + residual
        return [combined, combined * scale + bias]

    adapter = object.__new__(Albatross2607)
    adapter.upstream = SimpleNamespace(L=2, LN1_TMIX_FUSE=True)
    adapter.gpu_cache_limit_bytes = 0
    adapter.gpu_cache_bytes = 0
    adapter._gpu_layer_cache = {}
    adapter.runner = SimpleNamespace(
        ln=lambda x, scale, bias: x * scale + bias,
        add_ln=lambda x, residual, scale, bias: (x + residual, (x + residual) * scale + bias),
        add_ln_cmix_mix=lambda x, attention, shift, scale, bias, mix: (
            x + attention, (x + attention) * scale + bias
        ),
        tmix=tmix,
        cmix=lambda normalized, shift, prefix, path: normalized * 2,
        cmix_from_mixed=lambda mixed, prefix, path: mixed * 2,
        z={},
    )
    monkeypatch.setattr(adapter, "_prepare_block", lambda weights: weights)
    monkeypatch.setattr(torch.ops.rwkv7_v3a_ops, "advance_i32", advance, raising=False)
    monkeypatch.setattr(torch.ops.rwkv7_v3a_ops, "add_layer_norm_tmix_mix6_f16", fused, raising=False)
    x = torch.ones([1, tokens, 4])
    elapsed = torch.zeros(1, dtype=torch.int32)
    state = [torch.empty([2, 2]), torch.empty([2, 1]), elapsed]
    activation = _Activation(x, object())
    for layer_id in range(2):
        weights = {
            f"blocks.{layer_id}.{norm}.{suffix}": value
            for norm in ("ln1", "ln2")
            for suffix, value in (("weight", 2), ("bias", 0))
        }
        weights.update({f"blocks.{layer_id}.att.x_{key}": 0 for key in "rwkvag"})
        weights[f"blocks.{layer_id}.ffn.x_k"] = 0
        activation, returned_state = adapter._forward_layer(layer_id, activation, state, weights)
        assert returned_state is state
        assert adapter.runner.z == {}

    torch.testing.assert_close(forwarded[0][1], x * 2)
    torch.testing.assert_close(forwarded[1][1], x * (20 if tokens == 1 else 40))
    torch.testing.assert_close(forwarded[1][2], x * 12)
    assert [row[3] for row in forwarded] == [0, 0]
    assert elapsed.item() == tokens


def test_albatross_prefill_chunks_share_one_provider_sweep_per_chunk():
    class Target:
        prefill_chunk_tokens = 2

        def zero_state(self):
            return []

        def encode(self, text):
            return [int(token) for token in text]

        def embed(self, token_id, global_tensors):
            return [token_id]

        def embed_tokens(self, token_ids, global_tensors):
            return token_ids

        def forward_layer(self, layer_id, x, state, weights):
            state.append((layer_id, tuple(x)))
            return x, state

        def logits(self, x, global_tensors):
            return torch.arange(5, dtype=torch.float16)

    class Provider:
        def __init__(self):
            self.reads = []

        def load_layer_tensors_dense(self, entries):
            self.reads.extend(entries)
            return {}

        def prefetch_layer(self, entries):
            pass

    backend = AlbatrossBackend()
    backend._adapter = _AlbatrossAdapter(Target(), metadata={}, device="cpu")
    backend._globals = {"emb.weight": None, "head.weight": None}
    backend._layer_entries = {0: [0], 1: [1]}
    backend._torch = SimpleNamespace(cuda=SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(synchronize=lambda: None)
    ))
    provider = Provider()
    metrics = MetricsCollector()
    state = backend.prefill_text("12345", provider, metrics)
    assert provider.reads == [0, 1, 0, 1, 0, 1]
    assert state.external_state.adapter_state == [
        (0, (1, 2)), (1, (1, 2)), (0, (3, 4)), (1, (3, 4)), (0, (5,)), (1, (5,))
    ]
    assert state.last_token_id == 5
    assert backend.decode_greedy(state, provider, 1, metrics) == [4]
    assert provider.reads[-2:] == [0, 1]
    assert metrics.prefill_wall_s > 0 and metrics.decode_wall_s > 0


def test_albatross_gpu_layer_cache_skips_provider_reads_after_fill():
    class Target:
        prefill_chunk_tokens = 1
        gpu_cache_limit_bytes = 64
        gpu_cache_bytes = 0

        def __init__(self):
            self.cache = {}

        def zero_state(self):
            return []

        def encode(self, text):
            return [int(token) for token in text]

        def embed(self, token_id, global_tensors):
            return [token_id]

        def forward_layer(self, layer_id, x, state, weights):
            value = weights.get("weight")
            if layer_id not in self.cache and self.gpu_cache_bytes + value.numel() * value.element_size() <= self.gpu_cache_limit_bytes:
                self.cache[layer_id] = weights
                self.gpu_cache_bytes += value.numel() * value.element_size()
            return x, state

        def get_cached_layer(self, layer_id):
            return self.cache.get(layer_id)

        def logits(self, x, global_tensors):
            return torch.arange(5, dtype=torch.float16)

    class Provider:
        def __init__(self):
            self.reads = []

        def load_layer_tensors_dense(self, entries):
            self.reads.append(entries[0])
            return {"weight": torch.ones(8, dtype=torch.float16)}

        def prefetch_layer(self, entries):
            pass

    backend = AlbatrossBackend()
    target = Target()
    backend._adapter = _AlbatrossAdapter(target, metadata={}, device="cpu")
    backend._globals = {"emb.weight": None, "head.weight": None}
    backend._layer_entries = {0: [0], 1: [1]}
    backend._torch = SimpleNamespace(cuda=SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(synchronize=lambda: None)
    ))
    provider = Provider()
    metrics = MetricsCollector()
    state = backend.prefill_text("12", provider, metrics)
    assert provider.reads == [0, 1]
    backend.decode_greedy(state, provider, 2, metrics)
    assert provider.reads == [0, 1]
    assert target.gpu_cache_bytes == 32
    assert set(target.cache) == {0, 1}
