# Build and run the 0.1B native plan on Fedora WSL2

The [standalone source snapshot](../../release/2026-11-25-engine-v5/runtime-source.zip)
was extracted to a fresh Linux filesystem with no Git checkout. We verified
633 source files, installed CPU Python dependencies into a fresh environment,
and built rwkv.cpp and ggml with GCC 15. The source archive and inputs are
identified by SHA-256. No access to the pinned native fork was needed.

The first launch stopped before build because `uv` was not on the PATH
of the non-interactive shell. The [failed attempt](../2026-11-25-native-plan-fedora-wsl/)
is retained. This replay used an explicit PATH and a fresh build directory.

We copied and verified the measured Windows study's BF16 pack, plan and
native FP16 checkpoint. On all three four-token prompts, the plan and
full-checkpoint paths matched exactly within Fedora, including final logits
and recurrent state. Fedora and Windows produced the same generated IDs on
all three prompts. Their final logit and state digests differed on all
three; this check does not quantify the numerical difference.

Fedora and Windows ran on the same physical computer. The result validates
one clean Linux build and the 0.1B BF16 plan path. It is not a cross-hardware
comparison, a latency benchmark or a test of 2.9B inference on Linux.

```powershell
python papers/research_2026/experiments/review_native_plan_portability.py --folder papers/research_2026/evidence/2026-11-25-native-plan-fedora-wsl-v2
```
