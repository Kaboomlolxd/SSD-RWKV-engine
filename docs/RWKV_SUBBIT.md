# Sub-bit RWKV-7 experiments

The storage target is fewer bytes requested per recurrent sweep, with
quality measured under the same input history. A projection can be much
smaller than BF16 and still slow down inference if its unpack, transfer, or
matvec cost exceeds the reads it replaces. Account for global tensors and
all unmodified blocks before projecting model-wide bits per weight.

See the [compression frontier](RWKV_COMPRESSION_FRONTIER.md) for newer
near-binary papers and the measured CPU/Arc expansion trade-off.

## Rerun at the papers' target budgets

BTC-LLM's 0.8–1.11 BPW range and LittleBit's 0.55 BPW are evaluated
operating points. Neither defines a universal optimum for RWKV. BTC-LLM's
published number uses its codebook, binarizer and transform; the local
number includes the index bytes, codebook signs where present, scale
vectors and row padding. LittleBit Appendix D counts both binary factors
and the FP16 row, column and latent scales for **both** paths. NanoQuant
stores a binary pair and two FP16 scales. Its earlier 70B size example was
around 0.62 bits per original parameter; the [v3 5.75 GB example](https://arxiv.org/html/2602.06694v3)
divided by its 137.95 GB baseline works out to about 0.67. We tested both
budgets and a near-1-bit point. These local BPWs apply to two FFN matrices;
they exclude file alignment and cannot be read as whole-checkpoint BPW.

The comparison replaces the same key and value matrices in RWKV-7 0.1B
block 5, on Arc, with six identical held-out prompts. Lower KL is better.
Greedy continuation diverged from dense in every run.

| Local implementation | Payload BPW | Mean next-token KL | Top token match |
|---|---:|---:|---:|
| [BTC-style 10-weight codebook](../bench/results/rwkv7_btc_08_arc_20261126.json) | 0.8292 | 0.719 | 4/6 |
| [BTC-style grouped binary control](../bench/results/rwkv7_btc_111_arc_20261126.json) | 1.1042 | 0.437 | 4/6 |
| [LittleBit Dual-SVID + residual](../bench/results/rwkv7_littlebit_055_arc_20261126.json) | 0.5489 | 0.651 | 3/6 |
| [LittleBit higher-rank control](../bench/results/rwkv7_littlebit_080_arc_20261126.json) | 0.7990 | 0.897 | 3/6 |
| [NanoQuant LB-ADMM](../bench/results/rwkv7_nanoquant_062_arc_20261126.json) | 0.6185 | 0.312 | 4/6 |
| [NanoQuant LB-ADMM](../bench/results/rwkv7_nanoquant_067_arc_20261126.json) | 0.6689 | 0.316 | 5/6 |
| [NanoQuant LB-ADMM](../bench/results/rwkv7_nanoquant_100_arc_20261126.json) | 0.9993 | 0.207 | 4/6 |

The BTC implementation initializes on frequent binary patterns and
clusters by Hamming distance. It uses simple fitted scales and omits the
trained invertible transform and ARB binarizer. LittleBit chooses real ranks
under the budget (182 + 122 for 0.55) and stops before quantization-aware
distillation. NanoQuant uses a 40-step LB-ADMM initializer with a shrunk
input activation diagonal and unit output metric. It omits gradient
curvature, propagated-error mitigation, and full block/model reconstruction.
The higher-rank LittleBit result shows that a bigger untrained approximation
can still hurt recurrent outputs.

The lower-budget sweep is in
[`rwkv7_codec_frontier_01b_20261126.json`](../bench/results/rwkv7_codec_frontier_01b_20261126.json).
It used six short prompts plus six fixed-history prefixes (8, 24 and 48
tokens). KL and top-token agreement use all 12 probes; state error averages
the six fixed-history probes.

| Method | BPW | KL ↓ | Top matches | Downstream state error ↓ |
|---|---:|---:|---:|---:|
| NanoQuant | 0.35 | 0.405 | 10/12 | 0.844 |
| NanoQuant | 0.45 | 0.343 | 8/12 | 0.854 |
| NanoQuant | 0.55 | 0.323 | 10/12 | 0.841 |
| NanoQuant | 0.62 | 0.262 | 11/12 | 0.541 |
| NanoQuant | 0.67 | 0.256 | 11/12 | 0.341 |
| NanoQuant | 1.00 | 0.152 | 9/12 | 0.129 |
| ShamAN-Q-style curvature | 0.55 | 0.178 | 11/12 | 0.155 |
| ShamAN-Q-style curvature | 0.67 | 0.153 | 11/12 | 0.141 |
| ShamAN-Q-style rank allocation | 0.67 | 0.152 | 11/12 | 0.145 |

The ShamAN-Q rows use a small, tempered curvature sketch and a bounded
Sylvester solve. They are a RWKV adaptation, not a paper-faithful
reproduction: there is no full Fisher/KL-Shampoo fit, periodic refresh,
propagated block reconstruction, or distillation. The sharp state-error
drop between 0.55 and 0.62 suggests a useful RWKV cliff in this block. The
0.35 and 0.45 fits are storage experiments rather than quality winners.

On the [2.9B spot check](../bench/results/rwkv7_codec_frontier_29b_low_20261126.json),
12-step NanoQuant at 0.35 averaged KL 0.0155 across two short prompts and
one 24-token prefix, compared with 0.0125 for the ShamAN-Q-style 0.55
curvature fit. Both matched the top token on all three probes. This suggests
the larger checkpoint tolerates the smaller representation in these chosen
FFNs; this remains too small a probe for whole-model conclusions.

To reproduce, use the existing `.venv-xpu` and `arc_xpu_0.1b.pack`. Take the
evaluation and calibration prompt lists from the linked reports and pass
them with repeated `--quality-prompt` and `--calibration-prompt` options.
BTC uses `--width 10 --equalize` or `--width 8 --scale-span 160` in
`bench/bench_binary_codebook_ffn.py`. LittleBit uses `--target-bpw 0.55
--rank 3 --residual-rank 2 --factor-dtype bf16` in `bench/bench_littlebit_ffn.py`
(the rank flags specify the split ratio when a budget is supplied).
NanoQuant uses `--target-bpw 0.67 --admm-steps 40` in `bench/bench_nanoquant_ffn.py`.
Use a fresh `--report` path in each case.

### RWKV hybrid at the same 0.67-bit budget

After the base runs, a hybrid reserved 17% of the budget for a LittleBit
residual on the NanoQuant approximation. The projection still uses two
matmuls by concatenating the factors. The held-out comparison reuses the
six short prompts and adds two texts probed at 8, 24, and 48 identical
prefix tokens. The recurrent error is the relative L2 error across all
layers' recurrent matrices at the end of each prefix.

| Fit | Actual BPW | Short-prompt KL | Fixed-history KL | Mean state error | Fixed-history next-token NLL |
|---|---:|---:|---:|---:|---:|
| [NanoQuant base, rank 395](../bench/results/rwkv7_nanoquant_067_hist_arc_20261126.json) | 0.66895 | 0.316 | 0.198 | 0.327 | 3.122 |
| [RWKV hybrid, ranks 325 + 54](../bench/results/rwkv7_hybrid_067_hist_arc_20261126.json) | 0.66931 | 0.339 | 0.190 | 0.509 | 3.185 |

The residual did not beat allocating those bits to the base rank. Keep
the simpler fit as the low-bit lead and direct the next quality experiment
toward calibration on recurrent outputs and selective retention of more
sensitive projections. The six fixed-history positions are a diagnostic,
so their mean NLL is not a model perplexity benchmark. Reproduce by passing
the texts with `--sequence-probe` and adding `--residual-share 0.17` for
the hybrid.

## What transfers from the papers

| Method | Candidate adaptation for RWKV-7 | Missing work before a production path |
|---|---|---|
| [BTC-LLM](https://arxiv.org/abs/2506.12040v2) | Share bipolar weight patterns across blocks of one projection; use byte indices so a lookup kernel can consume the packed representation. Apply and invert a transform at each linear boundary. | The local probe clusters patterns and uses diagonal equalization. It does not train the paper's invertible and orthogonal transforms or implement its optimized inference. A transform cannot be moved through the squared ReLU or recurrent update without changing the model. |
| [LittleBit](https://arxiv.org/abs/2506.13771) | RWKV FFN key and value are ordinary linear maps around squared ReLU. Binary factors and a residual path can replace them with two multiplications per projection. | The existing SVD initialization misses prompt predictions at sub-bit ranks. Distill with recurrent state and logits in scope if pursuing the paper's QAT method. |
| [NanoQuant](https://arxiv.org/abs/2602.06694v3) | Use activation-aware LB-ADMM to initialize binary factors, then refine block outputs with calibration data. | The older LittleBit preconditioning experiment below did not use LB-ADMM. The new comparison above adds the solver; propagated-error calibration and block/model reconstruction remain open. |
| [BitNet b1.58](https://arxiv.org/abs/2402.17764) | Ternary projections are a useful control for payload and output distortion. Five packed trits per byte would cost 1.6 bits per weight before scales. | Absmean rounding on this checkpoint is only a control. The paper trains with ternary weights and its quality result cannot be inherited by post-hoc rounding. The control runs expanded BF16 matrices. |

Start with a few FFNs, leaving the embedding, vocabulary head, time-mix and
recurrent controls at their original precision. Score held-out prompt
positions and state error before selecting which blocks to compress. Test
rows at several budgets around 1–4 bits before attempting a full sub-bit
checkpoint. Savings measured with factors pinned in device memory don't
predict packed streaming throughput on Arc or CPU.

## Reproduce with the existing 0.1B pack

Run from the repository root. These commands write JSON only. Change the
output path before repeating a command.

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
$common = @('--pack', '.\arc_xpu_0.1b.pack', '--device', 'xpu', '--max-tokens', '3',
            '--quality-prompt', 'The capital of Canada is', '--quality-prompt', 'def factorial(n):',
            '--quality-prompt', 'A story begins with')
& $python bench\bench_binary_codebook_ffn.py @common --equalize --report tmp\codebook.json
& $python bench\bench_binary_codebook_ffn.py @common --method ternary --report tmp\ternary.json
& $python bench\bench_littlebit_ffn.py @common --deterministic --rank 192 --residual-rank 128 `
  --factor-dtype bf16 --calibration-prompt 'The city was quiet before dawn.' `
  --calibration-prompt 'For each item in the array, look up its key.' --report tmp\calibrated.json
```

Omit the calibration prompts for the equal-rank LittleBit control. The
calibrated fit measures key and value input energy on the dense model. It
fits the factors in the weighted domain and folds the inverse scaling into
their existing input scales, so the projected payload size stays the same.
Use calibration prompts that are disjoint from the evaluation prompts.

## Initial Arc results

Each probe replaced both FFN matrices in block 5. Payload estimates include
scales and codebooks for those two matrices. All candidates skipped 37.76 MB
of logical reads across prefill and three decode sweeps; they keep the
replacement tensors on the device. No candidate matched generated token IDs.

| Variant | Bits per weight | Top prediction matched | Mean next-token KL |
|---|---:|---:|---:|
| [Bipolar codebook](../bench/results/rwkv7_btc_codebook_arc_20261126.json) | 0.528 | 2 of 4 | 0.755 |
| [LittleBit initialization](../bench/results/rwkv7_littlebit_arc_control_20261126.json) | 0.575 | 1 of 4 | 0.870 |
| [Activation-weighted LittleBit](../bench/results/rwkv7_littlebit_arc_calibrated_20261126.json) | 0.575 | 1 of 4 | 0.698 |
| [Post-hoc ternary rounding](../bench/results/rwkv7_ternary_arc_control_20261126.json) | 1.600 | 2 of 4 | 0.593 |

With six calibration prompts, diagonal activation weighting lowered mean
KL about 20% at the same bit budget, without improving top prediction
agreement. In its own paired run the codebook fell from 5.94 to 5.45 median
decode tokens/s. It uses Torch gather and reduction; a dedicated packed
kernel is untested. Timing baselines varied across the separate runs. Avoid
using these results to rank the methods by throughput across runs or to
project the quality of a compressed checkpoint.
