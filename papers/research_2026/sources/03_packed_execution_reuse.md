# Decode, compute and reuse: Packed weights on a CPU

Jincheng Shen · Project report · 21 October 2026

## Abstract

We compare grouped U8 and LUT2 execution on three real RWKV-7 matrices. Across 18 tested matrix/codec/group settings, the current decoder has a lower median than its retained reference, and packed matrix-vector multiplication has a lower median than decode-plus-multiply. We then compare decode once and dense reuse against repeated packed computation. The first tested reuse count favoring decode once varies by codec and shape. These warm in-memory measurements describe a local memory/time tradeoff, with no end-to-end inference or SSD performance claim.

## 1  Introduction

A compact model file does not imply fast inference. A runtime may decode each tensor before computing, retain decoded tensors in RAM, or compute directly from packed weights. Each choice trades memory against work. The best choice depends on how often the same weights are reused.

This draft compares those choices using the project's existing grouped codecs and native CPU kernels. The contribution is an explicit measurement of the execution tradeoff on real model matrices. It separates the cost of decoding from the cost of multiplying an already decoded matrix.

## 2  Execution paths

Grouped U8 stores a local minimum and maximum with eight-bit indices. LUT2 stores four learned values with two-bit indices. The retained U8 reference builds element-to-group indices and gathers the metadata. The current decoder reshapes full groups and broadcasts their metadata across rows. The retained LUT2 reference loops through groups in Python. The current implementation performs the grouped lookup in larger array operations.

We measure five paths: the retained decoder, the current decoder, current decode followed by matrix-vector multiplication, the native packed matrix-vector kernel, and multiplication with a previously decoded matrix. The last path pays the RAM cost in advance. The packed path reads the compact payload and accumulates the output without constructing a full dense weight matrix for that call.

We force the existing C kernel for packed execution and make no engine changes. All decoded destinations and input vectors use FP32. This removes destination dtype conversion as a difference between the retained and current decoders.

## 3  Evaluation

The first experiment tests three real matrices, two codecs and group sizes 64, 128 and 256. Nine alternating samples of three calls each compare five paths. Current U8 decoders beat their retained references by 5.7 to 7.1 times; LUT2 decoders by 3.6 to 6.8 times. The LUT2 reference contains a Python group loop, so this is an implementation comparison.

The follow-up fixes group size 128 and tests 1, 2, 4, 8, 16 and 32 uses. One path executes each input directly from packed weights. The other decodes once into FP32 and reuses that matrix. Each sequence receives the same input vectors. Eleven alternating samples time two sequences each. Decode and allocation are included once in every retained sequence.

Table 1. First tested reuse count with a lower decode-once median.

| Matrix / codec | Dense MB | First win | Retained / packed at 32 uses |
| --- | --- | --- | --- |
| Attention key / U8 | 2.36 | 32 | 0.973 |
| Attention key / LUT2 | 2.36 | 4 | 0.220 |
| FFN key / U8 | 9.44 | None <=32 | 1.346 |
| FFN key / LUT2 | 9.44 | 4 | 0.131 |
| FFN value / U8 | 9.44 | None <=32 | 1.450 |
| FFN value / LUT2 | 9.44 | 4 | 0.124 |

A ratio below one favors decode once. Counts are discrete tested values, not exact transition points. Warm payload and code-path caches are common to both paths.

## 4  Results

Already decoded resident multiplication remains faster than packed computation in the first experiment. Paying the initial decode changes the comparison for short sequences. The follow-up directly measures that tradeoff rather than inferring it from separate component medians.

The largest packed-versus-decoded relative L2 output difference in the follow-up is 1.15e-06. This checks execution agreement against decoded weights, rather than quantization error against the original weights.

## 5  Interpretation and limits

LUT2 has smaller packed payloads but a larger compute penalty in the tested C kernel. Dense reuse can therefore repay its decode cost after fewer uses. The memory price remains the full FP32 matrix. A runtime should use measured total sequence cost and a memory budget when deciding what to retain.

The experiment uses one CPU, one architecture and in-memory payloads. It excludes SSD reads, whole-block activation work, changing cache pressure and request arrivals. BLAS configuration and thread count can change the crossover. The retained references are internal implementations rather than tuned external competitors.

The next comparison should measure complete blocks at a fixed process memory cap and include a tuned external low-bit kernel. The current evidence supports a local routing decision and provides raw measurements for that comparison.

## 6  Related work and conclusion

LUT-GEMM already studies low-bit lookup-based multiplication [1]. FlexGen and LLM in a flash study scheduling and access under memory constraints [2, 3]. This study contributes RWKV CPU measurements of the decode, compute and reuse choices. A small weight representation is useful only when its access path fits the workload.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/experiments/run_studies.py" codecs
& $P "$S/round2/experiments/systems_research.py" reuse
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Park et al. LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models. 2022. arXiv:2206.09557. https://arxiv.org/abs/2206.09557

[2] Sheng et al. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. 2023. arXiv:2303.06865. https://arxiv.org/abs/2303.06865

[3] Alizadeh et al. LLM in a flash: Efficient Large Language Model Inference with Limited Memory. 2023. arXiv:2312.11514. https://arxiv.org/abs/2312.11514
