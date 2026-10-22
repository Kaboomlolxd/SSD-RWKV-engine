# A fixed metadata budget: Tensor fidelity and recurrent model loss

Jincheng Shen · Project report · 21 October 2026

## Abstract

A two-bit codec also spends bytes on local codebooks and corrections. We compare three equal-byte layouts in the existing LUT2 codec. In a paired sample of three matrices and 32 random inputs per matrix, sparse repairs lower weight RMSE by 12.0% versus FP32 centroids. We then quantize all 72 large block matrices, keeping controls, embedding and output head dense. Each LUT layout uses 244,150,848 logical model bytes. The repaired layout adds 2.977 nats per target in the primary pilot and 2.801 in a midpoint re-evaluation of the same files. The repairs improve this layout in the tested comparisons, but the absolute loss penalty remains large.

## 1  Question and prior work

At a fixed encoded size, should a local codebook codec spend its metadata on precise centroids, smaller groups or explicit residual repairs? We examine that choice without changing the decoder or tuning on the evaluation text.

Learned codebooks and sparse corrections have substantial prior art. AQLM learns additive codebooks; SpQR and SqueezeLLM use sparse treatment of difficult weights [1-3]. RWKVQuant already combines quantization choices for RWKV and optimizes codebooks for element-wise multiplication [4]. This study contributes a controlled comparison of three fixed-record layouts and tests whether their tensor gains survive recurrence.

## 2  Three layouts, equal bytes

The baseline uses two-bit indices and four FP32 centroids per 128 weights. It needs 32 index bytes and 16 metadata bytes. The smaller-group layout uses four FP16 centroids per 64 weights. Two such groups use the same 48 bytes per 128 weights.

The repair layout keeps groups of 128. Its 16 metadata bytes hold four FP16 centroids, two one-byte positions, two FP16 residuals and two reserved bytes. The two largest residual magnitudes receive corrections. All layouts use deterministic groupwise k-means and occupy three effective bits per weight before tensor headers.

The comparison allocates a fixed metadata rate. It does not match these formats against a trained or activation-calibrated quantizer. U8 and a mixed-role alternative are higher-byte reference points.

## 3  Model-level numerical test

Each treatment starts from the original source tensors. We quantize and decode every large two-dimensional block weight, 72 matrices in total, then upload the reconstructed matrices into the native evaluator. Controls and global embedding/head tensors stay dense. No packed model file is created and no quantization certificate is bypassed.

The pilot uses eight fixed windows from the public WikiText-2 and Penn Treebank test files, 32 context tokens and 128 scored targets each. Every candidate sees the same 1,024 targets. Loss is natural-log next-token loss. The unchanged native FP16 loss is 3.6465 nats.

Table 1. All selected block matrices quantized. Logical bytes include unchanged dense tensors.

| Representation | Model MB | Delta loss | Mean KL |
| --- | --- | --- | --- |
| FP32 g128 | 244.15 | +7.3653 | 5.941 |
| FP16 g64 | 244.15 | +7.0008 | 6.526 |
| FP16 + repairs g128 | 244.15 | +2.9771 | 3.063 |
| U8 g64 | 307.85 | -0.0004 | 0.001 |
| FFN repairs, attention U8 | 265.38 | +1.0109 | 1.146 |

The three LUT treatments have exactly equal byte totals. The U8 and hybrid rows use larger budgets. They are quality references rather than equal-budget competitors. The byte count excludes pack alignment and describes representation size, not measured process memory.

Sparse repairs lower loss relative to FP32 g128 in all eight windows. The paired mean difference is -4.388 nats, with a conditional window-bootstrap interval [-5.094, -3.312]. The remaining 2.977-nat penalty shows that dense controls alone do not rescue these uncalibrated block weights.

## 4  Tensor evidence and its limit

Table 2. Same three matrices and 32 paired random inputs per matrix; 1,990,680 encoded bytes in each row.

| Layout | Weight RMSE | Output RMSE |
| --- | --- | --- |
| FP32 g128 | 0.003803 | 0.12846 |
| FP16 g64 | 0.003642 | 0.12276 |
| FP16 + repairs g128 | 0.003347 | 0.11359 |

Repairs give the lowest aggregate tensor error in this sample. A separate historical 12-tensor sample shows the same ordering. Random normal inputs omit the real activation distribution. The full-block text test is the stronger check of the current codec as a model representation.

## 5  Limits and next step

The midpoint replication uses the same files and candidates at new window locations. FP32 g128 adds +7.6823 nats; repairs add +2.8008 [+2.4597, +3.1489]. Repairs improve in all eight windows, but the absolute penalty remains large.

Two selected-text pilots on one checkpoint limit this result; training overlap is unknown. The study lacks direct RWKVQuant or calibrated baselines. A stronger comparison needs separate calibration text, role-aware precision and matched full-model bytes. No deployment-quality or speed claim follows.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/experiments/paired_lut_quality.py"
& $P "$S/round2/experiments/quality_research.py" corpus
& $P "$S/round3/experiments/replication.py"
& $P "$S/round3/experiments/analyze_replication.py"
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Egiazarian et al. Extreme Compression of Large Language Models via Additive Quantization. 2024. arXiv:2401.06118. https://arxiv.org/abs/2401.06118

[2] Dettmers et al. SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression. 2023. arXiv:2306.03078. https://arxiv.org/abs/2306.03078

[3] Kim et al. SqueezeLLM: Dense-and-Sparse Quantization. 2023. arXiv:2306.07629. https://arxiv.org/abs/2306.07629

[4] Xu et al. RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization. 2025. arXiv:2505.03803. https://arxiv.org/abs/2505.03803
