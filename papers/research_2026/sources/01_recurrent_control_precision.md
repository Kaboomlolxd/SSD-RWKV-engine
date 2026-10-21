# Small controls, large errors: Precision in recurrent language models

Jincheng Shen · Project report · 21 October 2026

## Abstract

We isolate the numerical effect of small control tensors in one RWKV-7 checkpoint. One-family interventions keep every large matrix unchanged. Across six development prompts and 64 fixed transitions, two-bit LUT2 normalization reaches maximum KL divergence 24.69. In selected text windows, U8 group-128 controls raise mean next-token loss by +0.1628 nats in the first pilot and +0.1998 in a midpoint re-evaluation of the same files. Keeping normalization dense reduces the measured changes to -0.0021 and +0.0034 nats. The study does not establish a general quantization method or broad quality equivalence.

## 1  Question and prior work

Which small parameter families can disturb recurrent inference even when the large weight matrices remain exact? The question matters because a modest file-size saving can alter state updates at every token. We study that effect directly, with the native evaluator fixed across treatments.

RWKVQuant already studies RWKV-specific quantization, hybrid scalar/vector choices and activation-weighted codebooks for element-wise multiplication [1]. Quamba and Quamba2 address quantization sensitivity in selective state-space models [2, 3]. Our narrower contribution is a matched family study of one RWKV-7 checkpoint, followed by a simple control-precision diagnostic.

## 2  Method

We use the local 0.1B checkpoint and its native FP16 representation. Controls include normalization, time-mixing vectors and compact matrices for decay, adaptation, value mixing and output gating. The six time-mixing vectors are concatenated in the native tensor order. Dense controls occupy 5,435,136 source elements in total.

For each family intervention, the existing LUT2 codec learns four values per group of 128. The decoder reconstructs the selected controls and uploads them through the existing native tensor API. All other tensors stay unchanged. Each treatment begins with a full control reset. The dense round trip gives zero logit and state error.

These are numerical interventions with dense native uploads. They provide no packed-runtime latency or RAM result. Family names group related functions; they do not identify a single causal parameter within each family.

## 3  Family ablation

Six fixed development prompts each supply the prompt endpoint and 64 reference-generated transitions. All candidates receive the same token sequence, for 390 positions per treatment. We compute candidate-to-reference KL on logits and relative L2 state error at transitions 0, 8, 32 and 64.

Table 1. One family quantized at a time. All large matrices remain dense.

| LUT2 family | Elements | Mean KL | Max. KL | Max. state error |
| --- | --- | --- | --- | --- |
| Normalization | 56,832 | 12.064 | 24.687 | 1.514 |
| Time mixing | 64,512 | 0.136 | 1.100 | 0.332 |
| Decay | 1,188,864 | 0.061 | 1.875 | 0.310 |
| Adaptation | 1,216,512 | 2.717 | 12.896 | 0.971 |
| Value mixing | 549,120 | 0.149 | 4.970 | 0.483 |
| Output gating | 2,359,296 | 1.098 | 9.972 | 0.478 |

Normalization has the largest mean and maximum KL among the tested families. It contains only 56,832 elements. Adaptation and output gating also produce large deviations. Tensor size is therefore a poor stand-alone guide to precision in this checkpoint.

## 4  A simple precision diagnostic

Across the same 390 positions, all-control U8 g128 reaches maximum KL 6.495. Using g32 lowers it to 0.386. Keeping normalization dense as well lowers it to 0.0119 and maximum state error to 0.0215. This motivates the text evaluation; it does not set a general acceptance threshold.

## 5  Selected external-text pilot

The primary pilot fixes four endpoint-spaced windows in each public WikiText-2 and Penn Treebank test file. Each window has 32 context tokens and 128 scored targets. Native FP16 mean loss is 3.6465 nats. Windows reset recurrent state. Training-data overlap is unknown; this is not a standard whole-corpus perplexity score.

Table 2. Change in next-token loss. Smaller is better.

| Control policy | Delta nats and window-bootstrap 95% interval |
| --- | --- |
| U8 g128 | +0.1628 [+0.1257, +0.2006] |
| U8 g128, dense norm* | -0.0021 [-0.0068, +0.0029] |
| U8 g32* | +0.0217 [+0.0000, +0.0449] |
| U8 g32, dense norm | +0.0019 [-0.0016, +0.0054] |

* Exploratory completion after viewing the primary pilot. All rows use the same windows. Intervals resample eight windows and are conditional on this selection. A near-zero interval does not prove equivalence.

On four midpoint windows per file, U8 g128 changes loss by +0.1998 nats [+0.1095, +0.2884]. Dense normalization yields +0.0034 [+0.0002, +0.0066] at g128 and -0.0002 [-0.0044, +0.0040] at g32. These new windows use the same files, so the result remains specific to one checkpoint and eight selected windows.

Both pilots show that dense normalization removes the large group-128 loss penalty in these windows. More checkpoints, held-out text and a direct RWKVQuant comparison are needed before generalizing.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/round2/experiments/quality_research.py" families
& $P "$S/round2/experiments/quality_research.py" corpus
& $P "$S/round2/experiments/quality_research.py" control_factorial
& $P "$S/round3/experiments/replication.py"
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Xu et al. RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization. 2025. arXiv:2505.03803. https://arxiv.org/abs/2505.03803

[2] Chiang et al. Quamba: A Post-Training Quantization Recipe for Selective State Space Models. 2024. arXiv:2410.13229. https://arxiv.org/abs/2410.13229

[3] Chiang et al. Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models. 2025. arXiv:2503.22879. https://arxiv.org/abs/2503.22879
