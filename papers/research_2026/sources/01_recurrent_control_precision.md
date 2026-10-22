# Preserving normalization precision in RWKV-7 control quantization

## Abstract

Small tensors can have a large numerical effect in recurrent inference. We study six control families in one 0.1B RWKV-7 checkpoint while keeping the large weight matrices unchanged. In a family ablation across 390 fixed prediction positions, group-128 two-bit quantization of normalization produces the largest mean and maximum candidate-to-reference KL divergence. We then compare grouped U8 control policies on two sets of eight selected text windows. Quantizing all controls with group size 128 increases next-token loss by 0.1628 and 0.1998 nats per target. Preserving dense normalization reduces the corresponding changes to -0.0021 and 0.0034. On the second set, the paired reduction is 0.1964 nats, with a conditional window-bootstrap interval of [0.1050, 0.2856]. The experiments identify a checkpoint-specific sensitivity and a simple precision safeguard. They do not establish quality equivalence, packed execution efficiency, or a general quantization method.

## Introduction

Recurrent language models update a fixed-size state at each token. Their weights include large projection matrices and smaller tensors that control normalization, mixing, decay, adaptation and gating. A storage policy based only on tensor size can overlook the numerical role of those controls. Repeated state updates make this a practical question even when a tensor occupies few bytes.

This paper asks whether preserving normalization precision can reduce the loss penalty of grouped control quantization in RWKV-7. We first intervene on one control family at a time. We then compare normalization precision and group size while holding the checkpoint, native evaluator, large matrices and input tokens fixed. The unit of evidence is a matched numerical intervention in one implementation.

The contribution is an empirical result with explicit limits. Normalization is the most sensitive of the six tested families under the selected two-bit treatment. Keeping it dense removes most of the measured U8 group-128 penalty on both selected-window pilots. Once normalization is preserved, these pilots do not establish a consistent further benefit from changing group size to 32. We provide the treatment inventory, recorded inputs, raw measurements and analysis procedure in a separately prepared research artifact.

## Related work

RWKV and RWKV-7 describe recurrent language models and their state updates [@rwkv,rwkv7]. RWKVQuant already studies quantization tailored to the RWKV family, including scalar and vector representations and activation-aware choices [@rwkvquant]. Quamba and Quamba2 study quantization in selective state-space models [@quamba,quamba2]. These works make nonuniform sensitivity in recurrent models an established research concern.

Our experiment isolates control families through a common native evaluator and then tests one preservation rule. It does not introduce sensitivity-aware quantization in general. We do not reproduce RWKVQuant or the Quamba methods, so the results give no ranking against them. The contribution is the measured contrast and its reproducible scope.

## Experimental design

### Checkpoint and numerical path

We use `rwkv7-g1d-0.1b-20260129-ctx8192.pth` and its converted FP16 native model. The checkpoint has 12 blocks. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. Every large block matrix, embedding and vocabulary head remains at the native reference value in the control experiments.

A treatment encodes selected source controls, decodes them, converts the reconstruction through the existing native bridge and uploads a dense tensor. The effective intervention therefore includes the codec and the bridge's native conversion. Before each treatment, all controls return to their reference values. The dense round trip produces zero measured logit and state deviation. The experiment measures numerical effects. It does not exercise a packed control kernel or measure a memory saving.

### Control families and codecs

The inventory contains 5,435,136 source elements. Normalization comprises 56,832 elements, about 1.05% of the inventory. The six attention time-mixing vectors are concatenated in the engine's native order before treatment. The artifact records each native target and its source element count.

| Family | Native target pattern |
| --- | --- |
| Normalization | Block normalization weights and biases, including `att.ln_x` |
| Time mixing | `att.x_rwkvag`, `ffn.x_k` |
| Decay | `att.w0`, `att.w1`, `att.w2` |
| Adaptation | `att.a0`, `att.a1`, `att.a2`, `att.k_k`, `att.k_a`, `att.r_k` |
| Value mixing | `att.v0`, `att.v1`, `att.v2` |
| Output gating | `att.g1`, `att.g2` |

The family ablation uses four learned LUT2 values per contiguous group of 128 flattened elements. A family is a functional grouping, so its result does not identify a single causal parameter. Nor does a ranking under LUT2 imply the same ranking under every codec.

The text pilot uses the engine's grouped U8 min/max codec. For group minimum $a$, maximum $b$ and value $x$, it reconstructs

```latex
\begin{equation}
q=\operatorname{clip}_{[0,255]}\!\left(\operatorname{rint}\frac{255(x-a)}{b-a}\right),
\qquad \hat{x}=a+\frac{q(b-a)}{255}.
\end{equation}
```

The codec stores FP32 group extrema. A near-constant group uses the implementation's unit-span fallback. It pads a partial group by repeating its final value. We compare group sizes 128 and 32, and either quantize all controls or leave normalization dense. Dense normalization means preserving the reference native value, not introducing a new FP32 runtime treatment.

### Development traces and text windows

Six recorded development prompts provide a prompt endpoint and 64 reference-greedy transitions each. Every candidate receives those same reference tokens, for 390 prediction positions. KL divergence uses candidate probabilities as the first argument and reference probabilities as the second, at temperature one. Relative state L2 error uses the reference norm with a $10^{-30}$ floor, checked at transitions 0, 8, 32 and 64. These diagnostics describe drift along fixed traces, not free-running text quality.

The text evaluation uses public preprocessed WikiText-2 and Penn Treebank test files. Each pilot selects four windows per file. Every window resets recurrent state, consumes 32 context tokens and scores the next 128 targets. This yields 1,024 targets per candidate. The archive records 161 token IDs per window; the evaluator uses the first 160. Checkpoint training overlap with these files is unknown. The results are selected-window next-token losses, not standard whole-corpus perplexities.

The first pilot uses endpoint-spaced starts from `linspace(0, L-161, 4, dtype=int)`. The second uses midpoint starts `floor((i+0.5)*(L-161)/4)` for `i=0..3`. The midpoint rule and treatment list were recorded before reading the new results. They follow the development experiments and reuse the same files, so this is a complementary evaluation rather than an independent-corpus replication or a registered study. The all-U8 group-32 and group-128 dense-normalization endpoint runs complete an exploratory factorial after the primary pilot. All-U8 group 32 was not evaluated on the midpoint windows.

### Estimation

For each window we average the 128 target losses and subtract the reference window mean. All reported means weight the eight windows equally. Intervals use 5,000 bootstrap resamples of those eight paired windows, with NumPy generator seed 20261021 and percentile endpoints 2.5% and 97.5%. Pairing uses dataset and window identity. The intervals describe sensitivity to the selected windows. They are not population confidence intervals, and an interval spanning zero is not an equivalence test. Tokens within a window are not treated as independent samples.

## Results

### Normalization is the most sensitive tested family

```latex
\begin{table}[htbp]
\centering\small
\caption{One control family quantized with LUT2, group size 128. All large matrices remain unchanged. KL is candidate-to-reference. State error is relative L2.}
\label{tab:families}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Family & Elements & Mean KL & Max. KL & Max. state error\\
\midrule
Normalization & 56,832 & 12.064 & 24.687 & 1.514\\
Time mixing & 64,512 & 0.136 & 1.100 & 0.332\\
Decay & 1,188,864 & 0.061 & 1.875 & 0.310\\
Adaptation & 1,216,512 & 2.717 & 12.896 & 0.971\\
Value mixing & 549,120 & 0.149 & 4.970 & 0.483\\
Output gating & 2,359,296 & 1.098 & 9.972 & 0.478\\
\bottomrule
\end{tabular}
\end{table}
```

Normalization produces the largest mean and maximum KL under this treatment despite having the fewest elements. Adaptation and output gating also produce substantial deviations. This is evidence against allocating precision from tensor size alone in this checkpoint. It does not establish the mechanism of each error or a universal family ranking.

On the development traces, quantizing all controls with U8 group 128 gives maximum KL 6.4950. Group 32 lowers it to 0.3862. Group 32 with dense normalization gives 0.0119 and maximum relative state error 0.0215. These development results motivated the text policies; they are not an independent validation set.

### Dense normalization reduces the group-128 penalty

```latex
\begin{table}[htbp]
\centering\small
\caption{Change in mean next-token loss, nats per target. Brackets are conditional 95\% window-bootstrap intervals. E marks an exploratory endpoint completion. A dash means not evaluated.}
\label{tab:text}
\begin{tabular}{@{}lrr@{}}
\toprule
Control policy & Endpoint windows & Midpoint windows\\
\midrule
All U8, group 128 & $+0.1628\ [0.1257,0.2006]$ & $+0.1998\ [0.1095,0.2884]$\\
U8, group 128, dense norm\ E & $-0.0021\ [-0.0068,0.0029]$ & $+0.0034\ [0.0002,0.0066]$\\
All U8, group 32\ E & $+0.0217\ [0.00003,0.0449]$ & ---\\
U8, group 32, dense norm & $+0.0019\ [-0.0016,0.0054]$ & $-0.0002\ [-0.0044,0.0040]$\\
\bottomrule
\end{tabular}
\end{table}
```

Reference mean loss is 3.6465 nats on endpoint windows and 3.4521 on midpoint windows. Keeping normalization dense reduces the group-128 change to a small value on both. The midpoint residual is positive, including its conditional interval. We therefore describe a reduction of the penalty, not its elimination or proof of reference-equivalent quality.

The direct midpoint contrast of dense-normalization group 128 minus all-U8 group 128 is -0.1964 nats, with interval [-0.2856, -0.1050]. Dense normalization has lower loss in seven of eight midpoint windows. It has lower loss in all eight endpoint windows, with paired mean -0.1649 and interval [-0.1996, -0.1305]. This paired contrast is the paper's strongest result.

```latex
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/control_precision.pdf}
\caption{Recorded loss contrasts. Left: candidate minus native reference, with conditional window-bootstrap intervals. Right: dense-normalization group 128 minus all-U8 group 128 in each midpoint window. One midpoint window reverses the aggregate direction. WT denotes WikiText-2; PTB denotes Penn Treebank.}
\label{fig:precision}
\end{figure}
```

### Finer groups after normalization preservation

With normalization dense, group 32 minus group 128 has paired mean +0.0040 nats on endpoint windows and -0.0036 on midpoint windows. Their conditional intervals are [-0.0013, 0.0093] and [-0.0095, 0.0030]. The signs differ, and both intervals span zero. These pilots support preserving normalization before drawing conclusions about a finer control grouping. They do not establish that group 32 is necessary after that preservation.

## Interpretation and limitations

The matched interventions support a narrow causal statement about this evaluator. Changing the normalization treatment while holding the other control policies fixed substantially changes loss on the selected windows. They do not identify which normalization tensor dominates, whether activation scale explains the effect, or whether recurrence amplifies it. A per-layer analysis and longer trajectories would address those questions.

The evidence uses one small checkpoint and one CPU host. The six development prompts are short; text scoring uses 128 targets per reset. The endpoint treatment selection is partly exploratory, and the midpoint windows come from the same two files. There is no independent checkpoint, whole-corpus evaluation, task-accuracy study or calibrated competing-method baseline. The bootstrap does not correct selection bias or establish generalization. Runtime memory, compressed file size and packed inference speed are outside this experiment.

A stronger next study should fix treatment policies before evaluation, test several RWKV-7 checkpoints and longer contexts, and compare against a reproduced RWKVQuant baseline at matched total bytes. It should also measure a packed runtime if deployment efficiency is claimed. None of those measurements is supplied by the present pilot.

## Reproduction and artifact status

The prepared research artifact separates immutable recorded evidence from reruns. Its `recorded/` tree contains the original JSON, input windows, environment records and artifact hashes. Its `native/` tree contains copies of the research scripts adapted only for repository and input paths. `analyze_evidence.py` recomputes the loss contrasts from per-target records after checking window identities. It needs NumPy, but no checkpoint, native library or network access.

```text
python analyze_evidence.py
```

Native reruns require the measured engine revision, the identified checkpoint, converted FP16 model, tokenizer and CPU native library. Set the repository path and run from the extracted artifact root. The default model paths match the engine documentation; the artifact guide lists overrides and hashes.

```text
$env:RWKV_RESEARCH_REPO = "C:/path/to/SSD-RWKV-engine"
python native/round2/experiments/quality_research.py families
python native/round2/experiments/quality_research.py corpus
python native/round2/experiments/quality_research.py control_factorial
python native/round3/experiments/replication.py
```

The measured system was Windows 11, Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, with OMP/MKL/RWKV thread counts 4/4/1 and seed 20261021. The checkpoint SHA-256 begins `e10d7b1930c2644c`; the full digest and source URL are in the artifact guide. The engine is available at [the project repository](https://github.com/Kaboomlolxd/SSD-RWKV-engine). Model weights and native binaries are not redistributed in the research artifact.

At preparation time the evidence archive and preprint bundles are local release candidates. They have no registered DOI or arXiv identifier. The evidence-only reanalysis was run during manuscript preparation; a clean-machine native rerun was not performed. Public deposition and final rights metadata remain release steps. The companion technical report summarizes the same precision experiments and carries five separate systems evaluations as appendices. The two manuscripts share data and should not be counted as independent studies.

## Conclusion

For the tested RWKV-7 checkpoint, normalization is a small but sensitive part of the control inventory. Preserving its native precision sharply reduces the measured penalty of coarse grouped U8 controls on two selected-window pilots. The result supports a practical diagnostic for this implementation and a focused hypothesis for broader evaluation. It establishes neither a general quality guarantee nor an inference speed improvement.
