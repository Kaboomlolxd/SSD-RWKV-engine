# Preserving normalization precision in RWKV-7 control quantization

## Abstract

We test whether a small set of normalization tensors should retain its native precision when recurrent controls are quantized. In one 0.1B RWKV-7 checkpoint, normalization accounts for 1.05% of the tested control elements but produces the largest measured divergence under a one-family-at-a-time two-bit treatment. We then compare grouped eight-bit policies while holding the large matrices and input tokens fixed. Quantizing all controls in groups of 128 increases next-token loss by 0.1628 and 0.1998 nats per target on two sets of eight selected text windows. Preserving normalization reduces these changes to -0.0021 and 0.0034. The second set gives a paired reduction of 0.1964 nats, with a conditional window-bootstrap interval of [0.1050, 0.2856]. The result supports normalization preservation in this configuration. The short windows, shared source files and single checkpoint limit generalization; packed execution efficiency is not measured.

## Introduction

Recurrent language models update a fixed-size state at each token. Their weights include large projection matrices and smaller tensors that control normalization, mixing, decay, adaptation and gating. A storage policy based only on tensor size can overlook the numerical role of those controls. Repeated state updates make this a practical question even when a tensor occupies few bytes.

This paper asks whether preserving normalization precision can reduce the loss penalty of grouped control quantization in RWKV-7. We first intervene on one control family at a time. We then compare normalization precision and group size while holding the checkpoint, native evaluator, large matrices and input tokens fixed. The unit of evidence is a matched numerical intervention in one implementation.

The main result is a paired intervention: preserving normalization removes most of the measured group-128 U8 penalty on both selected-window pilots. A preceding family ablation identifies normalization as the most sensitive of six tested families under the selected two-bit treatment. After normalization is preserved, the pilots show no consistent further benefit from reducing group size to 32. The accompanying artifact records the tensor inventory, input identities, per-target measurements and analysis procedure.

## Related work

RWKV and RWKV-7 describe recurrent language models and their state updates [@rwkv,rwkv7]. RWKVQuant already studies quantization tailored to the RWKV family, including scalar and vector representations and activation-aware choices [@rwkvquant]. Quamba and Quamba2 study quantization in selective state-space models [@quamba,quamba2]. These works make nonuniform sensitivity in recurrent models an established research concern.

Our experiment isolates control families through a common native evaluator and then tests one preservation rule. It does not introduce sensitivity-aware quantization in general. We do not reproduce RWKVQuant or the Quamba methods, so the results give no ranking against them. The contribution is the measured contrast and its reproducible scope.

## Experimental design

### Checkpoint and numerical path

We use `rwkv7-g1d-0.1b-20260129-ctx8192.pth` and its converted FP16 native model. The checkpoint has 12 blocks. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. Every large block matrix, embedding and vocabulary head remains at the native reference value in the control experiments.

A treatment encodes selected source controls, decodes them, converts the reconstruction through the existing native bridge and uploads a dense tensor. The effective intervention therefore includes the codec and the bridge's native conversion. Before each treatment, all controls return to their reference values. The dense round trip produces zero measured logit and state deviation. The experiment measures numerical effects. It does not exercise a packed control kernel or measure a memory saving.

### Control families and codecs

The inventory contains 5,435,136 source elements. Normalization comprises 56,832 elements, about 1.05% of the inventory. The six attention time-mixing vectors are concatenated in the engine's native order before treatment. The artifact records each native target and its source element count.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Tested control inventory. Counts refer to source elements before conversion to native tensors. The six time-mixing vectors are combined in the native representation.}
\label{tab:inventory}
\begin{tabularx}{\linewidth}{@{}lr>{\raggedright\arraybackslash}X@{}}
\toprule
Family & Elements & Native targets\\
\midrule
Normalization & 56,832 & Block normalization weights and biases, including \path{att.ln_x}\\
Time mixing & 64,512 & \path{att.x_rwkvag}, \path{ffn.x_k}\\
Decay & 1,188,864 & \path{att.w0}, \path{att.w1}, \path{att.w2}\\
Adaptation & 1,216,512 & \path{att.a0}, \path{att.a1}, \path{att.a2}, \path{att.k_k}, \path{att.k_a}, \path{att.r_k}\\
Value mixing & 549,120 & \path{att.v0}, \path{att.v1}, \path{att.v2}\\
Output gating & 2,359,296 & \path{att.g1}, \path{att.g2}\\
\bottomrule
\end{tabularx}
\end{table}
\FloatBarrier
```

The family ablation uses LUT2, a two-bit index into four learned values per contiguous group of 128 flattened elements. Stored values add metadata beyond the two index bits. A family is a functional grouping, so its result does not identify a single causal parameter. A ranking under LUT2 need not hold under another codec.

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

For each window we average the 128 target losses. Candidate-minus-reference changes and direct policy contrasts both weight the eight windows equally. The primary contrast is

```latex
\begin{equation}
D=\frac{1}{8}\sum_{w=1}^{8}\left(\bar\ell_{w,\text{dense norm},128}-\bar\ell_{w,\text{all U8},128}\right),
\end{equation}
```

where negative values favor dense normalization. Intervals use 5,000 bootstrap resamples of the eight paired windows, with NumPy generator seed 20261021 and percentile endpoints 2.5% and 97.5%. Pairing uses dataset and window identity. These conditional intervals describe sensitivity to the selected windows, not population confidence or quality equivalence. Tokens within a window are not treated as independent samples.

## Results

### Normalization is the most sensitive tested family

```latex
\begin{table}[!htbp]
\centering\small
\caption{One control family quantized with LUT2, group size 128. All large matrices remain unchanged. KL is candidate-to-reference. State error is relative L2.}
\label{tab:families}
\begin{tabular}{@{}lrrr@{}}
\toprule
Family & Mean KL & Max. KL & Max. state error\\
\midrule
Normalization & 12.064 & 24.687 & 1.514\\
Time mixing & 0.136 & 1.100 & 0.332\\
Decay & 0.061 & 1.875 & 0.310\\
Adaptation & 2.717 & 12.896 & 0.971\\
Value mixing & 0.149 & 4.970 & 0.483\\
Output gating & 1.098 & 9.972 & 0.478\\
\bottomrule
\end{tabular}
\end{table}
```

Normalization produces the largest mean and maximum KL under this treatment despite having the fewest elements. Adaptation and output gating also produce substantial deviations. This is evidence against allocating precision from tensor size alone in this checkpoint. It does not establish the mechanism of each error or a universal family ranking.

On the development traces, quantizing all controls with U8 group 128 gives maximum KL 6.4950. Group 32 lowers it to 0.3862. Group 32 with dense normalization gives 0.0119 and maximum relative state error 0.0215. These development results motivated the text policies; they are not an independent validation set.

```latex
\FloatBarrier
```

### Dense normalization reduces the group-128 penalty

```latex
\begin{table}[!htbp]
\centering\small
\caption{Change in mean next-token loss, nats per target. Brackets are conditional 95\% window-bootstrap intervals. E marks an exploratory endpoint completion only; the midpoint treatment list was fixed before those results were read. A dash means not evaluated.}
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

Reference mean loss is 3.6465 nats on endpoint windows and 3.4521 on midpoint windows. Keeping normalization dense reduces the group-128 change to a small value on both. The midpoint residual remains positive, including its conditional interval. The result is a reduction of the penalty and does not demonstrate reference-equivalent quality.

The direct midpoint contrast of dense-normalization group 128 minus all-U8 group 128 is -0.1964 nats, with interval [-0.2856, -0.1050]. Dense normalization has lower loss in seven of eight midpoint windows. It has lower loss in all eight endpoint windows, with paired mean -0.1649 and interval [-0.1996, -0.1305]. This paired contrast is the paper's strongest result.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/control_precision.pdf}
\caption{Recorded loss contrasts. Left: candidate minus native reference, with conditional window-bootstrap intervals. Right: dense-normalization group 128 minus all-U8 group 128 in each midpoint window. One midpoint window reverses the aggregate direction. WT denotes WikiText-2; PTB denotes Penn Treebank.}
\label{fig:precision}
\end{figure}
\FloatBarrier
```

### Finer groups after normalization preservation

With normalization dense, group 32 minus group 128 has paired mean +0.0040 nats on endpoint windows and -0.0036 on midpoint windows. Their conditional intervals are [-0.0013, 0.0093] and [-0.0095, 0.0030]. The signs differ, and both intervals span zero. These pilots support preserving normalization before drawing conclusions about a finer control grouping. They do not establish that group 32 is necessary after that preservation.

## Interpretation and limitations

The direct policy contrast changes only normalization treatment within a common group-128 configuration. This isolates its effect on the selected-window losses in this evaluator. The family ablation uses a different codec and supplies a diagnostic rather than a numerical explanation of the U8 result. Neither experiment identifies which normalization tensor dominates, whether activation scale explains the effect, or whether recurrence amplifies it. Per-layer interventions and longer trajectories would address those questions.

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

At preparation time the evidence archive and preprint bundles are local release candidates without a DOI or arXiv identifier. The evidence-only reanalysis was run during manuscript preparation; a clean-machine native rerun was not performed. Public deposition and the artifact's data rights statement remain release steps. This manuscript and its author-created figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The engine and research scripts retain PolyForm Noncommercial 1.0.0; third-party inputs retain their own terms.

The companion technical report summarizes the same precision experiment and includes five systems evaluations as appendices. The two manuscripts share precision data and are not independent studies.

## Conclusion

For the tested RWKV-7 checkpoint, normalization is a small but sensitive part of the control inventory. Preserving its native precision sharply reduces the measured penalty of coarse grouped U8 controls on two selected-window pilots. The result supports a practical diagnostic for this implementation and a focused hypothesis for broader evaluation. It establishes neither a general quality guarantee nor an inference speed improvement.
