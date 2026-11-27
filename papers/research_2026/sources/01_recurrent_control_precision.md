# Preserving normalization precision in RWKV-7 control quantization

## Abstract

We study how normalization precision affects quantization of RWKV-7 recurrent controls. The experiment changes control representations while holding projection matrices, input tokens and the native evaluator fixed. On a 0.1B checkpoint, preserving normalization reduces the group-128 U8 loss penalty from 0.2036 to 0.0011 nats per target across 12 selected windows from three text sources. A shorter six-window check on a 2.9B checkpoint reduces the penalty from 0.9744 to 0.0042. The policy removes 99.48% and 99.57% of these measured penalties for 2.88% and 1.43% more encoded control bytes. A new 0.1B component experiment uses six disjoint windows with longer contexts and 512 targets each. At equal encoded control bytes, preserving normalization biases leaves a 0.0127-nat penalty, compared with 0.1376 for preserving affine scales. The source normalization values are BF16; restoring them through BF16 is exact, and FP16 rounding adds only 0.000031 nats per target. These results support allocating precision by control function. They concern the tested affine-U8 representation and source values, rather than a general requirement for FP32 normalization or a complete compressed model's deployment efficiency.

## Introduction

Recurrent language models update a fixed-size state at each token. Their weights include large projection matrices and smaller tensors that control normalization, mixing, decay, adaptation and gating. A storage policy based only on tensor size can overlook the numerical role of those controls. Repeated state updates make this a practical question even when a tensor occupies few bytes.

This paper asks whether preserving normalization precision can reduce the loss penalty of grouped control quantization in RWKV-7. We first intervene on one control family at a time. We then compare normalization precision and group size while holding the checkpoint, native evaluator, large matrices and input tokens fixed. The unit of evidence is a matched numerical intervention in one implementation.

The main result is a paired intervention. Preserving normalization removes most of the measured group-128 U8 penalty on both selected-window pilots. A preceding family ablation identifies normalization as the most sensitive of six tested families under the selected two-bit treatment. A 30 October follow-up on three new evaluation files repeats the contrast on the 0.1B checkpoint and tests it on a 2.9B checkpoint. The 0.1B studies show no consistent further benefit from reducing group size to 32 after normalization is preserved. An analogous group-32 control intervention was not evaluated on 2.9B. The artifact records tensor inventories, input identities and per-target measurements.

## Study overview

| Study | Model and sample | Purpose |
| --- | --- | --- |
| Family development | 0.1B; six prompts, 390 fixed-trace positions | Diagnose sensitivity under one-family LUT2 interventions. |
| Endpoint and midpoint pilots | 0.1B; eight windows and 1,024 targets per pilot | Compare preservation and group size; some endpoint treatments are exploratory. |
| October follow-up | 0.1B: 12 windows, 3,072 targets. 2.9B: six windows, 768 targets. | Test the fixed preservation contrast on three new evaluation files. |
| November components | 0.1B; six fresh windows, 3,072 targets per policy | Separate scale, bias and location; check floating-point source restoration. |

All studies share an evaluator and a policy developed on the small
checkpoint. The later protocols were fixed before their candidate scoring,
after earlier results were known. Intervals resample selected windows, not a
model population.

## Related work

RWKV and RWKV-7 define the recurrent architectures considered here [@rwkv,rwkv7]. Earlier work already studies low-bit recurrent language models [@recurrentquant]. The relevant question is therefore which numerical choices require special treatment in this architecture.

RWKVQuant is the closest methodological comparison [@rwkvquant]. It selects scalar or vector quantization through coarse and fine weight-distribution proxies and optimizes codebooks for element-wise multiplication. It also identifies nonlinear operators that obstruct parameter fusion in RWKV. Our experiment fixes the grouped-U8 codec and changes only the set of controls that retains native precision. This narrower intervention measures a component effect; it does not reproduce RWKVQuant's calibration, hybrid representation or complete-model evaluation. A direct comparison would need the same checkpoint, calibration data, evaluation windows and complete encoded byte budget.

Quamba studies sensitivity of selective-scan inputs and outliers in outputs. Its recipe combines input scaling with a Hadamard transform of outputs [@quamba]. Quamba2 adds sorting, clustering and per-state-group quantization for Mamba variants at several weight and activation precisions [@quamba2]. MambaQuant uses variance-aligned rotations, including a Karhunen-Loeve transformation and a smoothing-based rotation [@mambaquant]. These studies establish that recurrence and operator structure matter for quantization. Their architectures, activation treatments and execution paths differ from the RWKV-7 control intervention here, so their published accuracy or latency values are not matched baselines.

GPTQ, AWQ and SmoothQuant provide general post-training quantization context [@gptq,awq,smoothquant]. We neither introduce sensitivity-aware quantization nor demonstrate superiority to these methods. The contribution is a measured normalization-preservation effect, its representation cost and the component experiments that delimit it.

## Numerical question

Let $F_\theta$ be the fixed native evaluator and let $Q_g$ denote the grouped-U8 encode, decode and native-conversion path with group size $g$. A policy selects which control tensors pass through $Q_g$. The comparison holds every other model parameter fixed. It estimates the change in teacher-forced loss caused by that implemented replacement on specified token windows.

For a normalization operation with a fixed input $z$, write its standardized input as $u(z)$ and its affine output as $\gamma\odot u(z)+\beta$. Perturbing only the affine parameters gives the exact local identity

```latex
\begin{equation}
\delta y=\delta\gamma\odot u(z)+\delta\beta,\qquad
\|\delta y\|_\infty\leq
\|\delta\gamma\|_\infty\|u(z)\|_\infty+\|\delta\beta\|_\infty.
\end{equation}
```

This identity explains why tensor size alone does not bound a normalization perturbation. It does not predict the measured loss effect. Later inputs also change, and nonlinear recurrent updates can suppress or enlarge the initial error. Identifying that propagation requires activation and state measurements. We use the identity to motivate separate scale, bias and normalization-location interventions rather than to claim a stability theorem.

## Experimental design

### Checkpoint and numerical path

The original experiments use `rwkv7-g1d-0.1b-20260129-ctx8192.pth` and its converted FP16 native model. The checkpoint has 12 blocks. Their engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The October follow-up uses a dirty working tree at `97bd13cab7a8b30ec6a497949566b3350d15c042` and records its runner hash. The November extension records HEAD `e7153ab61455efcade1e97cd4e2958b19271bfc5`, dirty status and hashes of the runner and relevant engine modules. The commit alone therefore does not identify either later working tree. Every large block matrix, embedding and vocabulary head remains at the native reference value in the control experiments.

A treatment encodes selected source controls, decodes them, converts the reconstruction through the existing native bridge and uploads a dense tensor. The effective intervention therefore includes the codec and the bridge's native conversion. Before each treatment, all controls return to their reference values. The dense round trip produces zero measured logit and state deviation. The experiment measures numerical effects. It does not exercise a packed control kernel or measure a memory saving.

The name FP16 describes the converted model, not every tensor allocation.
On the small checkpoint, normalization source tensors have BF16 values and
the native bridge stores them in FP32 slots. Preserving native values keeps
the source values exact. It does not test a requirement for additional
mantissa precision beyond the checkpoint.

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

The policy byte comparison needs to count the complete control encoding, not
only the 56,832 normalization elements. If native target $i$ has $n_i$ source
elements, the engine's grouped U8 uses $8+n_i+8\lceil n_i/128\rceil$ bytes
before container alignment: an eight-byte codec header, one byte per element
and two FP32 extrema per group.
The all-U8 policy sums this expression over every target. The dense-norm
policy sums it over non-normalization targets and adds the native stored bytes
for each normalization target. Its incremental cost is therefore the native
normalization bytes minus the grouped-U8 bytes for those targets. The
inventory reports source elements, not the full native allocation or packed
file layout, so a numeric whole-model saving is not established here. The
numerical experiment uploads dense reconstructed tensors for both policies.

### Development traces and text windows

Six recorded development prompts provide a prompt endpoint and 64 reference-greedy transitions each. Every candidate receives those same reference tokens, for 390 prediction positions. KL divergence uses candidate probabilities as the first argument and reference probabilities as the second, at temperature one. Relative state L2 error uses the reference norm with a $10^{-30}$ floor, checked at transitions 0, 8, 32 and 64. These diagnostics describe drift along fixed traces, not free-running text quality.

The text evaluation uses public preprocessed WikiText-2 and Penn Treebank test files. Each pilot selects four windows per file. Every window resets recurrent state, consumes 32 context tokens and scores the next 128 targets. This yields 1,024 targets per candidate. The archive records 161 token IDs per window; the evaluator uses the first 160. Checkpoint training overlap with these files is unknown. The results are selected-window next-token losses, not standard whole-corpus perplexities.

A separate follow-up, fixed before scoring on 30 October, uses the WikiText-2
and Penn Treebank validation files and Tiny Shakespeare. The two validation
files differ from the earlier test splits. Shakespeare supplies a different
text source, though it is one work rather than a representative corpus. Four
seeded windows per source are selected for 0.1B, each with 64 context tokens
and 256 targets. The 2.9B check uses two windows per source, each with 64
context tokens and 128 targets, because native CPU inference is slower. The
runner hashes files and token windows, checks exact dense control round-trip
logits and state, and records every per-target loss. Training overlap remains
unknown, and the follow-up does not report whole-corpus perplexity.

The first pilot uses endpoint-spaced starts from `linspace(0, L-161, 4, dtype=int)`. The second uses midpoint starts `floor((i+0.5)*(L-161)/4)` for `i=0..3`. The midpoint rule and treatment list were recorded before reading the new results. They follow the development experiments and reuse the same files, so this is a complementary evaluation rather than an independent-corpus replication or a registered study. The all-U8 group-32 and group-128 dense-normalization endpoint runs complete an exploratory factorial after the primary pilot. All-U8 group 32 was not evaluated on the midpoint windows.

### Estimation

For window $w$ with $m_w$ scored targets, define $\bar\ell_{w,p}$ as the mean negative log probability under policy $p$. Candidate-minus-reference changes and direct policy contrasts weight the $W$ windows equally. For a paired comparison of dense normalization and all-control U8, the estimand is

```latex
\begin{equation}
D=\frac{1}{W}\sum_{w=1}^{W}\left(\bar\ell_{w,\text{dense norm},128}-\bar\ell_{w,\text{all U8},128}\right),
\end{equation}
```

where negative values favor dense normalization. The pilots use $W=8$, $m_w=128$ and 5,000 paired-window bootstrap resamples with seed 20261021. The October follow-ups use $W=12$, $m_w=256$ for 0.1B and $W=6$, $m_w=128$ for 2.9B, with seed 20261030. All report percentile endpoints at 2.5% and 97.5%. Pairing uses dataset and window identity. These conditional intervals describe sensitivity to the selected windows. Tokens within a window are not treated as independent samples.

### Weighting and exploratory comparisons

Within each experiment, windows have equal target counts. Equal-window
weighting therefore equals equal-target weighting and assigns equal weight
to source files because their window counts also match. Reference means are
3.6465 nats per target for the endpoint pilot and 3.4521 for the midpoint.
The paired preservation effects equal -4.52% and -5.69% of those means.
These percentages describe loss scale, not task-level quality equivalence.

Family, group-size and component comparisons are exploratory. We report
their effect sizes and window directions without a multiplicity-adjusted
confirmatory test. All intervals retain the selected checkpoints and source
files. Window bootstrap resampling cannot estimate uncertainty over unseen
checkpoints or correct unknown training overlap.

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

The direct midpoint contrast of dense-normalization group 128 minus all-U8 group 128 is -0.1964 nats, with interval [-0.2856, -0.1050]. Dense normalization has lower loss in seven of eight midpoint windows. It has lower loss in all eight endpoint windows, with paired mean -0.1649 and interval [-0.1996, -0.1305]. These matched comparisons motivated the later follow-ups.

The effect is present in both files, with different magnitudes. The four
WikiText-2 windows average -0.1764 nats on the endpoint placement and -0.0863
on the midpoint placement. The four Penn Treebank windows average -0.1535 and
-0.3065 nats, respectively. These are file-specific means of the recorded
paired window changes; four selected windows in each file do not support a
corpus-wide estimate.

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

### Follow-up results on new files and a second checkpoint

On 0.1B, all-control group-128 U8 adds $+0.203589$ nats per target versus
the native reference across 12 selected windows and 3,072 targets. Keeping
normalization at its native value changes this to $+0.001056$. The direct
paired contrast is $-0.202533$ nats, interval
$[-0.251348,-0.156158]$, and favors dense normalization in all 12 windows.
The source-specific means are $-0.188449$ on WikiText-2 validation,
$-0.205027$ on PTB validation and $-0.214124$ on Shakespeare. Preserving
normalization adds 166,352 encoded control bytes over all-U8 group 128,
before pack alignment. Keeping normalization native is not free, but this
small increment coincides with a large loss-penalty reduction in the tested
configuration.

The normalization-only group-128 intervention adds $+0.209402$ nats per
target. This supports normalization quantization as a contributor to the
all-control loss increase on this checkpoint. Group-32 U8 with dense
normalization changes mean loss by $-0.000305$ versus native, compared with
$+0.001056$ at group 128. The follow-up does not show a consistent need for
group 32, which costs 1,008,432 additional control bytes.

On the 2.9B checkpoint, the smaller six-window evaluation gives an all-U8
group-128 loss increase of $+0.974424$ nats. The dense-normalization policy
has $+0.004232$ nats against native. Its paired contrast against all-U8 is
$-0.970192$, interval $[-1.283202,-0.626679]$, with lower loss in all six
windows. The dense-normalization residual interval against native is
$[-0.000963,0.008092]$. It includes zero, but six windows cannot establish
quality equivalence. Results at both model scales point in the same
direction. The 2.9B evidence is a short selected-window scale check, not a
second independent study.

### Source sensitivity in the recorded follow-up

A separate identity-checked reanalysis on 12 November recomputes losses from
each recorded target and validates window pairing and control-byte totals.
Resampling within each source file, with 5,000 draws and seed 20261112, gives
conditional intervals of $[-0.250806,-0.157796]$ for the 0.1B preservation
contrast and $[-1.140087,-0.800298]$ for 2.9B. These intervals hold the three
source files fixed. They are a sensitivity analysis, not a replacement for
the originally specified window bootstrap. The 2.9B interval narrows because
the source means differ substantially and their weights are held fixed.

Omitting any one source leaves the paired mean negative. The remaining
two-source means range from $-0.209575$ to $-0.196738$ on 0.1B and from
$-1.207820$ to $-0.838369$ on 2.9B. Thus no single source alone accounts for
the aggregate direction. Three files, including two familiar benchmark
splits, remain a small and nonrepresentative text sample.

### Normalization components on longer windows

The 12 November protocol was fixed after the earlier results were inspected
and before the new candidate scoring. It selects two seeded windows per
source from the same three files, rejecting any overlap with the October
0.1B windows. Each fresh state consumes 256 context tokens and scores 512
targets. There are six windows and 3,072 targets per policy. This changes both
the text positions and scoring horizon, so a larger effect than in October
cannot be attributed to context length alone.

All component policies keep non-normalization controls at grouped U8, group
128. A preserved scale is a normalization `weight`; a preserved bias is its
`bias`. Attention normalization denotes `att.ln_x`. Block normalization
denotes `ln0`, `ln1` and `ln2`. The reference and two floating-point checks
leave all other controls native.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Exploratory 0.1B component interventions on six fresh windows. Loss changes are relative to the same native reference. U8 rows include codec headers; preserved controls use native allocation bytes. FP16 and BF16 rows count hypothetical two-byte normalization values, without a container header. All rows execute dense native uploads.}
\label{tab:components}
\begin{tabularx}{\linewidth}{@{}Xrr@{}}
\toprule
Control policy & Loss change, nats/target & Control bytes\\
\midrule
Native & $0$ & 11,222,016\\
All U8, group 128 & $+0.314384$ & 5,776,936\\
U8, preserve all normalization & $+0.003139$ & 5,943,288\\
U8, preserve normalization scales & $+0.137577$ & 5,860,112\\
U8, preserve normalization biases & $+0.012701$ & 5,860,112\\
U8, preserve attention normalization & $+0.011736$ & 5,830,888\\
U8, preserve block normalization & $+0.305369$ & 5,889,336\\
Native, normalization rounded to FP16 & $+0.000031$ & 11,108,352\\
Native, normalization through BF16 & $0$ & 11,108,352\\
\bottomrule
\end{tabularx}
\end{table}
\FloatBarrier
```

Full normalization preservation has lower loss than all-U8 in all six windows.
Its paired mean is $-0.311246$ nats per target, with ordinary window-bootstrap
interval $[-0.402727,-0.218667]$ and source-stratified interval
$[-0.362290,-0.260201]$. Each of the four consecutive 128-target segments
also has a negative aggregate contrast, between $-0.349580$ and $-0.272030$.
These segments share a recurrent trajectory and are not independent
replications. They show the direction persists across this scoring horizon;
they do not establish monotone error accumulation.

Bias preservation leaves a much smaller residual than scale preservation at
the same encoded control bytes. Attention-normalization preservation also
recovers most of the observed penalty, whereas block-normalization
preservation recovers little. The bias and location interventions overlap.
Their effects cannot be added or used to identify one dominant tensor without
an intersection or per-layer experiment.

BF16 reconstruction changes no native control payload, and every recorded
target loss equals the native reference. This is a no-change check because
the source values are already BF16. FP16 rounding changes three native
normalization payloads, with maximum source absolute error no larger than
$2.99\times10^{-8}$, and adds $0.0000305$ nats per target. These checks narrow
the interpretation to the tested quantizer and value distribution. They do
not evaluate low-precision accumulation or change the native runtime's
allocation dtype.

## Precision allocation under a byte budget

For an implementer, the intervention is a decision about where to spend
representation bytes. Let $B_Q$ and $B_P$ be encoded control bytes for uniform
U8 and normalization preservation, and let $d_Q$ and $d_P$ be their measured
loss increases relative to the same native reference. The byte increment is
$(B_P-B_Q)/B_Q$; the fraction of the observed penalty removed is
$1-d_P/d_Q$, provided $d_Q>0$. These are descriptive ratios for a specified
comparison. Neither is a model-accuracy percentage or a RAM measurement.

```latex
\begin{table}[!htbp]
\centering\small
\caption{The cost of preserving normalization in the October follow-up. The denominator is the all-control U8 representation. Penalty removal refers only to the selected-window loss increase.}
\label{tab:allocation}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Checkpoint & Extra bytes & Byte increase & Penalty removed & Targets\\
\midrule
0.1B & 166,352 & 2.88\% & 99.48\% & 3,072\\
2.9B & 1,457,328 & 1.43\% & 99.57\% & 768\\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

On the small checkpoint, reducing the remaining U8 groups from 128 to 32
after preserving normalization spends another 1,008,432 encoded control
bytes. Its October loss contrast is $-0.00136$ nats per target, while the
earlier pilots give contrasts of opposite signs. The evidence favors testing
the inexpensive preservation rule before paying for finer groups throughout
the controls. It does not establish an optimal policy.

The November equal-byte comparison sharpens this decision. The bias and
scale policies each occupy 5,860,112 encoded control bytes, yet the bias
policy's mean loss penalty is 0.124876 nats lower. Byte count alone cannot
rank those two choices. Preserving the complete normalization values has a
lower observed mean loss for another 83,176 encoded bytes.
This result supports a role-dependent pack policy and a regression check for
quantizer changes. Actual resident memory, complete-model quality and request
latency require an execution study of the chosen pack.

## Interpretation and limitations

The direct policy contrast changes only normalization treatment within a common group-128 configuration. This isolates its effect on the selected-window losses in this evaluator. The family ablation uses a different codec and supplies a diagnostic rather than a numerical explanation of the U8 result. The November interventions locate much of the sensitivity in bias and attention-normalization treatments, but do not identify their intersection, a dominant layer or a recurrence-amplification mechanism. Per-layer interventions and activation measurements would address those questions.

The original pilots use one small checkpoint, short development prompts and 128 targets per reset. The endpoint treatment selection is partly exploratory, and the midpoint windows come from the same two files. The October follow-up adds validation files, 256-target windows and a short second-checkpoint check. The November components add a longer horizon on the small checkpoint, using the same three files. All measurements use one CPU host and a shared evaluator. Whole-corpus evaluation, downstream accuracy and calibrated competing-method baselines remain absent. The bootstrap does not correct selection bias, unknown training overlap or dependence within a source file. Runtime memory, complete compressed file size and packed inference speed require separate measurements.

A stronger study should freeze the precision policy before new scoring, test more checkpoints and independent corpora, and compare against a reproduced RWKVQuant baseline at matched complete-model bytes. Longer contexts and downstream tasks are also needed. A packed runtime must be evaluated before claiming deployment efficiency.

## Broader impact

Precision allocation may reduce representation cost for recurrent inference
if subsequent packed-runtime evaluation preserves acceptable quality. The
present measurements do not establish energy or environmental savings.
Publishing per-target records and failed configurations can help researchers
identify degradation before deployment. Lower inference costs can also
expand harmful uses of language models. This numerical study does not
evaluate those uses or provide task-specific safety guarantees.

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

The 22 October evidence archive and preprint bundles are older snapshots and do not include the follow-up reported here. The 30 October runs used the existing local engine, checkpoints and dataset files; no clean-machine reproduction was performed. No DOI or arXiv identifier has been assigned. The artifact's scoped evidence rights are stated in `LICENSE-evidence.txt`. This manuscript and its author-created figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The current engine and research scripts use the separate software license in the repository root LICENSE and NOTICE; third-party inputs retain their own terms.

The main technical report summarizes this precision experiment and includes five supporting systems evaluations as appendices. The manuscripts share precision data and are not independent studies.

The November protocol, token windows, complete per-target records and
identity-checked analyses are under `papers/research_2026/evidence/2026-11-12/`.
`experiments/reproduce_normalization.py` reruns or reanalyzes the frozen study
in a new directory. `REPRODUCE.md` gives commands and the distinction between
native reruns and evidence-only analysis. The November engine run is local,
not a clean-machine reproduction. Its source dtypes and native-library
identity are recorded separately from the pre-scoring environment.

## Conclusion

Preserving source normalization values reduces the tested grouped-U8 loss
penalty in two RWKV-7 checkpoints. In the October follow-up, spending 166,352
and 1,457,328 extra encoded control bytes removes more than 99% of the
measured loss increases. On fresh longer 0.1B windows, preserving biases is
more effective than preserving affine scales at equal control bytes, and
preserving attention normalization recovers most of the penalty. BF16 source
values and the nearly unchanged FP16 check rule out a general claim that
this result requires FP32 normalization. The practical contribution is a
measured precision-allocation rule with an explicit byte cost. Broader
checkpoint, downstream and packed-runtime evidence is still required to
judge complete deployment choices.
