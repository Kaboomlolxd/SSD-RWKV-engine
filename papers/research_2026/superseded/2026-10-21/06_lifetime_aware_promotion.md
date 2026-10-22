# A lifetime budget: When decoded weights repay their cost

Jincheng Shen · Project report · 21 October 2026

## Abstract

Under an additive cost model, retention is profitable when future saved work exceeds the initial decode cost and fits the RAM budget. We evaluate the existing request-length-aware planner in two bounded studies. Measured costs from twelve equal-size layers drive a replay; heterogeneous real matrices then test selection and concrete repeated multiplication. In the measured-cost replay, benefit/byte loses to highest-stall on eight of 24 accurate-forecast LUT2 cases. These results test a break-even rule and expose greedy selection failures. They do not establish live engine promotion speedups.

## 1  Question

A streamed runtime can repeatedly compute from compact weights or spend RAM to retain a decoded representation. Retention adds an initial cost. Its value depends on how often the weights will be reused before eviction or request completion.

The project implements a planner that estimates future saved work and chooses profitable items under a resident-byte cap. We ask when that decision pays off, how forecast error affects it and whether normalizing benefit by bytes improves selection.

## 2  Decision rule

For an item, let P be its one-time decode or promotion cost, S its saved work per future use and N the expected remaining uses. Net benefit is N times S minus P. The planner rejects nonpositive benefits, then greedily selects fitting items ordered by benefit per byte. Highest-stall and LRU-order baselines share the same profitability filter.

Promote only when N x S > P.

The rule assumes stable additive costs. A ratio ordering is a heuristic for budgeted selection, rather than an optimal knapsack algorithm. With uncertain horizons, the decision also depends on the forecast. A lower-bound horizon can avoid modeled loss only when the cost estimates themselves hold.

The engine integration promotes complete layers. The heterogeneous follow-up applies the same planner to matrices as an advisory experiment. It makes no change to engine granularity or retention code.

## 3  Two measured-cost studies

The first study measures warm staging and staging-plus-clone costs for twelve grouped-U8 block layers. All use 30,139,392 decoded FP32 bytes. Caps are 10%, 25% and 50% of their total. Five actual lengths and three forecast factors yield 135 policy replays. An exhaustive 4,096-subset oracle supplies the actual-length optimum [E1].

Accurate forecasts make benefit/byte tie highest-stall and the oracle in all fifteen budget/length cases. Equal sizes make that a weak ordering test. Forecasting four uses for an actual one-use request loses 5.97 ms at the 25% cap. The model captures wasted promotion work, not total inference time.

The follow-up uses attention key, FFN key and FFN value matrices. Their decoded sizes are 2.36, 9.44 and 9.44 MB. Separate U8 and LUT2 scenarios use measured decode costs and packed-minus-resident GEMV costs. Four caps, six actual reuse counts and three forecast factors produce 432 policy replays. Each oracle enumerates all eight subsets [E2].

Table 1. Accurate-forecast modeled comparisons against highest-stall.

| Codec | Ratio wins | Ties | Ratio loses | Max. oracle gap, ms |
| --- | --- | --- | --- | --- |
| U8 | 0 | 24 | 0 | 0.000 |
| LUT2 | 2 | 14 | 8 | 131.421 |

Heterogeneous sizes expose capacity effects that the equal-size layer replay cannot. These outcomes still depend on three selected matrices and local component timings. They are not evidence of general policy dominance.

## 4  Concrete workload check

Eight three-matrix workloads include decode cost in each of nine alternating samples. Decoded payloads stay within the cap; compact weights are resident.

Table 2. Median time relative to no promotion. Below one is faster.

| Codec / cap / uses | Benefit/byte | Highest stall | Oracle |
| --- | --- | --- | --- |
| U8 / 50% / 4 | 0.974 | 0.975 | 1.007 |
| U8 / 50% / 32 | 1.032 | 1.042 | 1.033 |
| U8 / 60% / 4 | 0.990 | 1.012 | 0.993 |
| U8 / 60% / 32 | 1.218 | 1.180 | 1.222 |
| LUT2 / 50% / 4 | 0.966 | 0.844 | 0.842 |
| LUT2 / 50% / 32 | 0.899 | 0.627 | 0.628 |
| LUT2 / 60% / 4 | 0.817 | 0.805 | 0.804 |
| LUT2 / 60% / 32 | 0.530 | 0.527 | 0.529 |

## 5  Limits and conclusion

At the 50% cap and 32 LUT2 uses, benefit/byte retains attention key and takes 401.2 ms; highest-stall retains FFN key and takes 279.5 ms. Some U8 settings also lose to no promotion.

U8 four-use rows select no matrices. The oracle uses component costs, not measured workload time. Complete blocks, arrivals and pressure remain untested.

FlexGen and Marconi precede this cost-aware framing [1, 2]. The evidence supports measuring break-even and reporting greedy selection failures.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/experiments/run_studies.py" promotion
& $P "$S/round2/experiments/systems_research.py" reuse
& $P "$S/round2/experiments/systems_research.py" promotion
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Sheng et al. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. 2023. arXiv:2303.06865. https://arxiv.org/abs/2303.06865

[2] Pan et al. Marconi: Prefix Caching for the Era of Hybrid LLMs. 2024. arXiv:2411.19379. https://arxiv.org/abs/2411.19379
