# Where should a recurrent language model spend its precision budget? Evidence from RWKV-7

## Abstract

We compare three ways to allocate a fixed number of BF16 vector slots in grouped-U8 RWKV-7 models: normalization, a width-matched control allocation and a loss-calibrated ranking. On a 0.1B checkpoint, the normalization rule improved agreement with resident FP16 from 88.4% to 96.5% relative to the width-matched allocation, despite removing less squared weight error. Calibration improved source-distribution fidelity relative to normalization at both 0.1B and 2.9B, but did not improve observed-token loss consistently and changed none of the 256 sampled grammatical decisions at either size. In a separate 2.9B pack qualification, retaining normalization passed a fixed numerical gate that uniform U8 failed. The results distinguish what different precision choices buy at an equal serialized byte budget on the tested checkpoints.

## A choice that arises when packing a model

A model file can spend its last few high-precision slots on the weights with the largest reconstruction errors, on parameters known to perform a sensitive operation, or on parameters selected using calibration data. These rules can disagree even when they cost exactly the same number of bytes. A deployment engineer also has to decide what counts as success: predicting observed text well, reproducing the original model's distribution, or making the same decision on a task.

RWKV-7 provides a concrete setting for this question [@rwkv7]. It updates a fixed-size recurrent state at each token. Large matrices implement projections, while smaller vectors mix features, control keys and rescale or offset normalized activations. An error in a vector can enter many recurrent updates. The storage occupied by that vector says little about its effect on the prediction.

We study a file format that can quantize these smaller parameters as well as matrices. Our unit of choice is an entire vector, and every competing vector at a given checkpoint has the same width and source type. This lets us distinguish which values deserve precision from how many bytes the file occupies. We ask which parameters a simple normalization rule and a loss-calibrated rule prioritize, and measure what each buys on a native CPU engine and an independent grammar diagnostic. The model sizes, storage constraints and tasks bound the answer.

## Prior work and the comparison being made

RWKVQuant uses distribution-based proxies to choose scalar or vector representations and optimizes codebooks for element-wise multiplication. Its reported RWKV-6-14B low-bit configuration uses a different model, codec and byte budget [@rwkvquant]. HAWQ-V2 uses Hessian traces for layer-wise mixed precision [@hawq2]. Here the large matrices are identical between candidate packs; only the allocation of BF16 vector slots changes. Our first-order baseline is cheap enough to specify and reproduce, but is not a reproduction of either method.

Many matrix quantizers already leave normalization parameters in floating point. In particular, the [rwkv.cpp quantizer used here](https://github.com/Kaboomlolxd/rwkv.cpp/blob/33fb428712cf64ecc1c11a193036a41fb2ebe71a/rwkv_quantize.inc) restricts matrix quantization to eligible two-dimensional tensors. The empirical question is what happens when a packer that compresses vectors is given a fixed allowance to undo that compression. No comparison with a published, unmatched headline score can answer it.

## Experimental design

We use two BF16 RWKV-7 source checkpoints, 0.1B (12 blocks, width 768) and 2.9B (32 blocks, width 2,560). For complete packs we split values into groups of 32, store each group's minimum and maximum in FP32, and encode a value's position in that range as an unsigned byte. Some policies instead retain selected vectors as contiguous source BF16 values. The pack manifest fixes tensor identities, codecs, alignment and offsets. We compare both the sum of record lengths and the full aligned weight-file length. The counts exclude JSON metadata and separately required runtime files.

The continuation suite samples three non-overlapping windows from each of four files: Austen's *Emma*, Melville's *Moby-Dick*, the HTTP Semantics specification (RFC 9110) and the CPython 3.13 release notes. These files were new to the fixed-control study; the same windows later compared calibration with normalization. The independent BLiMP samples cover plural subject–verb agreement, determiner–noun agreement, anaphor number and agreement across a distractor noun. Pretraining overlap is unknown. We do not treat individual next tokens as independent replicates, and the reported intervals are per comparison, without adjustment across checkpoints or secondary metrics.

{{fixed_method}}

{{calibrated_method}}

### Execution and interpretation

We run the complete-pack continuation comparisons through the same Windows CPU engine, native library and tokenizer on an Intel Core Ultra 7 258V. The reference is the resident native FP16 artifact; the candidate is a complete, natively executed pack. Each target is an observed token, also supplied to the model before predicting the next position. Source fidelity is measured separately by KL divergence from the full reference distribution, greedy top-one agreement and terminal recurrent-state error. Reused windows, short contexts and the grammar diagnostic do not constitute independent replications of the native primary outcome. Only the grammar pairs were new to the calibrated follow-up.

An earlier component intervention supplies the motivation. With matrices fixed at native values, we individually changed control precision and uploaded the reconstructed values into the same dense execution path. Keeping normalization removed 99.48% and 99.57% of the *additional selected-window loss* caused by group-128 U8 control quantization at 0.1B and 2.9B, respectively. This experiment does not measure the end-to-end quality of a compressed model, nor does it imply a 99% reduction in overall language-model loss.

## Results

{{selection_result}}

{{fixed_result}}

{{primary_result}}

{{task_result}}

### A separate native qualification decision

For the 2.9B checkpoint, a previously specified runtime probe required minimum top-10 overlap of 0.8, maximum KL of 0.05 and maximum relative state error of 0.1 across 27 comparison positions. The complete pack retaining normalization passed all three (0.90, 0.0114, 0.0333); uniform U8 failed all three (0.50, 0.2318, 0.2228). Yet on six previously evaluated windows with 384 targets the normalization-minus-uniform mean NLL difference was $+0.000591$ nats per target, with a conditional interval of $[-0.011750,0.012932]$. The two results concern different outcomes. A passing gate can be valuable for an application requiring source-model fidelity even when the evaluation has not demonstrated lower observed-token loss. The calibrated pack was scored diagnostically and has no certificate from this gate.

## Practical interpretation and limitations

At both checkpoints the independent ranking retained all attention-normalization scales and biases. It also gave a substantial minority of slots to recurrent controls, particularly key controls. The checkpoint-specific name maps allow a developer to reproduce either allocation without running the calibration fit. A change in stored weight error, local sensitivity, source fidelity and task accuracy should be evaluated against its own target: they are different quantities even for weight files with the same length.

How much is the choice worth if file size is flexible? The existing 2.9B production g32 pack keeps the other small controls dense as well. It occupies 3,689,844,744 weight bytes, just 1,572,864 bytes (1.50 MiB; about 0.043%) above the normalization pack. On the earlier 384 targets, their observed-token NLLs were 2.59628 and 2.59632, respectively. These observations supply no equivalence bound, but they put the engineering decision in proportion. If another 1.50 MiB is acceptable, retaining all small controls is a simple alternative to calibration. The equal-byte study answers the narrower question a format with a fixed allocation must resolve; it does not make small vectors a major source of total model compression.

Our calibration perturbs one vector at a time around the original dense model. It does not account for interactions among quantized vectors and matrices. Eight literary snippets cannot represent all inputs. Evaluation uses two related checkpoints, one bit-width policy for the matrices, four continuation files, four English agreement paradigms and one CPU host. The source checkpoint and deployed native model also use different arithmetic; the native probes estimate discrepancies on their particular inputs. The study has no prespecified acceptable-loss margin and cannot establish task noninferiority. Holding file bytes fixed does not hold latency or working set fixed, and the measured streaming engine still uses a separate FP16 file to construct its layer plan.

The next discriminating experiment would repeat the comparison at another byte budget with a task on which reference performance is further from ceiling, specifying an acceptable decision change before evaluation. A second architecture would test whether the attention-normalization result transfers; another host would instead test portability of the implementation.

## Conclusion

Keeping normalization is a simple, defensible default for the tested pack format. At the same file size, calibration improves fidelity to resident FP16 on the tested text, while its effect on observed-token loss is small and varies by checkpoint. The sampled grammar decisions are unchanged. The fixed numerical gate supplies a deployment check independent of those two outcomes. The findings identify useful metrics and candidate allocations for other experiments; the tested models, byte budgets and tasks bound the claims.

## Data, code and tool use

The accompanying research artifact includes the frozen protocols, per-snippet derivatives, selected tensor names, pack identities, per-target and per-pair scores, native probes, analysis scripts and reproduction instructions. Model weights and full third-party corpora are separate inputs. The source identifiers and sampling procedure identify the exact extracts; the BLiMP data are attributed to Warstadt et al. [@blimp]. The research article and author-created figures carry CC BY 4.0; the engine and third-party inputs have separate licenses.

OpenAI Codex (GPT-6) assisted this revision with study design, programming, local experiment execution, analysis of saved records, figures, literature searches and manuscript drafting. Its role included drafting and reviewing the calibrated comparison and the agreement diagnostic.
