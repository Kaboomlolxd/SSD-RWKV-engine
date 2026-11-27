# Publication route for SSD-RWKV

> Historical proposal from November 2026. Journal submission is no longer planned.

The primary publication should be an original systems paper. The question is
what changes when a recurrent CPU engine separates model weights, execution
plans, and session state. RWKV-7 is the implementation and evaluation scope.
GitHub stars neither establish nor invalidate the measured findings.

For the first submission, lead with a deployment decision a reader can
repeat: compare sharing a sweep, replicating a worker, and loading a pack
under a fixed memory limit. Keep the precision result and exact system-prefix
reuse in the extended report as separate mechanisms with separate controls.
Publishing an archive with an executable model-free audit and one small
native reproduction gives a new reader a way to evaluate the work before
committing to the engine. A person outside the project repeating one headline
comparison would address the one-host limitation more directly than adding
another feature to the main article.

The strongest reason to publish is that another implementer can test the
same choices in their own engine. Lead with questions practitioners already
face: can I avoid installing two copies of the model, what happens when
memory is capped, and what does grouping buy over replicating workers?
The packs are inputs to reproduce those comparisons. Their compatibility
with other engines is a separate question.

## What to put in front of a reviewer

1. **Deploy without duplicate model weights.** A 35,504-byte plan replaces a
   5,898,633,804-byte native checkpoint for the tested 2.9B packed path.
   Include execution with the source file absent and exactly matched tokens,
   final logits, and state. The 61.5% figure compares the sum of weight
   payload and planning input against the previous streamed configuration.
2. **Measure what reusable weights buy in the same process.** In the
   zero-wait queue control, grouping reduced median trace time from 61.12
   to 47.51 seconds and logical provider work by 30%. Peak Job private commit
   was 1.019 GiB under both policies and all 72 responses agreed. In the
   separate operator comparison, four workers finished sooner than a
   shared queue with a 120 ms collection window, using 4.125 versus 1.019
   GiB peak private commit. The separate four-session study backs the
   mechanism with token and inspected-state checks.
3. **Measure what compression costs.** Keep the cleanest quality comparison
   and the native resident baseline in the main text. Move mask provenance,
   extra codec contrasts and calibration derivations to the supplement.
   The current allocation result is useful to pack designers, but the
   tested budget and two related checkpoints make it a narrow headline.
4. **Measure which execution paths fit a hard limit.** At 5 GiB of Windows
   Job private commit, two packed U8 paths and resident Q4_K completed the
   same 2.9B trace, while resident FP16 did not. Q4_K remains a credible
   alternative: it finished sooner in that trace and diverged more from
   FP16 in the earlier text evaluation. In a matched follow-up at 3.5 GiB,
   both dense-embedding runs failed and both row-lookup runs completed.
   At 5 GiB, row lookup reduced peak private commit by about 27% with exact
   token, final-logit and state parity.

## Venue order

- **J.UCS** is the first fee-confirmed research target. Use its official
  format, checked AI disclosure, and a coherent comparative evaluation.
  Article fit will turn on what readers learn from the design and evidence.
- **Software: Practice and Experience** is the closest topical alternative.
  Confirm the full fee policy of the traditional route before choosing it.
- **JOSS and JMLR MLOSS** are separate software routes. First resolve the
  license, release and installation workflow. Check JOSS's public-history
  and software review criteria, and MLOSS's evidence of an active community.
  GPLv3 or AGPLv3 can fix the open-source-license gate if the author has
  the necessary rights. They cannot satisfy the project-history or user
  evidence requirements by themselves.

## A publication that also helps people try the engine

1. Prepare one manuscript and archive the exact source, scripts, protocols
   and raw evidence it cites. Link the archive from the manuscript. Keep
   the extended report as the supplement and the precision paper as a
   working draft. J.UCS permits preprint archiving under its [self-archiving
   policy](https://lib.jucs.org/about).
2. Give reviewers two entry points: a model-free audit of the saved results
   and a fresh run using the smaller model. Include build instructions, the
   pack recipe, the singleton and shared execution commands and expected
   outputs. Also give the source URLs, hashes and plan recipe for the full
   2.9B deployment. Confirm redistribution terms before archiving any model
   payload.
   Include the [standalone runtime source snapshot](jucs/README.md) as well
   as the protocol overlay. The pinned native fork was inaccessible to
   anonymous users when checked. The standalone source contains the native
   and ggml revisions and can be audited without credentials or models.
3. Ask one person with a clean environment to repeat a result and record the
   exact setup, failures and outcome. Start with plan portability or output
   parity because both have explicit pass conditions. For a timing claim,
   ask them to run both arms and publish the measured ratio on their host.
   This is independent evidence even if the repository's star count stays
   flat.

For the journal, the editorial risk is that the engineering choices look
familiar and the evaluation looks too local. The evidence should therefore
show which controls support each conclusion and where the engine loses:
worker replication can complete a trace faster, a resident quantized model
can win on latency, and serving from a warm file cache can hide disk traffic.
That gives the comparisons a purpose beyond documenting available features.

## Next study with the most publication value

The fixed-budget, same-endpoint and zero-wait queue comparisons are
recorded. The next serving study should use an independent host and vary
load, adjacency of compatible requests and output lengths. Include an
ordinary worker pool with the same total CPU allocation if claiming a
policy recommendation independent of compute resources. Test a sparse
trace as well as a sustained backlog so a deployment can see when
grouping is useful. The Windows pack-span probe verifies that an
unbuffered control drives device-level reads while reopening a warm file
does not. The complete-generation experiment extends that check to a
native inference path.

The most useful expansions address claims the present paper cannot make:

| Proposed experiment | What it could establish |
| --- | --- |
| Compare the same RWKV-7 checkpoint in the engine and a pinned [llama.cpp RWKV-7 backend](https://github.com/ggml-org/llama.cpp/blob/master/src/models/rwkv7.cpp). Build the GGUF from the exact source weights if conversion supports the checkpoint, verify input IDs and predictions first, and compare matched CPU allocation, latency and actual memory. | Whether the deployment tradeoffs matter when an operator can pick a maintained external runtime. Different precision or mmap settings are configuration comparisons; keep the same-engine ablations to identify causes. |
| Repeat the same-process serving control on a second CPU and with sparse, bursty and sustained arrivals. Compare a worker pool at the same CPU allocation and include a baseline that runs all requests independently. | When weight reuse helps users under a real mix of arrivals, and when queueing or incompatible limits erase the benefit. |
| Ask an outside reader to follow the [0.1B recipe](jucs/REVIEWER_START.md) using a regenerated pack, then repeat a memory or serving comparison on that computer. | Whether the current source and instructions are sufficient for an independent reader. The clean Fedora build on WSL already tests software portability on the original computer. |
| Map the cap boundary after row lookup, vary prompt length, and separately record system pressure, working set and physical reads on an actual low-memory host. | Whether the engine fits a machine with a specific physical-memory budget, subject to the tested hardware and workload. |
| Compare allocation rules at multiple, materially different byte budgets and use held-out tasks or another recurrent architecture, with acceptance margins set in advance. | Whether there is a reusable precision allocation rule. The current pack-local results show a measurable sensitivity, with limited impact on the sampled task. |
