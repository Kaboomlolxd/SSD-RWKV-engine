---
title: 'SSD-RWKV: An engine for measuring CPU recurrent inference tradeoffs'
tags:
  - Python
  - recurrent language models
  - inference
  - memory management
authors:
  - name: Jincheng Shen
    affiliation: 1
affiliations:
  - name: Independent researcher
    index: 1
bibliography: paper.bib
---

# Summary

SSD-RWKV is an inference engine for experiments on weight storage, memory
residency and recurrent session state. It targets RWKV models, whose state
size is independent of consumed context length for a fixed architecture
[@rwkv; @rwkv7]. Large model weights can still exceed the memory available to
an application. SSD-RWKV lets researchers change how those weights are
represented and loaded while using a common generation interface.

The software includes model-pack conversion and validation, resident and
streaming execution modes, CPU backend adapters, session-state storage, and
instrumentation for reads, staging and execution. A synthetic backend allows
small infrastructure experiments without downloading model weights. Real
model inputs and native backend assets are supplied separately by the user.
The current measured scope is CPU inference. Accelerator adapters require
their own hardware validation.

# Statement of need

CPU deployment involves decisions with different consequences. A compact
representation can reduce active weight bytes while adding decode cost or
changing predictions. Retaining decoded weights spends memory to avoid later
work. Concurrent recurrent sessions can share weights while requiring
separate state. Researchers and application developers need to compare these
choices through the same interface and preserve the identity of the
checkpoint, pack and measured workload.

SSD-RWKV addresses that need by separating the pack format, weight provider,
backend and session state. Its intended users are researchers studying
recurrent inference and developers evaluating CPU deployment choices. The
engine's contribution is the experimental control and accounting these
interfaces provide. They support joint measurements of prediction loss,
request completion and process memory for a specified deployment choice.

# State of the field

The rwkv.cpp project provides native RWKV inference and is a backend used by
this engine [@rwkvcpp]. SSD-RWKV adds provider-controlled weight access,
pack-level policies and research instrumentation around that computation.
The existing native implementation remains responsible for model execution;
the engine gives researchers a place to compare loading and residency
decisions through a common interface.

FlexGen and LLM in a flash study inference with constrained memory and model
offloading [@flexgen; @flash]. Their architectures and execution settings
differ from this CPU recurrent system. RWKVQuant studies quantization
methods tailored to RWKV [@rwkvquant]. SSD-RWKV supplies an execution and
measurement path for evaluating representation choices. A new quantization
method can use that path to report its own quality and performance evidence.

These distinctions motivate a separate engine. The project needs tensor
residency, native upload and session-state identity to be controlled together,
while retaining existing model implementations. That requirement exceeds a
standalone matrix benchmark or a command-line wrapper around native
generation. It also makes backend reuse preferable to reimplementing model
arithmetic.

# Software design

A pack manifest names tensors and records their shape, representation,
offset, byte length and residency. A weight provider locates payloads,
manages owned cache entries and supplies tensors to staging and execution.
The backend updates the model state. The session interface supports
generation and continuation independently of the physical weight layout.

The engine distinguishes logical provider bytes, owned allocations, native
backend memory and file mappings. These quantities answer different
questions. A provider byte counter records engine activity; physical SSD
traffic depends on the operating system cache and requires device
measurement. A provider cache cap also leaves backend and process overhead
outside its bound.

Pack checks and artifact-bound quality certificates help identify compatible
inputs. A certificate applies to the tested artifact and workload; it cannot
qualify arbitrary prompts or longer trajectories. Resident inference remains
the reference for evaluating a changed representation or execution policy.

# Research impact statement

The project's own studies use SSD-RWKV to answer questions that depend on
the whole weight path. For example, a researcher can build two packs with
the same aligned weight-file size, select different parameters to retain
at source precision, and check that every unaffected payload is identical.
The researcher can then reset recurrent state at the same context and score
the same continuation with each pack. Retaining per-token scores lets others
reanalyze the comparison without native inference or redistributing the
checkpoints.

A second use is to distinguish changes in model representation from changes
in serving behavior. The provider reports how many bytes it supplies while
the request harness records completion time and whole-process memory. These
records let a developer ask whether reading fewer weight bytes helps their
workload and see when another allocation, such as the vocabulary head,
dominates process memory. The companion research manuscript reports the
experiments; independent external use has not yet been established.

Source, installation instructions, the synthetic example and model-import
documentation are available in the
[repository](https://github.com/Kaboomlolxd/SSD-RWKV-engine).
Checkpoint weights are not distributed with the source. The [precision study](https://github.com/Kaboomlolxd/SSD-RWKV-engine/tree/main/papers/research_2026) in the companion artifact includes protocols, per-token records, input hashes and instructions for rerunning the saved-record analyses. This draft has no archival release identifier.

# AI usage disclosure (draft)

OpenAI Codex assisted with experiment code, data analysis, manuscript drafting and editing, and documentation in the November 2026 revision. Before submission the author must add any other tools, model versions and earlier uses, and document their own design decisions and review of the code, records and text.

# References
