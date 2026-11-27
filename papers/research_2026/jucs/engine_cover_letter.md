# Draft cover letter for J.UCS

Dear Editors,

I would like to submit “SSD-RWKV: Sharing weights and bounding deployment
costs in CPU recurrent inference” for consideration as an original research
article.

The article evaluates how a CPU recurrent language model engine reuses weights
across requests, separates a native execution plan from its source checkpoint,
and operates under an enforced private memory limit. In a controlled replay
through one HTTP queue, enabling grouping reduced logical weight-provider work
by 30% and made the trace finish sooner in all three paired trials, with matching
responses and essentially the same peak private commit. A 35.5 KB plan replaced
a 5.90 GB native checkpoint at deployment for a 2.9B pack with identical measured
tokens, logits and recurrent state. Fetching that model's packed embedding rows
on demand enabled two successful traces at a 3.5 GiB private commit cap, where
both dense lookup runs stopped. A separate comparison shows where a resident
quantized alternative offers lower observed latency and different prediction
fidelity.

The Windows performance results concern named RWKV-7 checkpoints and one CPU
host. A Fedora build on the same host reproduces the small model's plan versus
checkpoint parity within that environment. The manuscript distinguishes storage
traffic from logical provider reads and private commit from physical memory. The extended report gives the
precision and integration studies, including comparisons with weak or negative
outcomes. The review artifact includes frozen protocols, raw records and
scripts that reproduce the reported analyses without model downloads.

Review artifact: [insert persistent URL for the reviewed version].

Related public material: [identify preprints or technical reports and describe
their overlap, if applicable].

[Confirm contact details, the journal's submission declarations, and the
complete AI use disclosure before submitting.]

Sincerely,  
Jincheng Shen
