# Native grouped-U8 embedding row lookup

On the CPU native layer-streaming path, enable per-token embedding row
lookup for a grouped-U8 pack:

```powershell
$env:RWKVCPP_NATIVE_ROW_EMBEDDING = '1'
rwkv-ssd --model C:/models/example.pack --checkpoint C:/models/example.plan --backend rwkvcpp --mode streaming --prompt "Hello" --max-tokens 16
```

The embedding lookup reads the scales and quantized bytes for each requested
row, then applies the same stored dtype conversion as full-table
materialization. Repeated IDs within one lookup share the decoded row.
Weight matrices and the vocabulary projection use their existing paths.
The pack format, checkpoint, and plan do not need to change.

The option is off by default. It applies to streamed, unsharded CPU native
embeddings whose quantization groups do not cross row boundaries and whose
provider supports range reads. Other cases use the existing dense loader.
Malformed grouped-U8 headers or lengths are reported as errors. Long
prompts with many distinct IDs can make many small reads. Measure your
workload before preferring this path for latency.

The memory being reduced is private commit from materializing the table
and its conversion scratch. File-backed working set and physical storage
traffic are separate quantities.

On the reported 2.9B pack, two native processes completed 32- and 256-token
synthetic prompts at a 3 GiB Windows Job private commit cap. Their measured
working sets reached about 4.29 GiB. Prefill for 256 tokens took 99–167 s,
with less than 0.06% of that time inside embedding lookup. Use the memory
result independently of your latency requirement. See the
[controlled context study](../papers/research_2026/evidence/2026-11-25-native-embedding-context/README.md).
