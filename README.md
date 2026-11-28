# SSD-RWKV

A CPU-first inference engine for packed RWKV language models. It streams model
weights through a bounded provider while keeping recurrent state in memory.
The experimental Albatross backend runs ordinary RWKV-7 on NVIDIA CUDA with
weights streamed from a runtime pack.

## Try it

Install the project and run a small synthetic example:

```bash
python -m pip install -e ".[dev]"
python -m rwkv_ssd.tools.make_synthetic_pack --output demo_pack
python -m app.cli --model demo_pack --backend synthetic --mode resident --prompt "Hello" --max-tokens 16
```

For a real checkpoint, see the [model import guide](docs/MODEL_IMPORT.md). Check available CPU backends with `rwkv-ssd doctor`.

## NVIDIA CUDA streaming

Start with the 0.1B CUDA smoke test, then select
`MODEL_SIZE = "2.9B"` to measure a larger SSD workload. The notebook reports
warm and cold-start timings, GPU memory, storage reads, and kernel traces.
CUDA parity and throughput still need an NVIDIA run.
[Open the Colab notebook](https://colab.research.google.com/github/Kaboomlolxd/SSD-RWKV-engine/blob/main/bench/albatross_colab.ipynb) or follow the [local setup](docs/BACKENDS.md#nvidia-albatross).

## Papers

- [Systems study](papers/SSD-RWKV-systems-study.pdf): shared execution, worker serving, and memory-bounded deployment.
- [Main technical report](papers/SSD-RWKV-main-technical-report.pdf): the full study, including precision and quality analyses.

These reports are not peer reviewed. Their measurements concern specific RWKV-7 packs and workloads on one Windows CPU host.

## More information

- [Project status](docs/PROJECT_STATUS.md)
- [Backend setup](docs/BACKENDS.md)
- [Benchmarking](bench/README.md)
- [Experimental accelerator setup](docs/ACCELERATORS.md)
- [Reproduction guide](papers/research_2026/REPRODUCE.md)

## License

The engine uses the [SSD-RWKV Engine License 1.0](LICENSE), a custom license based on Apache-2.0 with an added network attribution requirement. See [NOTICE](NOTICE) and [licensing details](docs/LICENSING.md).
