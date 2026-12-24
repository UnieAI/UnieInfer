# UnieInfer

UnieInfer is an LLM inference engine maintained by UnieAI. It is a fork of
[TokenSpeed](https://github.com/lightseekorg/tokenspeed) by the
[LightSeek Foundation](https://lightseek.org/), released under the same MIT
license.

UnieInfer keeps TokenSpeed's design: a C++ scheduler as the control plane, a
Python execution plane, and a pluggable kernel system. On top of it, UnieAI
adds serving-engine optimizations and KV cache offload. This first release
covers GB10 support and KV cache offload for multi-agent workloads; more of
UnieAI's optimizations will follow. Everything not listed below is TokenSpeed
as of the base commit, and the TokenSpeed documentation applies to it.

## Base

| | |
| --- | --- |
| Upstream | [lightseekorg/tokenspeed](https://github.com/lightseekorg/tokenspeed) |
| Base commit | [`7fc13d4e`](https://github.com/lightseekorg/tokenspeed/commit/7fc13d4ea015d1c7765ee6fbf7bf6fefa2f107b8) (2026-12-14) |
| Python package, CLI, metric names | Unchanged from TokenSpeed (`tokenspeed`, `ts`, `tokenspeed:*`) |

## Changes from TokenSpeed

The changes below are by Jerry (kogby) and Mark Chu (Mark-Chu-19) at UnieAI.

### Integrated GPUs (NVIDIA GB10, sm_121)

- **Triton prefill attention tile.** The tile size is chosen from the
  per-block shared memory the device allows, including the opt-in limit. With
  head_dim 256, the previous fixed tile needed 114,688 B of shared memory,
  more than the 101,376 B an sm_121 block can use, and engine warmup failed.
- **Free memory on integrated GPUs.** On a GPU that shares one memory pool
  with the CPU, `cudaMemGetInfo` does not count reclaimable memory such as the
  page cache as free. The engine uses the host's available memory instead,
  capped at the device total
  ([NVIDIA note](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/#estimating-total-allocatable-device-memory-on-an-integrated-gpu-device)).

### Session demotion keeps the cache

In TokenSpeed, demoting a session or cache group marks its blocks the same way
as superseded inputs: they are dropped when evicted from the Device and are
not written to the Disk tier. UnieInfer separates the two cases:

| | `ended = false` (idle, will return) | `ended = true` (finished) |
| --- | --- | --- |
| TokenSpeed | Dropped | Dropped |
| UnieInfer | Evicted from the Device first, written back to Host L2, and cleaned to the Disk tier like any other block | Dropped |

A demotion changes the eviction order only; it moves no data by itself.
On Device eviction, a block the Disk tier already holds is no longer copied
back to Host L2. The design notes are in `docs/design/cache-concepts.md`
("Session cache hints and native capacity reports").

### Engine-timed demotion

A request may carry `cache_demote_after_s`. The engine demotes the request's
cache group that many seconds after the request ends, unless the group's next
request arrives first. The client sends no separate demotion message. The
engine refuses the field unless its scheduler replica has one member.

### Write-back fence metric

With `--enable-metrics`, the engine exports
`tokenspeed:cache_write_back_fence_seconds_total`: the device time that model
steps wait for evicted pages to reach Host L2, beyond the forward passes they
wait for anyway. It is measured on the GPU and adds no synchronization.

## Hardware support

UnieInfer supports what TokenSpeed supports at the base commit. GB10 (sm_121)
is in addition, and is experimental. It has been run with:

- Qwen3.8-27B in BF16, `--language-model-only`, `--attention-backend triton`
- Prefill CUDA graphs disabled (`--disable-prefill-graph`)
- Context up to 131,072 tokens, one GPU

Other models, kernels and settings on GB10 have not been checked.

## Preliminary results

Multi-agent coding workload on one GB10: N agents replay coding-agent traces
(96K-token initial context, two model requests per agent) and share a KV
cache that holds only some of their contexts, with a Host L2 and Disk tier
behind it. Two client policies are compared on the same image:

- `lru`: no hints; the engine evicts by LRU.
- `tool`: the client demotes an agent's session (`ended = false`) when the
  agent starts a long tool call or waits for a human, so its cache leaves the
  Device first and is kept on Host L2 and Disk.

| Agents | Policy | Makespan | Full recomputes | TTFT p95 |
| --- | --- | --- | --- | --- |
| 8 | `lru` | 1.81 h | 30 | 270 s |
| 8 | `tool` | 1.62 h | 26 | 189 s |
| 12 | `lru` | 2.40 h | 42 | 185 s |
| 12 | `tool` | 1.82 h | 32 | 141 s |

A full recompute is a request that reused less than half of its prompt from
the cache. At 12 agents, `tool` finishes 24% sooner than `lru`.

These are single runs; the differences have not been checked against
run-to-run variance. The runs use non-default settings: retraction snapshots
off (`--retraction-snapshot-ratio 0`), prefill CUDA graphs off, mixed batches
off, and the client limits how many agents run at once. The replay harness,
repeated runs, more baselines and the raw data will be published with the full
report.

## Installation

Build from source following TokenSpeed's
[getting started guide](https://lightseek.org/tokenspeed/guides/getting-started),
using this repository in place of TokenSpeed's.

### GB10

Build the image on the GB10 from the repository root. The image starts from
a CUDA 13.0 runner, so it runs on a GB10 driver that supports CUDA 13.0, and
`docker/gb10-constraints.txt` pins its Python packages to the versions the
preliminary results were measured with.

```bash
docker build -f docker/Dockerfile.gb10 -t unieinfer:gb10 .
```

Serve Qwen3.8-27B on one GB10, with the engine settings of the results and
a Host cache (the results also add a Disk tier):

```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  -v /path/to/Qwen3.8-27B:/models/model:ro \
  -v "$HOME/.cache/unieinfer:/root/.cache" \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  -p 127.0.0.1:8000:8000 \
  unieinfer:gb10 tokenspeed serve /models/model \
  --host 0.0.0.0 --port 8000 --served-model-name qwen \
  --language-model-only --attention-backend triton \
  --kv-cache-dtype bfloat16 --max-model-len 131072 --max-num-seqs 4 \
  --disable-prefill-graph \
  --max-total-tokens 530000 \
  --kvstore-size 11 --kvstore-write-policy write_back \
  --retraction-snapshot-ratio 0
```

- `--security-opt seccomp=unconfined`: the Host cache places its pinned
  buffers with `get_mempolicy`, and the Disk tier uses io_uring; Docker's
  default seccomp profile blocks both.
- `--max-total-tokens` and `--kvstore-size`: the GPU and the CPU share one
  memory pool, so size the Device KV cache (tokens) and the Host cache (GB)
  explicitly. With the defaults, the Device cache takes most of the memory
  and the Host cache does not fit, and the engine stops at startup.
- The mounted `/root/.cache` keeps the kernels FlashInfer and Triton compile
  for sm_121a, so a restart does not compile them again.

The server is ready when `curl http://127.0.0.1:8000/readiness` returns 200.
On GB10 only `/v1/completions` has been checked; `/v1/chat/completions`
currently fails for this model in the gateway's reasoning parser.

## Contributing

Pull requests are welcome. Sign off every commit (`git commit -s`) to certify
the [Developer Certificate of Origin](https://developercertificate.org/), and
run `pre-commit run --all-files` before committing.

## Security

Report vulnerabilities through GitHub's private vulnerability reporting on
this repository (Security tab, "Report a vulnerability"). Do not open a public
issue for a vulnerability. See [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 LightSeek Foundation;
UnieAI's changes are Copyright (c) 2026 UnieAI.

## Citation

If you use UnieInfer, please cite it and TokenSpeed:

```bibtex
@misc{unieinfer2026,
  author       = {{UnieAI}},
  title        = {{UnieInfer}: {LLM} Inference with {KV} Cache Offload for Multi-Agent Workloads},
  year         = {2026},
  howpublished = {\url{https://github.com/UnieAI/UnieInfer}}
}
```

```bibtex
@misc{tokenspeed2026,
  author       = {{TokenSpeed Team}},
  title        = {{TokenSpeed}: A Speed-of-Light {LLM} Inference Engine},
  year         = {2026},
  howpublished = {\url{https://github.com/lightseekorg/tokenspeed}}
}
```
