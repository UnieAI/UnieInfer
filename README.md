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

## Installation

Build from source following TokenSpeed's
[getting started guide](https://lightseek.org/tokenspeed/guides/getting-started),
using this repository in place of TokenSpeed's.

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
