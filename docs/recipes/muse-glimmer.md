<a id="muse-glimmer"></a>
# Muse Glimmer 1.5

Serve Muse Glimmer 1.5, a 30B dense model with text, image and video input.

## Prerequisites

- Complete the [Getting started](../guides/getting-started.md) setup so that the
  `ts` command is available.
- A checkpoint with the architecture `MuseGlimmerForConditionalGeneration`. The
  BF16 weights take about 52 GiB of device memory.

## Launch the server

```bash
ts serve /path/to/Muse-Glimmer-1.5-30B \
  --served-model-name glimmer \
  --attention-backend mha \
  --kv-cache-dtype bfloat16
```

Add `--language-model-only` to leave the image and video encoder out.

## Model behavior

- `ts serve` selects the `muse` reasoning and tool parsers, so thinking arrives
  as `reasoning_content`. The model thinks before it answers: a small
  `max_tokens` can end a response before its answer starts.
- 39 of the 52 layers attend to the last 2,048 tokens and 13 to the whole
  context. The two kinds have separate KV pages.
- Tensor and data parallelism are supported. Pipeline and context parallelism
  are refused at startup.

## Serve the NVFP4 checkpoint

The NVFP4 checkpoint takes about 17 GB on disk. Its MLP is NVFP4 in weights and
activations; the attention projections, the embedding and the head are NVFP4
weights under BF16 activations. It needs FlashInfer's CuTe-DSL BF16 x NVFP4 GEMM
(NVIDIA Blackwell, including the GB10) and serves text only:

```bash
ts serve /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --served-model-name glimmer \
  --language-model-only \
  --attention-backend mha \
  --kv-cache-dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs 4 \
  --max-total-tokens 530000 \
  --disable-prefill-graph
```

On the GB10 the device and the host share one memory. Set `--max-total-tokens`
and `--kvstore-size` explicitly, and leave room for everything else the machine
runs. With these values one GB10 decodes about 16 tokens/s for one request and
15 tokens/s for each of four, and reads a prompt of 6,671 tokens in 2.5 s.

[docker/gb10-glimmer](https://github.com/UnieAI/UnieInfer/blob/main/docker/gb10-glimmer/README.md)
packages this command, the
draft and the settings below as a one-command install for a GB10.

## Add the DFlash2 draft

The draft `Muse-Glimmer-1.5-30B-NVFP4-assistant` proposes blocks of 16 tokens and
borrows the target's embedding and head. Add these flags to the NVFP4 command:

```bash
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

The draft keeps its own KV cache, about 20 KB per token of
`--max-total-tokens`. That is more than the target's 13 KB: 400,000 tokens take
12.6 GiB for both, 1,060,000 take 33.4 GiB.

Speed depends on how many proposed tokens the target accepts. On one GB10, with
greedy decoding of 128 to 256 tokens:

| Requests | Prompt tokens | Without the draft (tokens/s each) | With the draft (tokens/s each) |
| --- | --- | --- | --- |
| 1 | 271 | 16 | 56-81 |
| 1 | 6,671 | 15.7 | 24-55 |
| 4 | 6,671 | 14.9 | 20-45 |

The draft does not shorten the time to the first token.

`--speculative-num-draft-tokens 8` verifies half the block. On the GB10 it was no
faster for one or four requests, because a step reads every weight whatever its
width; it accepted 20% to 35% fewer tokens per step on code. Keep the default.

## Keep conversations across a restart

Add a Host tier and a [local directory](../configuration/cache-tiers.md#a-local-directory-that-outlives-the-process)
with the `async` values shown there. On one GB10 with `--kvstore-size 20`, a prompt
of 13,160 tokens took 4.9 s to its first token when nothing was cached and 0.8 s
as the first long prompt after a restart; one of 24,160 tokens took 1.0 s after
the restart.

Host and device share one memory on the GB10, so a large Host tier mostly holds a
second copy of what the device cache has. With the directory in place,
`--kvstore-size 6` instead of 20 left 11 GB more memory available, and prompts
still came back from the directory after a restart: 60,160 tokens in 3.3 s
(24.6 s uncached), and four of 13,160 tokens at once in 0.7 to 1.6 s.

A step stays about as fast as a conversation grows: 86 ms at 13,000 tokens and
93 ms at 104,000. Reading 13,000 new tokens goes from 4.6 s to 7.7 s over the same
range, because new tokens still attend to the cached ones.

For several users, add
`--chunked-prefill-size 4096 --prefill-decode-min-interval 3 --prefill-scheduling-policy short-prefill-first`,
which lets running answers continue while long prompts are read.
