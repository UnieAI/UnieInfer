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
