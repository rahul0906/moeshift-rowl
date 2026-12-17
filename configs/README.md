# MoEShift configuration

The setup wizard uses the following SSD presets. The [standard template](moeshift.json)
contains the Qwen profiles. The [Inkling template](inkling-2-mini.json) and
[MiniCPM5 template](minicpm5.json) are also available as standalone configs.

| Model ID and alias | Prefill slots | Protected slots per layer or visit |
|---|---:|---:|
| `qwen4-35b-a3b-rco-gsq-iq3-xxs` | 256 | 6 |
| `qwen-3.8-flash-next-rco-gsq-iq3-xxs` | 512 | 24 |
| `inkling-2-mini` | 128 | 6 |

## Ordinary GGUF models

To use a [supported model](../docs/supported-architectures.md) without SSD
expert streaming, add its GGUF path and alias to the configuration:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": {
    "my-model": {
      "args": {"model": "/path/to/model.gguf", "alias": "my-model"}
    }
  }
}
```

The `env` object and `moe-experts` are optional. Other generic arguments in the
reference below remain available. Omit `moe-prefill-bank`, `moe-decode-bank`,
`prefill-max-tokens` and expert runtime `env` settings for ordinary model configurations;
they are rejected without `moe-experts`. Loading directly from GGUF uses the standard defaults
unless a generic argument is explicitly configured; it does not enable adaptive
expert banks, growing KV buffers or the GPU keepalive.

Both kinds of model configurations can coexist under `models`. Existing SSD model configurations need
no migration. Architecture comes from the GGUF, not the alias: `moe-experts`
requires `qwen4exp`, `qwen35moe`, `inkling2_loop` or `minicpm5_moe` and a matching manifest. Invalid experts cause
an error; the server never silently switches to ordinary loading.
Qwen models may also use ordinary loading by omitting the expert settings.
A full Qwen model may require substantially more memory than its SSD model configuration.

See [architectures and verification status](../docs/supported-architectures.md).
The wizard prepares experts for its three presets. MiniCPM5 MoE is manual only;
use the [MiniCPM5 configuration](minicpm5.json) and preparation steps below.

## Manual setup

1. Download the GGUF for your model, keeping all shards together. If you
   already prepared experts for that exact GGUF, skip to step 3.

   | Tested model | GGUF downloads |
   |---|---|
   | ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF · IQ3_XXS | [Shard 1][qwen4-model] and [BF16 n-gram table][qwen4-ngram] |
   | ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF · IQ3_XXS | [Shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true) and [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf?download=true) |

   For Qwen4, name the BF16 table `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`
   and put it next to shard 1. The setup wizard handles this naming when it
   downloads the files or uses a local copy.

2. Prepare and verify the experts. For a Homebrew install, the example below
   assumes the Qwen4 GGUF shards are in Downloads. Adjust `MODEL` for your file
   (use the first shard for a split model) and choose a new or empty `EXPERTS`
   directory. Keep both the GGUF and the prepared files.

   ```sh
   MODEL="$HOME/Downloads/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
   EXPERTS="$HOME/.moeshift/models/qwen4-35b-a3b-rco-gsq-iq3-xxs/experts"
   PREFIX="$(brew --prefix moeshift)"
   TOOL="$PREFIX/share/moeshift/tools/moe/experts.py"
   "$PREFIX/libexec/bin/python" "$TOOL" extract --model "$MODEL" --out-dir "$EXPERTS"
   "$PREFIX/libexec/bin/python" "$TOOL" verify --model "$MODEL" --experts "$EXPERTS"
   ```

3. Open the configuration file printed by the wizard. For the default or XDG location:

   ```sh
   open -e "${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json"
   ```

   Under `models`, find your model ID from the table above. In its `args`,
   replace `model` with the full GGUF path and `moe-experts` with the full path
   to the folder containing `manifest.json`. Use actual paths in JSON:
   `~` and `$HOME` are shell shortcuts and are not expanded there.
   Keep the existing alias and tuning values. You can remove model configurations you do not use.

4. Save the file and run `moeshift`. Use the displayed API URL and the model
   ID in your client. The first inference request loads the model.

[qwen4-model]: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true
[qwen4-ngram]: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-BF16.gguf?download=true

## Qwen4 GSQ-RCO IQ3_XXS

Select Qwen4-35B-A3B GSQ-RCO IQ3_XXS in the wizard or follow the
[manual setup](#manual-setup). Allow 70 GB on the SSD for both GGUF files and
the extracted experts.

The [Qwen4 benchmarks](../README.md#tests-and-benchmarks) used this model with
`args.threads` set to `10`, `env.LLAMA_MOE_PROTECTED_SLOTS` set to `14` and
`env.LLAMA_MOE_QUIET` set to `0` for diagnostics.

For faster decode with a larger expert cache, change these two entries in
the Qwen4 model's existing `env` object.

```json
{
  "LLAMA_MOE_PROTECTED_SLOTS": 36,
  "LLAMA_MOE_PREFETCH_READ": 0
}
```

Keep the 12-slot window, lookahead enabled with depth 3, 256 prefill slots,
zero shared decode slots and `args.spec-type` set to `none`. The 30 extra
slots over the six-slot preset add about 1.42 GB of expert storage. The
packed path skips prediction work and reads missing experts on demand.

## MiniCPM5-15B-A2.5B

MiniCPM5 is configured manually and is not currently offered by the setup wizard.
The [template](minicpm5.json) uses 160 prefill slots to cover all potentially
selected experts during batched prefill, a 16-slot decode window for the 16
active experts per layer, zero shared decode slots, and disables lookahead and
protected slots. Preparing the experts needs about 14.44 GB of additional SSD
space, on top of the original GGUF.

Prepare experts from the model with the bundled Python extractor (included in
the source tree and Homebrew package):

```sh
python3 tools/moe/experts.py extract \
  --model /path/to/MiniCPM5-15B-A2.5B-Q8_0.gguf \
  --out-dir /path/to/experts \
  --fuse-gate-up
python3 tools/moe/experts.py verify \
  --model /path/to/MiniCPM5-15B-A2.5B-Q8_0.gguf \
  --experts /path/to/experts
```

Copy `minicpm5.json`, then replace the `model` and `moe-experts` paths with the
local GGUF and prepared expert directory. A smaller context can reduce KV-cache
memory; the template uses 4096. Launch a source build with:

```sh
build/bin/moeshift --config /path/to/minicpm5.json
```

The optional fused gate/up layout lets the runtime issue one expert matmul for
the two projections per routed layer. Its speed benefit depends on the prompt,
SSD state, and Metal workload, so compare it with the split layout on the
target Mac. Omit `--fuse-gate-up` to keep the split layout. This manual
configuration requires a source build containing MiniCPM5 MoE support; current
packaged releases may not include it.

## Images with Qwen4

Download [the Qwen4-35B-A3B BF16 vision projector](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf).
Add `"mmproj": "/path/to/mmproj-Qwen4-35B-A3B-BF16.gguf"` to `args` for your existing
Qwen4-35B-A3B model. Keep the existing model ID, GGUF shards and expert
directory. Relative projector paths resolve from the configuration file.
MoEShift loads the projector with the model on the first request. The
projector and its working buffers require additional memory.

On `POST /v1/chat/completions`, send an array of `text` and `image_url`
parts in the user message. Put the image bytes in a base64 data URL. The
server accepts inline images, so the client reads local files or fetches
remote images before sending them. This example sends a PNG:

```sh
python3 - image.png qwen4-35b-a3b-rco-gsq-iq3-xxs <<'PYTHON' | \
  curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path
import sys

image = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
print(json.dumps({
    "model": sys.argv[2],
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
    ]}],
    "max_tokens": 128,
}))
PYTHON
```

Use the alias and port from your configuration. Text-only chat still works
with the same alias. Set `"stream": true` in the request for SSE output.

## Configuration reference

Lookup order: explicit `--config FILE`, `moeshift.json` in the current directory,
`$XDG_CONFIG_HOME/moeshift/config.json`
(or `~/.config/moeshift/config.json`). When none exists, an interactive launch opens the setup wizard.
Model file paths resolve relative to the configuration file.

Command-line settings apply to every configured model. The JSON configuration is the
single source of runtime tuning: shell variables starting with `LLAMA_`, `GGML_`,
`LES_` and `MB_` are not inherited by inference workers. The server runs on
localhost and handles one inference request at a time.

Set `"timeout": 1200` at the JSON root to allow up to 20 minutes of HTTP
read/write inactivity. `--timeout 1200` overrides this value. This is not a total
inference deadline. With `"stream": false` (the default), prompt processing and
generation must finish within the read timeout because the worker waits for the
complete result before responding. With `"stream": true`, the timeout applies
before the first SSE chunk (including prompt processing) and during later pauses
without data. A stream that keeps sending data can run longer than the timeout. Clients may have shorter timeouts
of their own. The separate model-loading deadline remains 600 seconds.

The SSD presets use a 12-slot decode window and prediction depth 3.
Positive protected slots require that combination with prefetch enabled.
The policy scores actual router demand with a 32-step half-life.

| Setting | Default and purpose |
|---|---|
| `host`, `port` | `127.0.0.1`, `8080`; localhost only |
| `timeout` | `600` seconds; HTTP read/write timeout for the public server, proxy and worker. Integer in `1..2147483`. Increase it for slow prompt processing or long non-streaming responses. |
| `args.model`, `args.moe-experts` | First GGUF shard (required); matching expert directory/manifest for SSD profiles |
| `args.mmproj` | Optional path to the matching GGUF vision projector for image input in chat |
| `args.spec-type` | Defaults to `none`. Only an explicit `draft-mtp` enables [MTP verification](../docs/les/qwen4-verification.md) on Qwen4 with an appended prediction block. This requires extra worker memory. |
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `65536` tokens; `1` checkpoint |
| `args.threads` | `8` CPU threads for Qwen4 and Inkling, `10` for Flash Next |
| `args.prefill-max-tokens` | `3072` tokens per prefill microbatch |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `256` for Qwen4, `512` for Flash Next and `128` for Inkling. Larger prefill banks use more RAM. All presets retain `0` shared slots during decode. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` KV quantization; the Qwen4Exp indexer stores keys only |
| `args.no-mmap` | `false` for Qwen4 to enable [selective weight mapping](#selective-weight-mapping) on Apple Silicon; `true` to disable mapping. |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer |
| `env.LLAMA_MOE_IO_THREADS` | `4` concurrent SSD reads for each layer's expert misses; the MiniCPM5 template uses `8`, which was about 3% faster in a repeated 32-token short-completion test on an M3 Pro. Results vary with prompt and storage state. Values from `1` to `64` are accepted. More threads may improve overlap, while fewer can reduce random-I/O contention; measure on the target Mac and prompt. |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `6` extra slots for Qwen4 and Inkling, `24` for Flash Next. [Packed Qwen4](../docs/les/protected-decode-cache.md#slot-ownership) also assigns four base slots to the protected tier when enabled. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Reserve `3` prefetch slots and read at most `2` experts. [Qwen4-35B-A3B](../docs/les/protected-decode-cache.md#slot-ownership) ranks eight candidates and skips cache hits. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; overlap prefill reads with computation |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected model configuration. Manual setup copies both example model configurations and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

Existing configurations are not updated automatically; set `"no-mmap": false` in an existing Qwen4 configuration to enable selective weight mapping.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.

## Selective weight mapping

With `"no-mmap": false` the worker maps the token embedding, output weights and
compatible Metal vision projector read-only from the GGUF files.
On Qwen4-35B-A3B, Metal can release the mapped projector until the first
image arrives. For streamed Qwen4-35B-A3B the mapping also includes other eligible CPU and Metal
weights of at least 256 KiB. The worker avoids copying those tensors into
private memory. macOS can reclaim clean file-backed pages and read them
again as needed. The expert slots and KV cache still use runtime buffers.
Set `"no-mmap": true` to disable selective mapping.
