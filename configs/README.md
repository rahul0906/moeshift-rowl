# MoEShift configuration

The wizard uses the following SSD presets. The [standard template](moeshift.json)
contains the Qwen profiles. The [Inkling template](inkling-2-mini.json) is also
available as a standalone config.

| Model ID and alias | Prefill slots | Protected slots per layer or visit |
|---|---:|---:|
| `qwen-3.8-flash-next-rco-gsq-iq3-xxs` | 512 | 24 |
| `inkling-2-mini` | 128 | 6 |
| `qwen-3.6-35b-a3b-q6-xl` | 256 | 24 |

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
requires `qwen4exp`, `qwen35moe` or `inkling2_loop` and a matching manifest. Invalid experts cause
an error; the server never silently switches to ordinary loading.
Qwen models may also use ordinary loading by omitting the expert settings.
A full Qwen model may require substantially more memory than its SSD model configuration.

See [architectures and verification status](../docs/supported-architectures.md).
The wizard prepares experts for the three presets. Use the manual setup steps
below to configure a model outside the wizard.

## Manual setup

1. Download the GGUF for your model, keeping all shards together. If you
   already prepared experts for that exact GGUF, skip to step 3.

   | Tested model | GGUF downloads |
   |---|---|
   | ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF · IQ3_XXS | [Shard 1](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf?download=true) and [shard 2](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf?download=true) |
   | unsloth/Qwen3.6-35B-A3B-GGUF · UD-Q6_K_XL | [Single GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf?download=true) |

2. Prepare and verify the experts. For a Homebrew install, the example below
   assumes the Qwen3.6 GGUF is in Downloads. Adjust `MODEL` for your file
   (use the first shard for a split model) and choose a new or empty `EXPERTS`
   directory. Keep both the GGUF and the prepared files.

   ```sh
   MODEL="$HOME/Downloads/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
   EXPERTS="$HOME/.moeshift/models/qwen-3.6-35b-a3b-q6-xl/experts"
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

## Configuration reference

Lookup order: explicit `--config FILE`, `moeshift.json` in the current directory,
`$XDG_CONFIG_HOME/moeshift/config.json`
(or `~/.config/moeshift/config.json`). When none exists, an interactive launch opens the setup wizard.
Model file paths resolve relative to the configuration file.

Command-line settings apply to every configured model. The JSON configuration is the
single source of runtime tuning: shell variables starting with `LLAMA_`, `GGML_`,
`LES_` and `MB_` are not inherited by inference workers. Parallelism is fixed to
1; external hosts are rejected. Draft-model speculation is opt-in and currently
limited to DFlash2 with the Inkling SSD profile.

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
| `args.alias` | Model ID; must equal its key under `models` |
| `args.ctx-size`, `args.ctx-checkpoints` | `65536` tokens; `1` checkpoint |
| `args.threads` | `10` CPU threads for Qwen and `8` for Inkling |
| `args.prefill-max-tokens` | `3072` tokens per prefill microbatch |
| `args.moe-prefill-bank`, `args.moe-decode-bank` | `512` for Flash Next, `256` for Qwen3.6 and `128` for Inkling. Larger prefill banks use more RAM. All presets retain `0` shared slots during decode. |
| `args.n-gpu-layers`, `args.flash-attn` | `99`, `on`; expert execution requires Metal |
| `args.cache-type-k`, `args.cache-type-v` | `q8_0` KV quantization; the Qwen4Exp indexer stores keys only |
| `args.no-mmap` | `true` for explicit reads of model weights |
| `args.spec-type`, `args.spec-draft-model` | Omit to use target-only decoding. For Inkling DFlash2, set `spec-type` to `draft-dflash2` and `spec-draft-model` to the local draft GGUF. The draft path resolves relative to this configuration file. |
| `args.spec-draft-n-max`, `args.spec-draft-n-min` | Maximum and minimum draft tokens; defaults are `3` and `0`. `n-max` must be positive and `n-min` cannot exceed it. |
| `args.spec-draft-ngl`, `args.spec-draft-type-k`, `args.spec-draft-type-v` | Optional draft GPU layer placement (`all`, `auto`, or a layer count) and draft KV cache formats. These settings affect the draft model only. |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `24` additional protected slots for Qwen and `6` for Inkling. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Predict `3` experts, read `2` |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; overlap prefill reads with computation |
| `env.LLAMA_MOE_IO_THREADS` | `4`; parallel expert reads per I/O wave. Values are integers in `1..64`. Raise it when storage can serve more concurrent reads; lower it to reduce contention. |
| `env.LLAMA_MOE_SCHEDULER_POLICY` | `balanced`; `demand-first` stops lookahead prefetch reads while a demand read is active. Use it for cold-storage sweeps or when demand latency dominates. |
| `env.LLAMA_MOE_F_NOCACHE` | `0`; when `1`, expert reads bypass the macOS page cache (`auto` bypasses only during prefill). Diagnostic for cold-storage measurements; it does not change the model bytes. |
| `env.LLAMA_MOE_REL_POS_DENSE` | `0`; when `1`, build the dense `[n_kv, n_tokens]` relative-position matrix instead of the compact single-stream path. Diagnostic/fallback comparison only. |
| `env.LLAMA_KV_GROW`, `env.LLAMA_KV_GROW_STEP` | SSD profiles enable `LLAMA_KV_GROW=1` by default; set it to `0` for eager allocation. `LLAMA_KV_GROW_STEP` takes a minimum increment in cells; capacity grows by at least that much and is rounded to the cache padding. Without a step, capacity doubles. A smaller step lowers the transient growth peak at the cost of more copies. |
| `env.LLAMA_MOE_SUMMARY` | `0`; when `1`, print one `moeshift: request-summary` line per finished request with expert reads, prefetch use and wait, KV growth and peak graph scratch. |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Stop with Ctrl-C. The worker, its readers and the GPU
keepalive terminate with the server, including after a forced server exit.

### Optional Inkling DFlash2 draft

DFlash2 is available only for an Inkling target with SSD experts. Add these
entries to the Inkling model's `args` object to opt in; leave
them out for target-only inference. Keep the target model, expert directory,
context, cache, and other settings the same when comparing modes.

```json
"spec-type": "draft-dflash2",
"spec-draft-model": "/path/to/inkling-dflash2-draft.gguf",
"spec-draft-n-max": 7,
"spec-draft-n-min": 0,
"spec-draft-ngl": "all",
"spec-draft-type-k": "q8_0",
"spec-draft-type-v": "q8_0"
```

The draft GGUF is an additional local model file and is not downloaded by the
server. Use a draft prepared for Inkling 2 Mini and retain its license. MoEShift
checks the target GGUF architecture at worker startup and rejects DFlash2 when
the Inkling expert profile or the type/model pair is incomplete. Draft acceptance and resource use depend on the model files and
machine; measure them locally before drawing conclusions.

On an 18 GB M3 Pro, the DFlash2 selector may require setting
`args.prefill-max-tokens` to `256`; `3072` caused a Metal out-of-memory failure
in the measured setup. Keep the same prefill limit for target-only and DFlash2
arms in a paired comparison so the prefill workload is controlled.

To convert the official HF draft snapshot locally, see the
[DFlash2 conversion guide](../docs/les/dflash2-conversion.md). Its matching
target GGUF is used only as a tokenizer and loop-metadata donor.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected model configuration. Manual setup copies both example model configurations and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.
