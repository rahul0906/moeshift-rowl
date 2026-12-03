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
1 and the server accepts localhost addresses. Prompt lookup is configured per
model in JSON.

Set `"timeout": 1200` at the JSON root to allow up to 20 minutes of HTTP
read/write inactivity. `--timeout 1200` overrides this value. This is not a total
inference deadline. With `"stream": false` (the default), prompt processing and
generation must finish within the read timeout because the worker waits for the
complete result before responding. With `"stream": true`, the timeout applies
before the first SSE chunk (including prompt processing) and during later pauses
without data. A stream that keeps sending data can run longer than the timeout. Clients may have shorter timeouts
of their own. The separate model-loading deadline remains 600 seconds.

The SSD presets use a 12-slot decode window and prediction depth 3, but those
are defaults rather than a fixed combination. Positive protected slots require a
decode window of at least one slot (or `auto`), a prefetch depth of at least one
and `protected + decode window + prefetch depth <= moe-prefill-bank` (the engine
also caps it by expert count and 1024). The policy scores actual router demand;
`LLAMA_MOE_HALF_LIFE` sets its half-life in steps (default 32).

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
| `args.spec-type` | `none` (default) for serial decoding. `ngram-simple` enables experimental prompt lookup for an `inkling2_loop` model with a matching `moe-experts` pack. |
| `args.spec-draft-n-max` | Maximum proposals per verification pass (`1` by default when enabled, range `1`–`3`). The worker lowers it when the context, output budget, microbatch or expert cache has less room. |
| `env.LLAMA_MOE_DECODE_WINDOW` | `12` decode slots per layer |
| `env.LLAMA_MOE_PROTECTED_SLOTS` | `24` additional protected slots for Qwen and `6` for Inkling. Larger values use more RAM and can reduce SSD reads. Set to `0` to disable the protected tier. |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1`; enable predictive expert reads |
| `env.LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, `env.LLAMA_MOE_PREFETCH_READ` | Predict `3` experts, read `2` |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1`; overlap prefill reads with computation |
| `env.LLAMA_GPU_KEEPALIVE` | `1`; keep the GPU active while the worker exists; `0` disables it |
| `env.LLAMA_MOE_QUIET` | `1` suppress expert diagnostics; `0` enables them. |
| `env.LLAMA_MOE_IO_THREADS` | `4` parallel expert reads per layer wave. Sweep 1, 2, 4, 8 and 16 when the storage queue, not the drive, is the limit. |
| `env.LLAMA_MOE_F_NOCACHE` | `0`; `auto` bypasses the page cache in prefill and uses it in decode, `1` bypasses it always. Leave at `0` unless storage measurements show page-cache pressure. |
| `env.LLAMA_MOE_PREFETCH_UNIFIED` | `1` shares one LRU window between prefetch and demand; `0` partitions them and is only an A/B control. |
| `env.LLAMA_MOE_LAYER_WINDOWS` | Per-layer decode window widths, e.g. `0:200,1:96`; unlisted layers use `LLAMA_MOE_DECODE_WINDOW`. Generate it with [plan_expert_cache.py](../scripts/les/plan_expert_cache.py) from a `LLAMA_MOE_SWEEP` trace. |
| `env.LLAMA_MOE_SWEEP` | File path for a routing trace (`L<layer> E:... P:...` per decode step, `P<layer> E:...` per prefill) used by the planner. Diagnostic only; unset for normal runs. |
| `env.LLAMA_MOE_PREWARM` | File path for a static expert prewarm table, one layer per line. The server reads it before a prompt when the decode windows are cold. Generate it with the planner. |
| `env.LLAMA_MOE_SUMMARY` | `1` writes one `moe-summary:` stderr line per finished request with per-phase miss/byte/hit counts, prefetch counters, `pmgmt`, pread latency, achieved parallelism, cache bytes and peak footprint. `0` (default) disables it. |
| `env.LLAMA_MOE_HALF_LIFE` | `32` demand-score half-life in routing steps; valid range 1–1024. |
| `env.LLAMA_MOE_PARK_WINDOW` | `1` releases the decode windows' Metal wrappers and host pages after each response; `0` keeps them resident between turns. |

### Experimental Inkling prompt lookup

Add `"spec-type": "ngram-simple"` and `"spec-draft-n-max": 1` to the
`args` of a prepared Inkling profile to opt in. The worker copies a continuation
after a matching four-token sequence in the request's history and verifies the
proposals with the target model. Requests with stochastic sampling, grammar or
tool constraints, token logprobs, repetition penalties, or custom logit bias
use serial decoding. Greedy requests also use serial steps when the history
contains no suitable match. A close score
after a batched pass triggers serial replay and disables lookup for the rest
of that request. Multi-row Metal arithmetic can differ from single-row decode,
so greedy parity has been tested for specific models and prompts.

`cache_prompt` is not a parity control on Inkling. Its hybrid memory forces a
full prompt re-evaluation when a cache entry is loaded, and with
`ctx-checkpoints` enabled the cache-enabled prompt is split before the final
tokens. That split can change greedy output relative to a cold
`cache_prompt: false` request. Compare continuations only against a serial
request with the same cache and checkpoint settings; the verification harness
does this.

An Inkling row can demand eight different experts per layer visit. A verification
pass includes the previous emitted token, so one proposal can require 16 experts
per visit. A recent tier with at least 16 usable slots across all windows can
use the decode windows. A stock Inkling profile uses the shared prefill bank for
its verification passes. Wider windows increase memory use or take slots away
from the protected tier. The preset ships with serial decoding enabled. See the
[experiment plan](../docs/les/speculative-decoding-plan.md) for proposed profiles
and measurement criteria, and [theory and measurements](../docs/les/THEORY.md)
for the measured crossover. No performance profile is recommended yet: a
stability fallback can replay the committed prefix on longer code edits.

### Overrides

Use the argument names as CLI overrides (`--ctx-size`, `--threads`, etc.).
`--no-mmap true/false` overrides its JSON boolean. Cache overrides are
`--moe-decode-window` and `--moe-protected-slots`. Other environment entries are
set in the model configuration. Set the two `spec-*` entries in JSON. The settings above are the complete allowlist:
shell-level `LLAMA_*`, `GGML_*`, `LES_*` and `MB_*` variables are still filtered
out, so tuning stays in JSON. See [instrumentation](../docs/les/instrumentation.md)
for the diagnostic modes and the experiment procedure. Stop with Ctrl-C. The
worker, its readers and the GPU keepalive terminate with the server, including
after a forced server exit.

The installed template is `share/moeshift/moeshift.json`. Guided setup writes only the selected model configuration. Manual setup copies both example model configurations and prints the config location. File paths in the generated model configuration are absolute. Downloaded GGUFs and experts live under `~/.moeshift/models/<model-id>/`; local GGUFs stay in place.

An invalid user configuration can be reconfigured interactively. MoEShift reports the reason and saves the original next to the replacement. For unattended startup, supply an existing configuration or pass `--config FILE`.
