# Community benchmarks

Run the same LLM requests on your Mac and share the results through the
[Benchmark result issue form](https://github.com/davide-troiani/moeshift/issues/new?template=benchmark_result.yml).
Keep your normal working conditions: other apps, battery operation, Low Power
Mode and different Mac models are all useful contexts. Describe them manually
in the issue; the runner collects no system or personal information.

## Run the benchmark

Requires Python 3 (standard library only), an installed or built MoEShift, and a
working model configuration. Download or clone this repository and open Terminal
in its root folder. Set the `model` field in both `short.json` and `long.json` to your configured
model ID. Compare results for the same model and quantization; the historical
Flash Next/Strata comparison in the main README uses a separate 256-output-token run. The configured context must accommodate the long prompt plus
512 output tokens; `args.ctx-size` of at least `8192` is recommended.

Stop any running MoEShift instance and disconnect other inference clients, then:

```sh
python3 benchmarks/run.py
```

For a source build or a specific configuration:

```sh
python3 benchmarks/run.py --binary ./build/bin/moeshift --config /path/to/config.json
```

The runner uses normal MoEShift configuration discovery unless `--config` is
provided. It uses localhost port 8080, overriding the configured port; choose
another with `--port 8081`. Runtime tuning remains in your JSON configuration.
The runner refuses an occupied port and only stops processes it started.
Server output stays in Terminal and is not included in the report.

For each prompt, it starts a fresh server, waits for `/health`, runs one warmup
and three measured requests sequentially, then stops the server and worker.
The router loads the model lazily: the first warmup includes loading in its
wall time. Warmups are saved separately and excluded from all medians.
The runner allows 60 seconds for router startup and up to 600 seconds per HTTP
request. Failures or Ctrl-C stop the owned processes without creating a report.

Results are saved to `benchmarks/benchmark-results.json`. Existing reports are
never overwritten; use `--output benchmarks/benchmark-results-2.json` for another
session. No upload occurs automatically. Review the JSON, then attach it to an
issue. Generated reports in this folder are ignored by Git.

## Fixed requests and measurements

Both curl examples and the runner read the exact same saved payloads:

| Payload | Prompt content | Output limit |
|---|---|---|
| [short.json](short.json) | About 50–60 tokens; everyday local inference | 512 tokens |
| [long.json](long.json) | About 6,000 tokens; synthetic workload observations | 512 tokens |

A local check with the repository's `models/ggml-vocab-qwen35.gguf` vocabulary
counts 60 and 5,994 content tokens respectively, excluding chat-template tokens.
This is a vocabulary reference, not a verification with the full Qwen 3.8 model.
The server's `usage.prompt_tokens` records the actual templated input count;
counts can differ with another tokenizer or chat template.

Requests fix `temperature: 0`, `seed: 42`, `stream: false`,
`cache_prompt: false`, `max_tokens: 512` and
`chat_template_kwargs.enable_thinking: false`. Do not edit the prompts or
sampling settings for comparable reports. Each report includes the protocol
identifier and SHA-256 of each payload. Include the repository revision manually
in the issue so the runner version is also traceable.

512 is a maximum: a reply can end earlier. Every run preserves actual input and
output token counts and its finish reason. Compare runs with similar output
lengths. Fixed sampling does not guarantee identical output across different
runtime versions or hardware.

The report contains only allowlisted benchmark fields:

- `timings.prompt_ms` and `prompt_per_second`: server prompt-processing metrics.
- `timings.predicted_ms` and `predicted_per_second`: server generation metrics.
- `inference_ms`: sum of server prompt and generation times, excluding startup.
- `wall_ms`: client elapsed time for the complete HTTP request.
- `usage`, `finish_reason` and `timings.cache_n`: actual token counts, termination
  and prompt-cache use. Cached prompts, missing metrics and failed requests are
  rejected rather than summarized as valid results.
- Individual warmup and measured results, plus medians of the three measured
  runs. Speed medians are calculated from individual reported speeds.

No hardware, power state, swap, process list, configuration, file paths, raw
responses or generated text are collected in the report. Describe hardware,
software versions, model source, configuration changes and external conditions
manually in the issue. Swap is system-wide; if you choose to report it, distinguish
before/after readings from memory attributable to MoEShift.

Prompt caching is disabled, but expert caches and macOS file caches remain active.
These are warm-run measurements under your stated conditions, not cold-storage
benchmarks. Other applications can stay open; avoid other requests to MoEShift
while measuring so queue time does not distort the results. This protocol differs
from the historical 256-output-token comparison in the main README.

## Manual curl alternative

With MoEShift already running on port 8080, each script makes one request:

```sh
sh benchmarks/short.sh > /tmp/moeshift-short.json
sh benchmarks/long.sh > /tmp/moeshift-long.json
```

For the same procedure, restart MoEShift before each prompt, run that prompt once
as warmup, then three more times, saving each response separately. Exclude the
warmup when calculating medians. Adapt the URL in the scripts if your port differs.
Curl responses include generated text and server metadata; review them before
sharing. The Python report is the simpler attachment for the issue form.

## Runner checks

No model is required for the fake-server integration tests:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-benchmarks.py
```

## Local experiment suites (opt-in)

The runner also contains a reusable local experiment harness for the measurement
plan in [docs/inkling-2-mini-performance-plan.md](../docs/inkling-2-mini-performance-plan.md).
It is separate from the community protocol: using no new flags keeps the
commands and `moeshift-community-v1` report above unchanged. Local reports use their own
protocol (`moeshift-experiment-v1`) and may contain absolute paths, effective
configuration and machine state. Keep them local and do not attach them to the
public benchmark issue; use the community report for sharing.

### Commands

```sh
# Fake-server-compatible protocol checks; --config is enough without a profile.
python3 benchmarks/run.py --suite smoke --binary ./build/bin/moeshift \
    --config ./configs/inkling-2-mini.json --output-dir benchmarks/experiments

# Screening and finalist performance runs.
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile inkling-profile.json --output-dir benchmarks/experiments --repetitions 3
python3 benchmarks/run.py --suite performance --binary ./build/bin/moeshift \
    --profile inkling-profile.json --output-dir benchmarks/experiments --finalists

# Context ladder, KV growth boundary and over-limit cleanup.
python3 benchmarks/run.py --suite context --binary ./build/bin/moeshift \
    --profile inkling-profile.json --output-dir benchmarks/experiments

# Incremental coding-agent turns with cached and fresh continuations.
python3 benchmarks/run.py --suite conversation --binary ./build/bin/moeshift \
    --profile inkling-profile.json --output-dir benchmarks/experiments

# Compare two saved reports; no server or model is started.
python3 benchmarks/run.py --compare first.json second.json --output-dir benchmarks/experiments

# Retry only the cases that did not pass in the newest matching report.
python3 benchmarks/run.py --suite context --profile inkling-profile.json \
    --output-dir benchmarks/experiments --resume
```

`--output-dir` is required for a suite. A report is never overwritten: each run
chooses a new `experiment-<suite>-<alias>-<timestamp>.json`, with a numeric
suffix if needed. `--resume` is the explicit exception: it updates the newest
report with the same suite, profile hash, base configuration hash and alias, and
repeats only cases whose previous outcome was not `pass`. A conversation
variant that is incomplete is replayed from its first turn because prompt-cache
state cannot be resumed without the earlier requests.

The harness owns only the processes it starts. It refuses an occupied port,
starts the server with a temporary copy of the MoEShift JSON configuration, and
stops that process group on success, failure, SIGINT or SIGTERM. Runtime tuning
stays in MoEShift JSON. The profile supplies workloads and optional per-case
variants; the harness copies the selected model configuration, resolves model,
expert, and draft-model paths to absolute paths, changes only the case variant, and removes the
temporary directory. Supported variants are `args.ctx-size`,
`args.ctx-checkpoints`, `args.prefill-max-tokens`, `args.threads`,
`args.cache-type-k`, `args.cache-type-v`, DFlash2 draft arguments, and the expert environment keys
`LLAMA_MOE_PROTECTED_SLOTS`, `LLAMA_GPU_KEEPALIVE`, `LLAMA_MOE_IO_THREADS`,
`LLAMA_MOE_PREFETCH_READ`, `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`,
`LLAMA_MOE_LOOKAHEAD_PREFETCH`, `LLAMA_MOE_PREFILL_PIPELINE`,
`LLAMA_MOE_REL_POS_DENSE`, `LLAMA_MOE_SCHEDULER_POLICY`, `LLAMA_MOE_F_NOCACHE`,
`LLAMA_KV_GROW` and `LLAMA_KV_GROW_STEP`. For SSD expert
profiles the harness also adds `LLAMA_MOE_SUMMARY=1` to the temporary
configuration so every request produces one per-request diagnostics line.

### Model profile format

Profiles are JSON and are separate from the MoEShift configuration. Relative
paths resolve from the profile file; model and expert paths normally live in the
base MoEShift JSON and may be relative to that file. Keep absolute GGUF paths in
the MoEShift JSON as usual.

```json
{
  "schema_version": 1,
  "model": {
    "alias": "inkling-2-mini",
    "config": "/absolute/path/to/configs/inkling-2-mini.json",
    "gguf": "/absolute/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf",
    "gguf_hash": "sampled"
  },
  "fixtures": {
    "code": {"path": "/absolute/path/to/code-or-log.txt"},
    "prose": {"path": "/absolute/path/to/prose.txt"},
    "code_exact": {
      "path": "/absolute/path/to/code-or-log.txt",
      "tokens_path": "/absolute/path/to/code-8192.tokens.json"
    }
  },
  "timeouts": {"startup": 60, "request": 1800, "cleanup": 10},
  "limits": {"max_swap_growth_bytes": 1073741824},
  "workloads": {
    "smoke": {"prompt": "Reply with the single word READY.", "max_tokens": 16},
    "performance": {
      "fixtures": ["code", "prose"],
      "occupancies": ["short", 8192, 32768, "near_limit"],
      "screen_tokens": 128,
      "finalist_tokens": 512,
      "repetitions": 3
    },
    "context": {
      "rungs": [65536, 98304, 131072, 196608, 262144],
      "max_context": 262144,
      "output_tokens": 64,
      "headroom_tokens": 512,
      "fixture": "prose",
      "retrieval_rungs": [65536]
    },
    "conversation": {
      "turns": ["Add cancellation cleanup.", "Add a timeout path."],
      "max_tokens": 64,
      "checkpoints": [1, 0]
    }
  }
}
```

`model.gguf` is optional; when omitted the harness uses the selected model's
`args.model`. If present it must resolve to the same file, and is used for the
snapshot identity. `gguf_hash` is `sampled` by default (SHA-256 over the file size,
first MiB and last MiB) and may be `full`. The expert manifest is identified
from `args.moe-experts` unless `model.experts` overrides it.

A fixture has a `path` (UTF-8 text), a `tokens` array, or a `tokens_path` file
containing a JSON array of token IDs. Token IDs are specific to the selected
GGUF vocabulary; there is no tokenizer implementation and no dependency.
The router exposes `/tokenize` for the loaded model so an array can be produced
once with the same vocabulary:

```sh
curl -s http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","content":"your fixture text"}' > fixture.tokens.json
```

The response's `tokens` array can be stored in the profile (`tokens_path`) or
trimmed to the exact occupancy for an exact-length case. The harness still
validates the processed count the server reports.
`expected_tokens` may assert the saved array length. When a stable exact
occupancy matters, use the token array: the harness sends it to
`/v1/completions` and requires the reported `prompt_n` to match. Otherwise it
builds deterministic text from the fixture and records the actual processed
count, which can vary with the model's tokenizer. Built-in `code` and `prose`
fixtures exist for profiles that do not supply fixture files; their identities
are recorded as `builtin`.

Workload fields are optional and have defaults:

- `smoke`: `prompt`, `max_tokens`, `recovery_timeout`, optional `variant`.
- `performance`: `fixtures`, `occupancies` (`short`, a token count, or
  `near_limit`), `short_tokens`, `screen_tokens`, `finalist_tokens`,
  `repetitions`, `near_limit_margin`, `chars_per_token`, optional `variant`, or
  an explicit `cases` array with `fixture`, `occupancy`, `requested_tokens`,
  `stream`, `cache_prompt` and `variant`.
- `context`: `rungs`, `max_context`, `output_tokens`, `headroom_tokens`,
  `fixture`, `retrieval`, `retrieval_rungs`, `retrieval_values`,
  `retrieval_max_tokens`, `growth_occupancy`, `over_limit`,
  `prompt_tolerance`, `chars_per_token`, optional `variant`. The default
  `max_context` is the base configuration's `ctx-size`; raise it explicitly to
  test deeper rungs.
- `conversation`: `system`, `prefix`, `turns`, `max_tokens`, `checkpoints`,
  optional `variant`.

The performance suite measures short, 8 Ki, 32 Ki and near-limit occupancy with
128 generated tokens by default, or the finalist length (512) with
`--finalists`. Throughput cases set `cache_prompt: false` and require
`cache_n == 0`. A fresh worker is started per case; its startup is recorded
separately and excluded from the measured repetitions.

The context suite validates 64 Ki first, then each configured rung. It checks
the actual processed prompt count against exact token fixtures (or a tolerance
for text), the requested output length, a clean finish and retrieval of three
known values near the beginning, middle and end. A KV growth case records
growth events parsed from worker stderr, and an over-limit request must fail
with an HTTP error and be followed by a successful normal request. Deeper rungs
are marked skipped after a failed rung.

The conversation suite uses `/v1/chat/completions` with `temperature: 0`,
`seed: 42` and `chat_template_kwargs.enable_thinking: false`. Turns append user
messages to a shared system/prefix conversation so the previous prompt remains
a prefix. Each checkpoint variant runs cached continuations and a fresh
evaluation of the final conversation. A cached turn whose `cache_n` is zero is
annotated: hybrid or recurrent memory can force full re-processing, in which
case the cached and fresh turns are equal-cost controls rather than a cache
comparison.

### Report fields

The local report is `moeshift-experiment-v1`, `schema_version` 1, and contains:

- `model`: alias, profile and base-config paths and hashes, GGUF snapshot
  identity (per shard), expert manifest identity, fixture identities and the
  base effective configuration.
- `environment`: git revision and dirty state, build flags found in a nearby
  `CMakeCache.txt`, binary identity, macOS version, CPU machine, Python version,
  power source and Low Power Mode, free disk space, memory and swap state.
- Per case: workload, configuration variant and hash, outcome, reasons, notes,
  server startup and worker startup, measured repetitions, median timings,
  prefill/decode tok/s, time to first content token, inter-token latency,
  end-to-end time, actual input/cached/generated counts, peak worker physical
  footprint from macOS `footprint` where available (with `ps -o rss` as a
  labelled fallback), memory pressure and swap change,
  KV growth events, actual expert file reads (demand, lookahead and prewarm),
  demand-phase reads, lookahead reads, loop-cache copy bytes, expert bytes per
  generated token (decode demand plus lookahead), cache hits/misses, exposed
  lookahead/prefetch wait, peak graph
  scratch, and the effective settings. Demand-read wait is not separately exposed
  by the runtime.
- Draft-enabled responses also report the server's `draft_n` and
  `draft_n_accepted` counters and their ratio. These are null for target-only
  runs or when the server does not return the counters. The runner does not
  infer acceptance from generated text.
- Outcomes: `pass`, `unsupported` (including every skipped case),
  `timeout`, `memory_pressure`, `truncation`, `correctness_mismatch`,
  `interrupted`, or `failed`. Partial reports are written after every case and
  on interruption/failure, so `--resume` can continue a ladder.

Actual expert file reads are not physical SSD traffic. Loop-cache copies are
reported separately and never counted as file reads. The report leaves physical
traffic null unless it can be attributed; the worker diagnostics do not expose
it.

### Comparing two reports

`--compare A B` loads both reports, matches cases by model alias, workload,
occupied depth and cache/checkpoint conditions, and prints absolute and percent
deltas for speed, latency and footprint. Cases sharing a workload but differing
by name or tuning variant stay distinct. It identifies cases only in one report,
failed cases, skipped cases and cases that cannot be compared (for example after
a model alias change). Incomparable cases do not change the exit status; only a
missing or invalid report does. Adding `--output-dir` also writes a
`comparison-<timestamp>.json` file without overwriting an existing one.

To compare Inkling target-only decoding with DFlash2, make two copies of the
same MoEShift JSON config. Keep target GGUF, experts, context, target GPU/cache
settings, and all environment values identical; in the second copy add only the
Inkling DFlash2 `spec-*` arguments described in the configuration guide. Point
otherwise identical benchmark profile files at each config, and use the same
workload/profile content and runner options for both runs. Run the same suite
with `--suite performance` (and optionally `--finalists`) and compare the two
reports with `--compare`. Cases match by model alias and workload. Review prompt
and output token counts, acceptance rate, decode throughput, wall time, peak
worker memory, swap, and expert I/O side by side. Memory and I/O values remain
null where the platform or runtime cannot attribute them. No benchmark result
is implied by this workflow.

The fake-server checks for both the community runner and the local suites need
no model:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-benchmarks.py
```
