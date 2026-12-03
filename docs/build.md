# Build MoEShift from source

Requires Apple Silicon, Apple Command Line Tools and CMake. Python 3.10+ is
needed for expert preparation and the Python checks. Use the existing GGUF
package dependencies; see `gguf-py/pyproject.toml`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build --target moeshift -j 8
cmake --install build --component moeshift
```

This installs the executable, default configuration and expert preparation
sources. Homebrew installs the wizard's Python environment automatically.
For a source install, activate a Python environment with the GGUF dependencies
before the first run. Run `~/.local/bin/moeshift` to choose a model and start
the server. Future launches use the saved configuration directly.

For preparation from the source checkout:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install ./gguf-py
.venv/bin/python tools/moe/experts.py extract --model "$MODEL" --out-dir "$EXPERTS"
.venv/bin/python tools/moe/experts.py verify --model "$MODEL" --experts "$EXPERTS"
```

`MODEL` must name the first GGUF shard and `EXPERTS` a new output directory.
Keep the original shards alongside the generated files.

## Focused native checks

```sh
cmake --build build --target test-les-protected-cache test-les-active-ranges \
  test-metal-moe-phases test-indexer-keys test-kv-grow test-kv-state-compat \
  test-metal-hc-fusion test-ssd-rows -j 8
ctest --test-dir build -R '^(test-les-protected-cache|test-les-active-ranges|test-metal-moe-phases|test-indexer-keys|test-kv-grow|test-metal-hc-fusion|test-ssd-rows|test-kv-state-compat)$' --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tests/test-moeshift-router.py build/bin/moeshift
.venv/bin/python tests/test-moeshift-onboarding.py
.venv/bin/python tests/test-moeshift-inference.py build/bin
```

Real-model validation is separate from these focused checks. The parent-lifetime
check takes the executable and a model configuration:

```sh
python3 tests/test-moeshift-parent.py build/bin/moeshift "$HOME/.config/moeshift/config.json"
```

## Additional tools

See [supported models and tools](supported-architectures.md) to choose a tool
for your task. Build the additional executables with:

```sh
cmake --build build --target llama-cli llama-completion llama-mtmd-cli \
  llama-tts-server -j 8
```

For embedding and diffusion examples, configure with the existing
`-DLLAMA_BUILD_EXAMPLES=ON`, then build `llama-embedding` and `llama-diffusion`.
To check CPU-only builds on Apple Silicon, use a separate build directory with
`-DGGML_METAL=OFF`. SSD expert streaming continues to require Metal.

The onboarding and synthetic inference checks require the gguf-py Python dependencies. The
inference check creates temporary synthetic dense Llama, Qwen3 MoE and Mamba
GGUFs, checks chat/completions with CPU and requested GPU offload, and removes
the files when done. Pass a reference `llama-completion` executable as a second
argument to compare deterministic output against upstream. Synthetic checks
verify execution, not trained-model quality or performance.

### Inkling prompt lookup verification

To compare exact greedy token IDs, build a test executable with
`-DMOESHIFT_TEST_SPECULATIVE=ON`. Prepare and verify one Inkling GGUF expert
pack, then define two JSON profiles for the same model and pack. Set
`spec-type` to `ngram-simple` in the candidate profile. The harness checks
buffered and streamed HTTP responses and uses a compile-gated fixture to force
full acceptance, no proposals and rejection at each configured position.

```sh
cmake -S . -B build -DMOESHIFT_TEST_SPECULATIVE=ON
cmake --build build --target moeshift -j 8
python3 tests/test-moeshift-speculative.py build/bin/moeshift \
  "$SERIAL_PROFILE" "$LOOKUP_PROFILE" "$RESULT_DIR"
```

Use `--bank shared` or `--bank windows` to assert which bank was used. Set
`--width` if the window capacity limits proposals below the configured maximum.
The default correctness prompt is the repeated-checksum panel, whose greedy
margins stay clear of batched rounding. Pass `--prompt` for another workload; a
near-tie can legitimately fall back, and arbitrary prompts remain a
qualification question. After a cancelled stream the harness repeats a
cache-enabled request and compares it against a serial control with the same
cache and checkpoint settings, because incremental prompt splits do not
reproduce a cold `cache_prompt: false` run on Inkling.
Set `MOESHIFT_TEST_SPECULATIVE_LOGITS=1` with the test executable to compare
the two highest raw logits at the first eight output positions in the logs.
Values greater than one set the number of output positions to log.
`--pairs 6 --tokens 128 --prompt /path/to/workload.txt` measures
ordinary prompt lookup with interleaved serial controls. It records effective
profiles, server logs, wall time, per-chunk delivery times, footprint, disk
activity and paired speed ratios. For a speed comparison, use a serial control
whose expert-cache environment matches the candidate's slot budget; compare the
stock profile as a separate pair. Use the default
`-DMOESHIFT_TEST_SPECULATIVE=OFF` for release builds.

`tests/test-kv-state-compat.hex` contains one baseline M-RoPE cell (position 5,
spatial x=7/y=11, sequence 0) and F32 K/V rows. It was accepted and reproduced
byte-for-byte by upstream `96bbf61`; the regression test covers whole-context
and single-sequence restores and the existing Qwen4Exp extended layout.


## Application version and release checks

`moeshift --version` prints the application version from `moeshift-version.txt`.
This filename deliberately avoids shadowing the C++ `<version>` header on macOS.
Source archives use that version directly. Git checkouts whose HEAD is not exactly
`v<version>` or have tracked modifications append `-dev` and skip update checks.
Reconfigure CMake after changing tags or checkout state. Existing upstream build
numbers remain independent of the MoEShift application version.

For a release, update `moeshift-version.txt`, commit it with the release changes,
create the matching `v<version>` tag and build from that clean tagged checkout.
Verify `moeshift --version` before packaging. Mark alpha/beta GitHub Releases as
prereleases and official versions as full releases. Only published MoEShift Releases
are queried; inherited local Git tags are never used to choose an update.

The build example above disables HTTPS. To enable live release checks, configure
with `-DLLAMA_OPENSSL=ON` using the existing OpenSSL support (no new dependency is
introduced). Without HTTPS the server still starts and serves requests normally.

Release checks run in the public server's background task and can be disabled with
`"check-updates": false` at the JSON root (default: `true`, boolean only). Official
versions accept only newer official releases; betas accept newer betas and official
releases; alphas accept all three. Installing a more stable version narrows the channel.
Drafts and other prerelease suffixes are ignored. Notices on stderr link to the release;
Homebrew availability must be checked separately.

Attempts are cached for 24 hours in `$XDG_CACHE_HOME/moeshift/releases.json` or
`~/Library/Caches/moeshift/releases.json`. GitHub receives the public request and the
application version, but no model or configuration data. Network failures do not stop
the server. HTTP requests share a five-second budget; system DNS can take longer.

Focused notification checks:

```sh
cmake --build build --target test-moeshift-update
ctest --test-dir build -R '^test-moeshift-update$' --output-on-failure
```
