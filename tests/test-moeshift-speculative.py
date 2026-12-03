#!/usr/bin/env python3
"""Compare serial and speculative SSD decoding through the public HTTP server."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import ctypes
import http.client
import json
import os
from pathlib import Path
import plistlib
import random
import re
import socket
import statistics
import subprocess
import time


# The repeated sentence gives prompt lookup a match and keeps the greedy
# continuation clear of near-ties that can flip under batched arithmetic.
DEFAULT_PROMPT = (
    "The checksum is the sum of the date and the name.\n"
    "The checksum is the sum of the date and the name.\n"
    "The checksum is"
)
DRAFT_LOG = re.compile(r"\[spec\] draft=(\d+) acc=(\d+) rows=(\d+) bank=(shared|windows)")
TRACE_ENV = "MOESHIFT_TEST_SPECULATIVE_TRACE"
FAIL_MAP_ENV = "MOESHIFT_TEST_SPECULATIVE_FAIL_MAP_ROUND"
FAIL_DEMAND_ENV = "MOESHIFT_TEST_SPECULATIVE_FAIL_DEMAND"
MAX_FOOTPRINT = 11 * 1024**3


def block_read_bytes():
    try:
        drivers = plistlib.loads(subprocess.check_output(
            ["ioreg", "-r", "-a", "-c", "IOBlockStorageDriver"],
            stderr=subprocess.DEVNULL))
    except (OSError, subprocess.CalledProcessError):
        # ioreg may be blocked in a restricted shell. iostat still reports the
        # boot disk's cumulative megabytes, which is enough for interval deltas.
        output = subprocess.check_output(["iostat", "-Id", "disk0"], text=True)
        return int(float(output.split()[-1]) * 1_000_000)
    return sum(driver.get("Statistics", {}).get("Bytes (Read)", 0) for driver in drivers)


def load_profile(path):
    data = json.loads(path.read_text())
    if len(data["models"]) != 1:
        raise ValueError(f"{path} must describe exactly one model")
    alias, profile = next(iter(data["models"].items()))
    args = profile["args"]
    for key in ("model", "moe-experts"):
        args[key] = str((path.parent / args[key]).resolve())
    data["check-updates"] = False
    profile.setdefault("env", {}).update(LLAMA_MOE_SUMMARY=1, LLAMA_MOE_QUIET=1)
    return alias, data


@contextmanager
def server(binary, profile, out, label, fixture=None, *, fail_demand=False):
    config = deepcopy(profile)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config.update(host="127.0.0.1", port=port)
    config_path = out / f"{label}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    env = os.environ.copy()
    env.pop(TRACE_ENV, None)
    env.pop(FAIL_MAP_ENV, None)
    env.pop(FAIL_DEMAND_ENV, None)
    if fixture is not None:
        fixture_path = out / f"{label}.trace.json"
        fixture_path.write_text(json.dumps(fixture) + "\n")
        env[TRACE_ENV] = str(fixture_path)
        if fixture.get("fail_map_round"):
            env[FAIL_MAP_ENV] = str(fixture["fail_map_round"])
    if fail_demand:
        env[FAIL_DEMAND_ENV] = "1"
    log_path = out / f"{label}.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen([binary, "--config", config_path], env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 20
            while True:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                try:
                    conn.request("GET", "/health")
                    response = conn.getresponse()
                    if response.status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Server did not start. See {log_path}")
                time.sleep(0.05)
            yield port, log_path, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def complete(port, alias, prompt, limit, *, chat=False, stream=False, abort_after=None,
             measure_storage=False, **overrides):
    body = {"model": alias, "temperature": 0, "seed": 17, "max_tokens": limit,
            "cache_prompt": False, "return_tokens": True, "stream": stream}
    if chat:
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    if stream:
        body["stream_options"] = {"include_usage": True}
    body.update(overrides)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=650)
    started = time.monotonic()
    path = "/v1/chat/completions" if chat else "/v1/completions"
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {response.read().decode()}")
        events = []
        chunk_times = []
        first_output_read_bytes = None
        if stream:
            while line := response.readline():
                if line.rstrip() == b"data: [DONE]":
                    break
                if line.startswith(b"data: "):
                    events.append(json.loads(line[6:]))
                    chunk_times.append(time.monotonic() - started)
                    if measure_storage and first_output_read_bytes is None:
                        first_output_read_bytes = block_read_bytes()
                    if abort_after and len(events) == abort_after:
                        return None
            else:
                raise RuntimeError(f"{path} ended without [DONE]")
        else:
            events.append(json.load(response))
    finally:
        conn.close()

    text = []
    reasoning = []
    finish = None
    tokens = []
    usage = {}
    timings = {}
    has_logprobs = False
    for event in events:
        if "error" in event:
            raise RuntimeError(event["error"])
        tokens.extend(event.get("__verbose", {}).get("tokens", []))
        timings.update(event.get("timings", {}))
        usage.update(event.get("usage") or {})
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            has_logprobs |= bool(choice.get("logprobs"))
            fields = (choice.get("delta" if stream else "message", {}) if chat
                      else {"content": choice.get("text")})
            text.append(fields.get("content") or "")
            reasoning.append(fields.get("reasoning_content") or "")
    return {"text": "".join(text), "reasoning": "".join(reasoning), "finish": finish,
            "tokens": tokens, "usage": usage, "timings": timings, "chunk_seconds": chunk_times,
            "wall_seconds": time.monotonic() - started, "has_logprobs": has_logprobs,
            "first_output_read_bytes": first_output_read_bytes}


def compare(expected, actual, label, *, ids=True):
    fields = ["text", "reasoning", "finish"]
    if ids:
        fields.append("tokens")
        if not expected["tokens"] or not actual["tokens"]:
            raise RuntimeError("Exact token IDs require a build with MOESHIFT_TEST_SPECULATIVE=ON")
    for field in fields:
        if expected[field] != actual[field]:
            raise AssertionError(f"{label}: different {field}\nserial={expected[field]!r}\ncandidate={actual[field]!r}")
    if expected["usage"].get("completion_tokens") != actual["usage"].get("completion_tokens"):
        raise AssertionError(f"{label}: completion token counts differ")


def expect_http_error_without_output(port, alias, prompt, limit):
    body = {"model": alias, "temperature": 0, "seed": 17, "max_tokens": limit,
            "cache_prompt": False, "return_tokens": True, "stream": False, "prompt": prompt}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=650)
    try:
        conn.request("POST", "/v1/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        status = response.status
        payload = response.read().decode(errors="replace")
    finally:
        conn.close()
    try:
        result = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"demand failure returned non-JSON response: {status} {payload!r}") from exc
    has_error = status >= 400 or bool(result.get("error"))
    if not has_error:
        raise AssertionError(f"demand failure did not report HTTP/API error: {status} {payload!r}")
    choices = result.get("choices", [])
    if any((choice.get("text") or "") for choice in choices):
        raise AssertionError(f"demand failure emitted completion text: {payload!r}")
    if result.get("__verbose", {}).get("tokens"):
        raise AssertionError(f"demand failure emitted completion token IDs: {payload!r}")
    return {"status": status, "error": result.get("error") or payload}


def smoke(binary, alias, serial, candidate, out, prompt, limit, width, bank):
    report = {}
    serial_cases = {
        "one_token": (1, {}),
        "logprobs": (limit, {"logprobs": 2}),
        "grammar": (limit, {"grammar": 'root ::= "hello world"'}),
        "stochastic": (limit, {"temperature": 0.7}),
        "repeat_penalty": (limit, {"repeat_penalty": 1.1}),
        "non_eos_logit_bias": (limit, {"logit_bias": {"0": 0.25}}),
        "tool": (limit, {
            "chat": True,
            "tools": [{"type": "function", "function": {"name": "record_check", "parameters": {"type": "object"}}}],
            "tool_choice": "auto",
        }),
    }
    with server(binary, serial, out, "serial") as (port, _, _):
        for chat in (False, True):
            name = "chat" if chat else "completion"
            report[name] = complete(port, alias, prompt, limit, chat=chat)
        for name, (count, kwargs) in serial_cases.items():
            report[name] = complete(port, alias, prompt, count, **kwargs)
        report["recovery-16"] = complete(port, alias, prompt, 16)
        stop = complete(port, alias, prompt, 2)["text"]
        if stop and stop != report["one_token"]["text"]:
            report["stop"] = complete(port, alias, prompt, limit, stop=[stop])
    # Mirror the candidate's post-cancel sequence without speculation. An Inkling
    # profile with context checkpoints splits the prompt during cache-enabled
    # prefill, so a cache_prompt=True continuation must be compared against a
    # serial request with the same settings, not against the cold completion.
    with server(binary, serial, out, "serial-cache") as (port, _, _):
        compare(report["completion"], complete(port, alias, prompt, limit), "serial cache cold")
        complete(port, alias, prompt, limit, stream=True, abort_after=2)
        report["cache-follow"] = complete(port, alias, prompt, limit, cache_prompt=True)
        report["cache-follow-2"] = complete(port, alias, prompt, limit, cache_prompt=True)
    with server(binary, candidate, out, "lookup") as (port, _, _):
        for chat in (False, True):
            expected = report["chat" if chat else "completion"]
            for stream in (False, True):
                actual = complete(port, alias, prompt, limit, chat=chat, stream=stream)
                label = f"lookup chat={chat} stream={stream}"
                compare(expected, actual, label, ids=not stream or bool(actual["tokens"]))
                report[label] = actual
        for name, (count, kwargs) in serial_cases.items():
            result = complete(port, alias, prompt, count, **kwargs)
            compare(report[name], result, name)
            assert result["timings"].get("draft_n", 0) == 0, name
            if name == "logprobs":
                assert result["has_logprobs"], name

    expected = report["completion"]
    if len(expected["tokens"]) < width + 2:
        raise ValueError("Correctness prompt must generate enough serial IDs to fill a verification block")
    fixtures = [("perfect", {"tokens": expected["tokens"]}), ("empty", {"tokens": []})]
    fixtures.extend((f"reject-{i}", {"tokens": expected["tokens"], "reject_index": i}) for i in range(width))
    fixtures.append(("verification-failure", {"tokens": expected["tokens"], "fail_after_verify": 2}))
    for label, fixture in fixtures:
        with server(binary, candidate, out, label, fixture) as (port, log_path, _):
            actual = complete(port, alias, prompt, limit)
            compare(expected, actual, label)
            report[label] = actual
            if label == "perfect":
                if "stop" in report:
                    compare(report["stop"], complete(port, alias, prompt, limit, stop=[stop]), "stop")
                complete(port, alias, prompt, limit, stream=True, abort_after=2)
                compare(report["cache-follow"],
                        complete(port, alias, prompt, limit, cache_prompt=True), "next request")
                compare(report["cache-follow-2"],
                        complete(port, alias, prompt, limit, cache_prompt=True), "next request repeated")
        rounds = [(int(draft), int(accepted), int(rows), used_bank)
                  for draft, accepted, rows, used_bank in DRAFT_LOG.findall(log_path.read_text(errors="replace"))]
        report[label]["verification_rounds"] = rounds
        if label == "empty":
            assert not rounds, rounds
        else:
            assert rounds, f"{label} did not call the verifier"
            draft, accepted, rows, used_bank = rounds[0]
            assert draft == width and rows == draft + 1, (label, rounds)
            assert accepted == fixture.get("reject_index", width), (label, rounds)
            assert bank is None or used_bank == bank, (label, rounds)
        if label == "verification-failure":
            log = log_path.read_text(errors="replace")
            assert len(rounds) == 1 and rounds[0][1] == width, rounds
            assert "test fixture forced speculative verification failure at round 2" in log
            assert "fallback=verification-failure" in log
            assert "restored serial prefix and queued the anchor for serial retry" in log
            verify_rows = re.findall(r"\[spec-summary\].*?verify_rows=(\d+)", log)
            assert verify_rows and int(verify_rows[-1]) == 2 * (width + 1), verify_rows
        print(f"PASS {label}", flush=True)

    with server(binary, candidate, out, "map-failure", {
        "tokens": expected["tokens"], "fail_map_round": 2,
    }) as (port, log_path, _):
        actual = complete(port, alias, prompt, limit)
        compare(expected, actual, "map-failure")
        first_log = log_path.read_text(errors="replace")
        first_rounds = [(int(draft), int(accepted), int(rows), used_bank)
                        for draft, accepted, rows, used_bank in DRAFT_LOG.findall(first_log)]
        assert len(first_rounds) == 1, first_rounds
        draft, accepted, rows, used_bank = first_rounds[0]
        assert draft == width and accepted == width and rows == width + 1, first_rounds
        assert bank is None or used_bank == bank, first_rounds
        assert "fallback=verification-failure" in first_log
        assert "restored serial prefix and queued the anchor for serial retry" in first_log
        assert "forced test map callback exception" in first_log
        verify_rows = re.findall(r"\[spec-summary\].*?verify_rows=(\d+)", first_log)
        assert verify_rows and int(verify_rows[-1]) == 2 * (width + 1), verify_rows

        follow_on = complete(port, alias, prompt, limit, cache_prompt=True)
        compare(report["cache-follow"], follow_on, "map-failure follow-on")
        report["map-failure"] = actual
        report["map-failure-follow-on"] = follow_on
    print("PASS map-failure", flush=True)

    with server(binary, candidate, out, "demand-read-failure", {"tokens": []},
                fail_demand=True) as (port, log_path, _):
        failure = expect_http_error_without_output(port, alias, prompt, limit)
        log = log_path.read_text(errors="replace")
        if "demand" not in log.lower() or "fail" not in log.lower():
            raise AssertionError(f"demand read failure was not logged: {log_path}")
        recovered = complete(port, alias, prompt, 16, cache_prompt=True)
        compare(report["recovery-16"], recovered, "demand-read-failure follow-on")
        report["demand-read-failure"] = failure
        report["demand-read-failure-follow-on"] = recovered
    print("PASS demand-read-failure", flush=True)
    (out / "correctness.json").write_text(json.dumps(report, indent=2) + "\n")


def benchmark(binary, alias, serial, candidate, out, prompts, limit, pairs):
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")

    def router_footprint(pid):
        # rusage_info_v0 from sys/resource.h. The UUID occupies two words.
        usage = (ctypes.c_uint64 * 12)()
        if libproc.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
            raise RuntimeError(f"Could not read the router's physical footprint (PID {pid})")
        return usage[9]

    def power_state():
        source = subprocess.check_output(["pmset", "-g", "batt"], text=True)
        settings = subprocess.check_output(["pmset", "-g"], text=True)
        return "AC Power" in source and not re.search(r"lowpowermode\s+1\b", settings)

    def system_state():
        memory = subprocess.check_output(
            ["sysctl", "vm.swapusage", "kern.memorystatus_vm_pressure_level"], text=True)
        disk = subprocess.check_output(["iostat", "-Id", "disk0"], text=True)
        return {"memory": memory, "disk0_total_mb": float(disk.split()[-1]),
                "physical_read_bytes": block_read_bytes()}

    samples = {name: [] for name in prompts}
    for pair in range(pairs):
        if not power_state():
            raise RuntimeError("Use AC power with Low Power Mode off for paired measurements")
        for phase, profile in (("before", serial), ("candidate", candidate), ("after", serial)):
            with server(binary, profile, out, f"{pair:02d}-{phase}") as (port, log_path, router_pid):
                warmup = complete(port, alias, next(iter(prompts.values())), limit, stream=True, return_tokens=False)
                for name, prompt in prompts.items():
                    state_before = system_state()
                    result = complete(port, alias, prompt, limit, stream=True, measure_storage=True, return_tokens=False)
                    state_after = system_state()
                    summaries = re.findall(r"moe-summary: (.+)", log_path.read_text(errors="replace"))
                    if not summaries:
                        raise RuntimeError(f"Expected worker measurements in {log_path}")
                    counters = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)(?: |$)", summaries[-1])}
                    measured_footprint = counters["footprint_bytes"] + router_footprint(router_pid)
                    emitted_tokens = result["usage"]["completion_tokens"]
                    result.update(system_before=state_before, system_after=state_after,
                                  cold_request_seconds=warmup["wall_seconds"], phase=phase,
                                  combined_footprint_bytes=measured_footprint, expert_counters=counters,
                                  expert_demand_bytes_per_token=(counters["decode_bytes"] +
                                                                 counters["verify_bytes"]) / emitted_tokens,
                                  expert_prefetch_bytes_per_token=counters["prefetch_bytes"] / emitted_tokens,
                                  physical_decode_read_bytes=state_after["physical_read_bytes"] -
                                  result["first_output_read_bytes"])
                    samples[name].append(result)
                    if measured_footprint > MAX_FOOTPRINT:
                        raise RuntimeError(f"11 GiB footprint budget exceeded. See {log_path}")
            if not power_state():
                raise RuntimeError("Power state changed during a paired measurement")
        (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")

    def wall_rate(sample):
        return sample["usage"]["completion_tokens"] / sample["wall_seconds"]

    def decode_rate(sample):
        timings = sample["timings"]
        return 1000 * timings["predicted_n"] / timings["predicted_ms"]

    rng = random.Random(17)
    summary = {}
    for name, runs in samples.items():
        groups = [runs[i:i + 3] for i in range(0, len(runs), 3)]
        for before, speculative, after in groups:
            compare(before, speculative, name, ids=False)
            compare(after, speculative, name, ids=False)
        summary[name] = {}
        for metric, rate in (("end_to_end", wall_rate), ("decode", decode_rate)):
            ratios = [rate(spec) / statistics.mean([rate(before), rate(after)]) for before, spec, after in groups]
            bounds = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(10000))
            summary[name][metric] = {"median_rate_ratio": statistics.median(ratios),
                                     "paired_95pct": [bounds[249], bounds[9749]], "paired_ratios": ratios}
    print(json.dumps(summary, indent=2))
    (out / "crossover.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("serial", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path, help="new directory for effective profiles, logs and measurements")
    parser.add_argument("--prompt", type=Path, action="append", default=[])
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--width", type=int, choices=(1, 2, 3), help="effective verification proposal cap")
    parser.add_argument("--bank", choices=("shared", "windows"), help="require a particular verification bank")
    parser.add_argument("--pairs", type=int, metavar="N",
                        help="benchmark natural prompt lookup with this many paired controls")
    options = parser.parse_args()
    if options.tokens < 1 or (options.pairs is not None and options.pairs < 6):
        parser.error("provide a positive token budget and at least six pairs when benchmarking")
    alias, serial = load_profile(options.serial.resolve())
    candidate_alias, candidate = load_profile(options.candidate.resolve())
    serial_args = serial["models"][alias]["args"]
    candidate_args = candidate["models"][candidate_alias]["args"]
    if alias != candidate_alias or any(serial_args[key] != candidate_args[key] for key in ("model", "moe-experts")):
        parser.error("the two profiles must use the same alias, GGUF and expert pack")
    if serial_args.get("spec-type", "none") != "none" or candidate_args.get("spec-type") != "ngram-simple":
        parser.error("serial must disable speculation and candidate must enable ngram-simple")
    prompts = {path.name: path.read_text() for path in options.prompt} or {"repeat": DEFAULT_PROMPT}
    out = options.output.resolve()
    out.mkdir(parents=True)
    if options.pairs:
        benchmark(options.binary.resolve(), alias, serial, candidate, out, prompts, options.tokens, options.pairs)
    else:
        width = options.width or candidate_args.get("spec-draft-n-max", 1)
        smoke(options.binary.resolve(), alias, serial, candidate, out,
              next(iter(prompts.values())), options.tokens, width, options.bank)


if __name__ == "__main__":
    main()
