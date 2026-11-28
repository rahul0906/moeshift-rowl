#!/usr/bin/env python3
"""Run the community benchmark or an opt-in local experiment suite; collect metrics only."""

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

PAYLOADS = Path(__file__).resolve().parent
REPO_ROOT = PAYLOADS.parent
TIMINGS = ('cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_second',
           'predicted_n', 'predicted_ms', 'predicted_per_second')
OPTIONAL_SPEC_TIMINGS = ('draft_n', 'draft_n_accepted')
EXPERIMENT_PROTOCOL = 'moeshift-experiment-v1'
COMPARISON_PROTOCOL = 'moeshift-experiment-compare-v1'
SUITES = ('smoke', 'performance', 'context', 'conversation')
OUTCOMES = ('pass', 'unsupported', 'timeout', 'memory_pressure', 'truncation',
            'correctness_mismatch', 'interrupted', 'failed')
CASE_ARGS = {'ctx-size', 'ctx-checkpoints', 'prefill-max-tokens', 'threads',
             'cache-type-k', 'cache-type-v', 'spec-type', 'spec-draft-model',
             'spec-draft-n-max', 'spec-draft-n-min', 'spec-draft-ngl',
             'spec-draft-type-k', 'spec-draft-type-v'}
CASE_ENV = {'LLAMA_MOE_PROTECTED_SLOTS', 'LLAMA_GPU_KEEPALIVE', 'LLAMA_MOE_IO_THREADS',
            'LLAMA_MOE_PREFETCH_READ', 'LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH',
            'LLAMA_MOE_LOOKAHEAD_PREFETCH', 'LLAMA_MOE_PREFILL_PIPELINE',
            'LLAMA_MOE_REL_POS_DENSE', 'LLAMA_MOE_SUMMARY', 'LLAMA_MOE_SCHEDULER_POLICY',
            'LLAMA_MOE_F_NOCACHE', 'LLAMA_KV_GROW', 'LLAMA_KV_GROW_STEP'}
DEFAULT_RETRIEVAL_VALUES = ('KX7M-Q2PL-9R4T', 'B4WN-8HZC-3J6V', 'F9SD-5TKA-7MQE')


def request(port, path, payload=None, timeout=600):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('GET' if payload is None else 'POST', path, body=payload,
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'Server returned HTTP {response.status}; see the local server output.')
        return json.loads(response.read())
    finally:
        connection.close()


@contextmanager
def server(args):
    # Refuse an existing listener before starting or sending any HTTP request.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', args.port))
    command = [args.binary]
    if args.config:
        command += ['--config', args.config]
    command += ['--port', str(args.port)]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise ValueError('MoEShift exited before becoming ready; see the local server output.')
            try:
                if request(args.port, '/health', timeout=1).get('status') == 'ok':
                    break
            except (OSError, ValueError, http.client.HTTPException):
                pass
            if time.monotonic() >= deadline:
                raise ValueError('Timed out waiting for MoEShift to become ready.')
            time.sleep(0.1)
        yield
    finally:
        # The new session contains only our router and its worker.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def measure(port, payload):
    start = time.perf_counter()
    response = request(port, '/v1/chat/completions', payload)
    wall_ms = (time.perf_counter() - start) * 1000
    try:
        timings = {key: response['timings'][key] for key in TIMINGS}
        speculation = {key: response['timings'][key] for key in OPTIONAL_SPEC_TIMINGS
                       if key in response['timings']}
        usage = {key: response['usage'][key] for key in ('prompt_tokens', 'completion_tokens')}
        finish = response['choices'][0]['finish_reason']
        for key, value in {**timings, **usage}.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Non-numeric benchmark metric.')
            if (key == 'cache_n' and value != 0) or (key != 'cache_n' and value <= 0):
                raise ValueError('Cached prompt or nonpositive benchmark metric.')
        if usage['completion_tokens'] > 512 or timings['predicted_n'] > 512:
            raise ValueError('Output exceeded the benchmark limit.')
        if finish not in ('stop', 'length'):
            raise ValueError('Unexpected completion finish reason.')
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError('Missing or invalid benchmark metrics in server response.') from error
    return {'wall_ms': wall_ms, 'inference_ms': timings['prompt_ms'] + timings['predicted_ms'],
            'timings': timings, 'speculation': speculation, 'usage': usage, 'finish_reason': finish}


def run(args):
    if args.output.exists():
        raise ValueError('Output already exists; choose a new --output filename.')
    report = {'schema_version': 1, 'protocol': 'moeshift-community-v1', 'benchmarks': []}
    for name in ('short', 'long'):
        payload = (PAYLOADS / f'{name}.json').read_bytes()
        with server(args):
            print(f'{name}: warmup (includes model loading)', flush=True)
            warmup = measure(args.port, payload)
            runs = []
            for index in range(3):
                print(f'{name}: measured run {index + 1}/3', flush=True)
                runs.append(measure(args.port, payload))
        median = {key: statistics.median(run[key] for run in runs)
                  for key in ('wall_ms', 'inference_ms')}
        median.update({key: statistics.median(run['timings'][key] for run in runs)
                       for key in ('prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second')})
        median['draft_n'] = _median([run['speculation'].get('draft_n') for run in runs])
        median['draft_n_accepted'] = _median([run['speculation'].get('draft_n_accepted') for run in runs])
        median['draft_acceptance_rate'] = _median([
            run['speculation']['draft_n_accepted'] / run['speculation']['draft_n']
            for run in runs if finite(run['speculation'].get('draft_n')) and
            run['speculation']['draft_n'] > 0 and finite(run['speculation'].get('draft_n_accepted'))])
        report['benchmarks'].append({'name': name, 'payload_sha256': hashlib.sha256(payload).hexdigest(),
                                     'warmup': warmup, 'runs': runs, 'median': median})
    # Only allowlisted benchmark fields are saved, never raw responses or config.
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print('Benchmark complete. Review the JSON before attaching it to an issue.')


# ---------------------------------------------------------------------------
# Local experiment harness (opt-in; the community benchmark above is unchanged)
# ---------------------------------------------------------------------------


class ExperimentError(Exception):
    """A case-level experiment failure that maps to a report outcome."""

    outcome = 'failed'


class CountMismatch(ExperimentError):
    outcome = 'correctness_mismatch'


class RetrievalMismatch(ExperimentError):
    outcome = 'correctness_mismatch'


class TruncatedOutput(ExperimentError):
    outcome = 'truncation'


class UnsupportedCase(ExperimentError):
    outcome = 'unsupported'


_IGNORED_SSE_FRAME = object()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_json(value):
    return sha256_bytes(json.dumps(value, separators=(',', ':'), sort_keys=True).encode('utf-8'))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def sanitize_json(value):
    """Return a JSON-safe copy: Paths become strings and non-finite floats become null."""
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json_unique(directory, stem, value, suffix='.json'):
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_json(value), indent=2, allow_nan=False) + '\n'
    for index in range(1, 1000):
        name = f'{stem}{suffix}' if index == 1 else f'{stem}-{index}{suffix}'
        path = directory / name
        try:
            with path.open('x', encoding='utf-8') as output:
                output.write(text)
            return path
        except FileExistsError:
            continue
    raise ValueError('Cannot choose an unused report filename.')


def replace_json(path, value):
    text = json.dumps(sanitize_json(value), indent=2, allow_nan=False) + '\n'
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as output:
        output.write(text)
    os.replace(temporary, path)


def read_json_file(path, label):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ValueError(f'{label} does not exist: {path}') from error
    except OSError as error:
        raise ValueError(f'Cannot read {label}: {path}') from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f'{label} is not valid JSON: {path}') from error
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object.')
    return value


def resolve_path(base, value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} must be a nonempty path string.')
    path = Path(value)
    if not path.is_absolute():
        path = Path(base) / path
    return path.resolve()


def file_identity(path, full=False, sample_bytes=1024 * 1024):
    path = Path(path)
    if not path.is_file():
        return {'exists': False}
    size = path.stat().st_size
    digest = hashlib.sha256()
    if full or size <= 2 * sample_bytes:
        with path.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(block)
        method = 'full'
    else:
        with path.open('rb') as source:
            digest.update(source.read(sample_bytes))
            source.seek(size - sample_bytes)
            digest.update(source.read(sample_bytes))
        method = f'first-and-last-{sample_bytes}-bytes'
    digest.update(str(size).encode('ascii'))
    return {'exists': True, 'path': str(path), 'size_bytes': size,
            'sha256': digest.hexdigest(), 'hash_method': method}


def gguf_snapshot_identity(path, full=False):
    path = Path(path)
    if not path.is_file():
        return {'exists': False, 'path': str(path), 'files': []}
    files = [path]
    match = re.match(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$', path.name)
    if match:
        count = int(match.group(3))
        for index in range(1, count + 1):
            candidate = path.with_name(f'{match.group(1)}-{index:05d}-of-{count:05d}.gguf')
            if candidate.is_file() and candidate not in files:
                files.append(candidate)
    identity = [file_identity(item, full=full) for item in files]
    return {'exists': True, 'path': str(path), 'files': identity,
            'total_size_bytes': sum(item.get('size_bytes', 0) for item in identity)}


def expert_manifest_identity(experts):
    if not experts:
        return {'present': False}
    manifest = Path(experts) / 'manifest.json'
    identity = file_identity(manifest, full=True)
    return {'present': bool(identity.get('exists')), 'manifest': identity}


# --- model profiles --------------------------------------------------------


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_token_array(path, label):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ValueError(f'{label} does not exist: {path}') from error
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f'{label} is not valid JSON: {path}') from error
    tokens = value.get('tokens') if isinstance(value, dict) else value
    if not isinstance(tokens, list):
        raise ValueError(f'{label} must contain a JSON array of token IDs.')
    for token in tokens:
        if type(token) is not int or token < 0:
            raise ValueError(f'{label} contains a token ID that is not a nonnegative integer.')
    return tokens


def load_fixture(name, spec, base_dir):
    if isinstance(spec, str):
        spec = {'path': spec}
    _require(isinstance(spec, dict), f"fixture '{name}' must be a path string or object")
    unknown = set(spec) - {'path', 'tokens', 'tokens_path', 'expected_tokens'}
    _require(not unknown, "fixture '{}' has unsupported fields: {}".format(name, ', '.join(sorted(unknown))))
    path = tokens_path = None
    text = None
    tokens = spec.get('tokens')
    if 'path' in spec:
        path = resolve_path(base_dir, spec['path'], f"fixture '{name}' path")
        try:
            text = path.read_text(encoding='utf-8')
        except FileNotFoundError as error:
            raise ValueError(f"fixture '{name}' does not exist: {path}") from error
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"cannot read fixture '{name}' as UTF-8 text: {path}") from error
    if 'tokens_path' in spec:
        _require(tokens is None, f"fixture '{name}' must not set both tokens and tokens_path")
        tokens_path = resolve_path(base_dir, spec['tokens_path'], f"fixture '{name}' tokens_path")
        tokens = _read_token_array(tokens_path, f"fixture '{name}' tokens")
    if tokens is not None:
        _require(isinstance(tokens, list), f"fixture '{name}' tokens must be an array")
        for token in tokens:
            _require(type(token) is int and token >= 0,
                     f"fixture '{name}' contains a token ID that is not a nonnegative integer")
    _require(text is not None or tokens is not None,
             f"fixture '{name}' must provide path, tokens, or tokens_path")
    expected = spec.get('expected_tokens')
    if expected is not None:
        _require(type(expected) is int and expected > 0,
                 f"fixture '{name}' expected_tokens must be a positive integer")
        if tokens is not None:
            _require(expected == len(tokens),
                     f"fixture '{name}' expected_tokens is {expected} but the token array has {len(tokens)}")
    identity = {'name': name, 'text_chars': len(text) if text is not None else None,
                'text_sha256': sha256_bytes(text.encode('utf-8')) if text is not None else None}
    if path is not None:
        identity['path'] = str(path)
    if tokens is not None:
        identity['token_count'] = len(tokens)
        identity['tokens_sha256'] = sha256_json(tokens)
        if tokens_path is not None:
            identity['tokens_path'] = str(tokens_path)
    return {'name': name, 'text': text, 'tokens': tokens, 'identity': identity}


def load_profile(path, suite):
    path = Path(path).resolve()
    data = read_json_file(path, 'model profile')
    allowed = {'schema_version', 'model', 'fixtures', 'workloads', 'timeouts', 'limits', 'notes'}
    unknown = set(data) - allowed
    _require(not unknown, f"model profile has unsupported fields: {', '.join(sorted(unknown))}")
    _require(data.get('schema_version') == 1, 'model profile schema_version must be 1')
    model = data.get('model')
    _require(isinstance(model, dict), 'model profile requires a model object')
    unknown = set(model) - {'alias', 'config', 'gguf', 'gguf_hash', 'experts'}
    _require(not unknown, 'model profile model object has unsupported fields: ' + ', '.join(sorted(unknown)))
    alias = model.get('alias')
    _require(isinstance(alias, str) and alias, 'model profile model.alias must be a nonempty string')
    _require(isinstance(model.get('config'), str) and model['config'],
             'model profile model.config must be a nonempty path string')
    config_path = resolve_path(path.parent, model['config'], 'model profile model.config')
    config = read_json_file(config_path, 'MoEShift JSON configuration')
    models = config.get('models')
    _require(isinstance(models, dict) and models, 'MoEShift JSON configuration requires a nonempty models object')
    _require(alias in models, f"model alias '{alias}' is not defined in the MoEShift JSON configuration; "
                              f"available aliases: {', '.join(sorted(models))}")
    entry = models[alias]
    _require(isinstance(entry, dict) and isinstance(entry.get('args'), dict),
             f"model profile entry '{alias}' requires an args object in the MoEShift JSON configuration")
    args = entry['args']
    _require(isinstance(args.get('alias'), str) and args['alias'] == alias,
             f"selected model args.alias must equal '{alias}' in the MoEShift JSON configuration")
    _require(isinstance(args.get('model'), str) and args['model'],
             f"selected model '{alias}' has no args.model")
    config_gguf = resolve_path(config_path.parent, args['model'], 'selected model args.model')
    if model.get('gguf') is not None:
        gguf = resolve_path(path.parent, model['gguf'], 'model profile model.gguf')
        _require(gguf == config_gguf,
                 'model profile model.gguf must match the selected model args.model')
    else:
        gguf = config_gguf
    if model.get('experts') is not None:
        experts = resolve_path(path.parent, model['experts'], 'model profile model.experts')
    elif isinstance(args.get('moe-experts'), str):
        experts = resolve_path(config_path.parent, args['moe-experts'], 'selected model args.moe-experts')
    else:
        experts = None
    hash_mode = model.get('gguf_hash', 'sampled')
    _require(hash_mode in ('sampled', 'full'), "model profile model.gguf_hash must be 'sampled' or 'full'")

    fixtures = {}
    raw_fixtures = data.get('fixtures', {})
    _require(isinstance(raw_fixtures, dict), 'model profile fixtures must be an object')
    for name, spec in raw_fixtures.items():
        _require(isinstance(name, str) and name, 'model profile fixture names must be nonempty strings')
        fixtures[name] = load_fixture(name, spec, path.parent)

    workloads = data.get('workloads', {})
    _require(isinstance(workloads, dict), 'model profile workloads must be an object')
    unknown = set(workloads) - set(SUITES)
    _require(not unknown, 'model profile workloads has unsupported suites: ' + ', '.join(sorted(unknown)))
    for name, workload in workloads.items():
        _require(isinstance(workload, dict), f"model profile workloads.{name} must be an object")
    if suite in ('performance', 'context', 'conversation'):
        _require(gguf.is_file(), f"model profile resolves to a missing GGUF file: {gguf}")

    timeouts = data.get('timeouts', {})
    _require(isinstance(timeouts, dict), 'model profile timeouts must be an object')
    unknown = set(timeouts) - {'startup', 'request', 'cleanup'}
    _require(not unknown, 'model profile timeouts has unsupported fields: ' + ', '.join(sorted(unknown)))
    resolved_timeouts = {'startup': 60, 'request': 1800, 'cleanup': 10}
    for key, value in timeouts.items():
        _require(finite(value) and value > 0, f'model profile timeouts.{key} must be a positive number')
        resolved_timeouts[key] = value

    limits = data.get('limits', {})
    _require(isinstance(limits, dict), 'model profile limits must be an object')
    unknown = set(limits) - {'max_swap_growth_bytes'}
    _require(not unknown, 'model profile limits has unsupported fields: ' + ', '.join(sorted(unknown)))
    resolved_limits = {'max_swap_growth_bytes': 1024 * 1024 * 1024}
    if 'max_swap_growth_bytes' in limits:
        value = limits['max_swap_growth_bytes']
        _require(type(value) is int and value >= 0,
                 'model profile limits.max_swap_growth_bytes must be a nonnegative integer')
        resolved_limits['max_swap_growth_bytes'] = value

    return {'path': str(path), 'sha256': sha256_bytes(path.read_bytes()), 'data': data,
            'base_config_path': str(config_path), 'config': config,
            'alias': alias, 'model_path': gguf, 'experts': experts,
            'gguf_hash': hash_mode, 'fixtures': fixtures, 'workloads': workloads,
            'timeouts': resolved_timeouts, 'limits': resolved_limits,
            'identity': gguf_snapshot_identity(gguf, full=hash_mode == 'full'),
            'expert_identity': expert_manifest_identity(experts),
            'fixture_identities': {name: fixture['identity'] for name, fixture in fixtures.items()}}


def load_config_profile(config_path, alias=None):
    """Minimal profile for a smoke run that only has --config (no model profile)."""
    config_path = Path(config_path).resolve()
    config = read_json_file(config_path, 'MoEShift JSON configuration')
    models = config.get('models')
    _require(isinstance(models, dict) and models, 'MoEShift JSON configuration requires a nonempty models object')
    if alias is not None:
        _require(alias in models, f"model alias '{alias}' is not defined in the MoEShift JSON configuration")
    else:
        alias = sorted(models)[0]
    return {'path': None, 'sha256': None, 'data': {}, 'base_config_path': str(config_path),
            'config': config, 'alias': alias, 'model_path': None, 'experts': None,
            'gguf_hash': 'sampled', 'fixtures': {}, 'workloads': {},
            'timeouts': {'startup': 60, 'request': 1800, 'cleanup': 10},
            'limits': {'max_swap_growth_bytes': 1024 * 1024 * 1024},
            'identity': {'exists': False, 'files': []},
            'expert_identity': {'present': False}, 'fixture_identities': {}}


def normalize_variant(value, label):
    if value is None:
        return {'args': {}, 'env': {}}
    _require(isinstance(value, dict), f'{label} variant must be an object')
    unknown = set(value) - {'args', 'env'}
    _require(not unknown, '{} variant has unsupported fields: {}'.format(label, ', '.join(sorted(unknown))))
    args = value.get('args', {})
    env = value.get('env', {})
    _require(isinstance(args, dict), f'{label} variant args must be an object')
    _require(isinstance(env, dict), f'{label} variant env must be an object')
    unknown = set(args) - CASE_ARGS
    _require(not unknown, '{} variant args are not per-case settings; allowed: {}'.format(
        label, ', '.join(sorted(CASE_ARGS))))
    unknown = set(env) - CASE_ENV
    _require(not unknown, '{} variant env is not a per-case setting; allowed: {}'.format(
        label, ', '.join(sorted(CASE_ENV))))
    for key, item in {**args, **env}.items():
        _require(type(item) in (str, int, bool), f'{label} variant {key} must be a string, integer, or boolean')
    return {'args': dict(args), 'env': dict(env)}


def _absolute_config(config, base_dir):
    result = copy.deepcopy(config)
    if isinstance(result.get('binary'), str):
        result['binary'] = str(resolve_path(base_dir, result['binary'], 'configuration binary'))
    for entry in result.get('models', {}).values():
        args = entry.get('args') if isinstance(entry, dict) else None
        if not isinstance(args, dict):
            continue
        for key in ('model', 'moe-experts', 'spec-draft-model'):
            if isinstance(args.get(key), str):
                args[key] = str(resolve_path(base_dir, args[key], f'configuration args.{key}'))
    return result


def materialize_config(profile, variant, port, destination):
    config = _absolute_config(profile['config'], Path(profile['base_config_path']).parent)
    alias = profile['alias']
    _require(alias in config.get('models', {}),
             "model alias '{}' is not defined in the MoEShift JSON configuration".format(alias))
    entry = config['models'][alias]
    if 'ctx-size' in variant['args']:
        entry['args']['ctx-size'] = variant['args']['ctx-size']
    if 'ctx-checkpoints' in variant['args']:
        entry['args']['ctx-checkpoints'] = variant['args']['ctx-checkpoints']
    if 'prefill-max-tokens' in variant['args']:
        entry['args']['prefill-max-tokens'] = variant['args']['prefill-max-tokens']
    if 'threads' in variant['args']:
        entry['args']['threads'] = variant['args']['threads']
    for key in ('cache-type-k', 'cache-type-v'):
        if key in variant['args']:
            entry['args'][key] = variant['args'][key]
    for key in ('spec-type', 'spec-draft-model', 'spec-draft-n-max', 'spec-draft-n-min',
                'spec-draft-ngl', 'spec-draft-type-k', 'spec-draft-type-v'):
        if key in variant['args']:
            value = variant['args'][key]
            if key == 'spec-draft-model':
                variant_base = Path(profile['path'] or profile['base_config_path']).parent
                value = str(resolve_path(variant_base, value,
                                         'variant args.spec-draft-model'))
            entry['args'][key] = value
    if 'moe-experts' in entry['args']:
        # Local experiments collect one diagnostic summary per request. This only changes
        # logging; the selected base configuration remains the source of runtime settings.
        entry.setdefault('env', {}).setdefault('LLAMA_MOE_SUMMARY', '1')
    if variant['env']:
        env = entry.setdefault('env', {})
        _require(isinstance(env, dict), f"selected model env must be an object in the MoEShift JSON configuration")
        for key, value in variant['env'].items():
            env[key] = value
    config['port'] = port
    destination = Path(destination)
    text = json.dumps(config, indent=2) + '\n'
    destination.write_text(text, encoding='utf-8')
    effective = {
        'host': config.get('host'),
        'port': config.get('port'),
        'timeout': config.get('timeout'),
        'check-updates': config.get('check-updates'),
        'model': copy.deepcopy(entry),
    }
    return {'path': destination.name, 'temporary': True,
            'sha256': sha256_bytes(text.encode('utf-8')),
            'effective': effective, 'variant': copy.deepcopy(variant)}


# --- SSE parsing -----------------------------------------------------------


class SSEParser:
    """Incremental SSE parser. Splits frames on blank lines and never stores event payloads in errors."""

    def __init__(self):
        self._buffer = b''

    @staticmethod
    def _frame_end(buffer):
        line_end = buffer.find(b'\n\n')
        crlf_end = buffer.find(b'\r\n\r\n')
        candidates = []
        if line_end >= 0:
            candidates.append((line_end, line_end + 2))
        if crlf_end >= 0:
            candidates.append((crlf_end, crlf_end + 4))
        return min(candidates) if candidates else None

    @staticmethod
    def _parse(frame):
        try:
            text = frame.decode('utf-8')
        except UnicodeDecodeError as error:
            raise ValueError('Malformed UTF-8 in the SSE response.') from error
        data_lines = []
        for line in text.splitlines():
            if not line or line.startswith(':'):
                continue
            field, separator, value = line.partition(':')
            if field != 'data':
                continue
            if separator and value.startswith(' '):
                value = value[1:]
            data_lines.append(value)
        if not data_lines:
            return _IGNORED_SSE_FRAME
        payload = '\n'.join(data_lines)
        if payload.strip() == '[DONE]':
            return 'done'
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ValueError('Malformed JSON in the SSE response.') from error
        if not isinstance(value, dict):
            raise ValueError('Unexpected SSE event shape.')
        return value

    def feed(self, chunk):
        self._buffer += chunk
        events = []
        while True:
            span = self._frame_end(self._buffer)
            if span is None:
                break
            start, end = span
            frame, self._buffer = self._buffer[:start], self._buffer[end:]
            value = self._parse(frame)
            if value is not _IGNORED_SSE_FRAME:
                events.append(value)
        return events

    def finish(self):
        frame, self._buffer = self._buffer, b''
        if not frame.strip():
            return []
        value = self._parse(frame)
        return [] if value is _IGNORED_SSE_FRAME else [value]


# --- environment and report identity ---------------------------------------


def run_command(argv, timeout=2):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def capture_memory_state():
    state = {'total_bytes': None, 'available_bytes': None, 'swap_used_bytes': None,
             'pressure_level': None, 'pressure': 'unknown'}
    value = run_command(['sysctl', '-n', 'hw.memsize'])
    try:
        if value:
            state['total_bytes'] = int(value)
    except ValueError:
        pass
    value = run_command(['vm_stat'])
    if value:
        try:
            page_size = 4096
            match = re.search(r'page size of (\d+) bytes', value)
            if match:
                page_size = int(match.group(1))
            pages = {}
            for line in value.splitlines()[1:]:
                name, _, rest = line.partition(':')
                number = re.search(r'(\d+)', rest)
                if number:
                    pages[name.strip()] = int(number.group(1))
            available = sum(pages.get(key, 0) for key in ('Pages free', 'Pages inactive', 'Pages speculative'))
            state['available_bytes'] = available * page_size
        except (ValueError, IndexError):
            pass
    value = run_command(['sysctl', '-n', 'vm.swapusage'])
    if value:
        match = re.search(r'used\s*=\s*([\d.]+)([MG])', value)
        if match:
            scale = 1024 ** 3 if match.group(2) == 'G' else 1024 ** 2
            state['swap_used_bytes'] = int(float(match.group(1)) * scale)
    value = run_command(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'])
    try:
        if value:
            level = int(value)
            state['pressure_level'] = level
            state['pressure'] = {1: 'normal', 2: 'warning', 4: 'critical'}.get(level, 'unknown')
    except ValueError:
        pass
    return state


def capture_power_state():
    state = {'source': None, 'battery_percent': None, 'low_power_mode': None,
             'power_mode': None}
    value = run_command(['pmset', '-g', 'batt'])
    if value:
        match = re.search(r"drawing from '([^']+)'", value)
        if match:
            state['source'] = match.group(1)
        match = re.search(r'(\d+)%', value)
        if match:
            state['battery_percent'] = int(match.group(1))
    value = run_command(['pmset', '-g'])
    if value:
        match = re.search(r'^\s*lowpowermode\s+(\d+)', value, re.MULTILINE)
        if match:
            state['low_power_mode'] = int(match.group(1))
        match = re.search(r'^\s*powermode\s+(\d+)', value, re.MULTILINE)
        if match:
            state['power_mode'] = int(match.group(1))
    return state


def capture_build_flags(binary):
    binary = Path(binary).resolve()
    candidates = [binary.parent / 'CMakeCache.txt', binary.parent.parent / 'CMakeCache.txt']
    wanted = ('GGML_METAL', 'GGML_NATIVE', 'GGML_BLAS', 'GGML_ACCELERATE', 'LLAMA_CURL',
              'LLAMA_BUILD_SERVER', 'MOESHIFT_', 'CMAKE_BUILD_TYPE', 'CMAKE_OSX_ARCHITECTURES',
              'CMAKE_CXX_COMPILER', 'CMAKE_C_COMPILER')
    for candidate in candidates:
        if not candidate.is_file():
            continue
        settings = {}
        try:
            lines = candidate.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue
        for line in lines:
            if '=' not in line or line.startswith(('#', '//')):
                continue
            key, _, value = line.partition('=')
            name = key.split(':')[0]
            if any(name == item or name.startswith(item) for item in wanted):
                if name in ('CMAKE_CXX_COMPILER', 'CMAKE_C_COMPILER'):
                    value = Path(value).name
                settings[name] = value
        if settings:
            return {'source': str(candidate), 'settings': settings}
    return {'source': None, 'settings': {}}


def capture_environment(output_dir, binary):
    revision = run_command(['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], timeout=10)
    status = run_command(['git', '-C', str(REPO_ROOT), 'status', '--porcelain'], timeout=10)
    mac_version, _, mac_machine = platform.mac_ver()
    disk = None
    try:
        disk = shutil.disk_usage(output_dir).free
    except OSError:
        pass
    return {
        'timestamp': now_iso(),
        'git_revision': revision,
        'git_dirty': None if status is None else bool(status),
        'build': capture_build_flags(binary),
        'binary': file_identity(binary),
        'macos_version': mac_version or None,
        'macos_release': platform.release() or None,
        'machine': mac_machine or platform.machine() or None,
        'python': platform.python_version(),
        'power': capture_power_state(),
        'frequency': None,
        'free_disk_bytes': disk,
        'memory': capture_memory_state(),
    }


def report_stem(suite, alias):
    safe = re.sub(r'[^A-Za-z0-9._-]+', '-', alias or 'config').strip('-') or 'config'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f'experiment-{suite}-{safe[:48]}-{stamp}'


def find_resume_report(output_dir, suite, profile):
    if not output_dir.is_dir():
        return None
    for path in sorted(output_dir.glob('experiment-*.json'), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(report, dict):
            continue
        if report.get('protocol') != EXPERIMENT_PROTOCOL or report.get('suite') != suite:
            continue
        model = report.get('model', {})
        if profile.get('sha256') is None:
            if model.get('config_sha256') != sha256_bytes(Path(profile['base_config_path']).read_bytes()):
                continue
        elif model.get('profile_sha256') != profile['sha256']:
            continue
        if model.get('config_sha256') != sha256_bytes(Path(profile['base_config_path']).read_bytes()):
            continue
        if model.get('alias') != profile.get('alias'):
            continue
        return path, report
    return None


def _base_effective_config(profile):
    entry = profile.get('config', {}).get('models', {}).get(profile.get('alias'))
    return {'host': profile.get('config', {}).get('host'),
            'port': profile.get('config', {}).get('port'),
            'timeout': profile.get('config', {}).get('timeout'),
            'model': copy.deepcopy(entry)}


def start_experiment_report(args, suite, profile):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config_hash = sha256_bytes(Path(profile['base_config_path']).read_bytes())
    if args.resume:
        found = find_resume_report(output_dir, suite, profile)
        if found is not None:
            path, report = found
            report['complete'] = False
            report['resumed_at'] = now_iso()
            report['resume_count'] = int(report.get('resume_count', 0)) + 1
            replace_json(path, report)
            return path, report
    report = {
        'schema_version': 1,
        'protocol': EXPERIMENT_PROTOCOL,
        'suite': suite,
        'created_at': now_iso(),
        'finished_at': None,
        'complete': False,
        'model': {
            'alias': profile.get('alias'),
            'profile': profile.get('path'),
            'profile_sha256': profile.get('sha256'),
            'base_config': profile['base_config_path'],
            'config_sha256': base_config_hash,
            'gguf': profile.get('identity'),
            'experts': profile.get('expert_identity'),
            'fixtures': profile.get('fixture_identities', {}),
            'effective_config': _base_effective_config(profile),
        },
        'environment': capture_environment(output_dir, args.binary),
        'timeouts': profile.get('timeouts'),
        'limits': profile.get('limits'),
        'cases': [],
        'summary': {},
    }
    path = write_json_unique(output_dir, report_stem(suite, profile.get('alias')), report)
    return path, report


def append_case(report, path, case):
    report['cases'] = [item for item in report['cases'] if item.get('name') != case.get('name')]
    report['cases'].append(case)
    replace_json(path, report)


def finalize_report(report, path, complete):
    outcomes = {}
    for case in report['cases']:
        outcome = case.get('outcome', 'failed')
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    contexts = [case['measurements']['prompt_n'] for case in report['cases']
                if case.get('outcome') == 'pass' and isinstance(case.get('measurements'), dict)
                and finite(case['measurements'].get('prompt_n'))]
    report['summary'] = {
        'cases': len(report['cases']),
        'outcomes': outcomes,
        'longest_successful_prompt_tokens': max(contexts) if contexts else None,
    }
    report['complete'] = bool(complete)
    report['finished_at'] = now_iso()
    replace_json(path, report)


# --- process ownership, memory sampling, and diagnostics -------------------


def check_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
        except OSError as error:
            raise ValueError(f'Port {port} is already in use; choose another with --port.') from error


def resolve_executable(binary):
    path = Path(binary)
    if not path.is_absolute() and path.parent == Path('.'):
        found = shutil.which(str(path))
        if found:
            path = Path(found)
    path = path.resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError('MoEShift binary is not executable; pass its path with --binary.')
    return path


@contextmanager
def experiment_server(binary, config_path, port, log_path, startup_timeout=60, cleanup_timeout=10):
    binary = resolve_executable(binary)
    check_port(port)
    log = Path(log_path).open('ab')
    process = subprocess.Popen([str(binary), '--config', str(config_path), '--port', str(port)],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    started = time.perf_counter()
    try:
        deadline = time.monotonic() + startup_timeout
        while True:
            if process.poll() is not None:
                raise ValueError('MoEShift exited before becoming ready; see the captured server log.')
            try:
                if request(port, '/health', timeout=1).get('status') == 'ok':
                    break
            except (OSError, ValueError, http.client.HTTPException, json.JSONDecodeError):
                pass
            if time.monotonic() >= deadline:
                raise ValueError('Timed out waiting for MoEShift to become ready.')
            time.sleep(0.1)
        yield {'process': process, 'router_pid': process.pid,
               'router_startup_ms': (time.perf_counter() - started) * 1000,
               'log_path': Path(log_path)}
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=cleanup_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        log.close()


class ResourceSampler:
    """Best-effort RSS/pressure sampler. It never stops or signals the process."""

    def __init__(self, router_pid, log_path):
        self.router_pid = router_pid
        self.log_path = Path(log_path)
        self.worker_pid = None
        self.worker_pid_source = None
        self.peak_worker_rss_bytes = None
        self.peak_router_rss_bytes = None
        self.peak_pressure_level = None
        self.peak_swap_used_bytes = None
        self.physical_footprint_bytes = None
        self.peak_physical_footprint_bytes = None
        self.footprint_source = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def reset(self):
        self.peak_worker_rss_bytes = None
        self.peak_router_rss_bytes = None
        self.peak_pressure_level = None
        self.peak_swap_used_bytes = None
        self.peak_physical_footprint_bytes = None

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._discover_worker()
        self._sample_once()
        self._sample_footprint()
        return self.snapshot()

    def _discover_worker(self):
        if self.worker_pid is not None:
            return
        try:
            text = self.log_path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            text = ''
        matches = re.findall(r'loading .*?\(pid (\d+)\)', text)
        if matches:
            self.worker_pid = int(matches[-1])
            self.worker_pid_source = 'router log'
            return
        children = run_command(['pgrep', '-P', str(self.router_pid)])
        if children:
            try:
                self.worker_pid = int(children.split()[0])
                self.worker_pid_source = 'child process'
            except (ValueError, IndexError):
                pass

    @staticmethod
    def _rss_bytes(pid):
        value = run_command(['ps', '-o', 'rss=', '-p', str(pid) ], timeout=1)
        try:
            return int(value.strip()) * 1024 if value else None
        except ValueError:
            return None

    def _sample_once(self):
        self._discover_worker()
        if self.worker_pid is not None:
            rss = self._rss_bytes(self.worker_pid)
            if rss is not None:
                self.peak_worker_rss_bytes = max(self.peak_worker_rss_bytes or 0, rss)
        router_rss = self._rss_bytes(self.router_pid)
        if router_rss is not None:
            self.peak_router_rss_bytes = max(self.peak_router_rss_bytes or 0, router_rss)
        value = run_command(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], timeout=1)
        try:
            if value:
                level = int(value)
                self.peak_pressure_level = max(self.peak_pressure_level or 0, level)
        except ValueError:
            pass
        value = run_command(['sysctl', '-n', 'vm.swapusage'], timeout=1)
        if value:
            match = re.search(r'used\s*=\s*([\d.]+)([MG])', value)
            if match:
                scale = 1024 ** 3 if match.group(2) == 'G' else 1024 ** 2
                used = int(float(match.group(1)) * scale)
                self.peak_swap_used_bytes = max(self.peak_swap_used_bytes or 0, used)

    def sample_footprint(self):
        self._sample_footprint()

    def _sample_footprint(self):
        if self.worker_pid is None:
            return
        value = run_command(['/usr/bin/footprint', '--pid', str(self.worker_pid),
                             '--format', 'bytes', '--noCategories'], timeout=5)
        if not value:
            return
        peak = re.search(r'phys_footprint_peak:\s*(\d+(?:\.\d+)?)\s*B', value)
        current = re.search(r'phys_footprint:\s*(\d+(?:\.\d+)?)\s*B', value)
        if current:
            self.physical_footprint_bytes = int(float(current.group(1)))
        if peak:
            self.peak_physical_footprint_bytes = int(float(peak.group(1)))
        elif self.physical_footprint_bytes is not None:
            self.peak_physical_footprint_bytes = self.physical_footprint_bytes
        if self.physical_footprint_bytes is not None:
            self.footprint_source = 'footprint phys_footprint'

    def _run(self):
        while not self._stop.wait(0.2):
            self._sample_once()

    def snapshot(self):
        return {'worker_pid': self.worker_pid, 'worker_pid_source': self.worker_pid_source,
                'peak_worker_rss_bytes': self.peak_worker_rss_bytes,
                'peak_router_rss_bytes': self.peak_router_rss_bytes,
                'worker_physical_footprint_bytes': self.physical_footprint_bytes,
                'peak_worker_physical_footprint_bytes': self.peak_physical_footprint_bytes,
                'peak_memory_pressure_level': self.peak_pressure_level,
                'peak_swap_used_bytes': self.peak_swap_used_bytes,
                'footprint_source': self.footprint_source,
                'rss_source': 'ps -o rss (resident set size fallback)'}


def read_log_since(path, offset):
    try:
        with Path(path).open('rb') as source:
            source.seek(offset)
            data = source.read()
    except OSError:
        return '', offset
    return data.decode('utf-8', errors='replace'), offset + len(data)


_KV_FULL = re.compile(r'KV grow \[([^\]]*)\]: full-estimate=([\d.]+) MiB allocated=([\d.]+) MiB cells=(\d+)/(\d+)')
_KV_PLAIN = re.compile(r'KV grow: allocated=([\d.]+) MiB cells=(\d+)/(\d+)')
_TOTAL = re.compile(r'total\[(\w+)\]: miss=(\d+) bytes=([\d.]+) MiB pread=([\d.]+)ms')
_UBATCH = re.compile(r'(decode|prefill) #\d+ .*?pfwait=(\d+)/([\d.]+)ms')
_PROTECTED = re.compile(r'protected-cache layer0 step=\d+ hits=(\d+)')
_PFHIT = re.compile(r'\bpfhit=(\d+)')


def _summary_fields(line):
    fields = {}
    for part in line.split():
        if '=' not in part:
            continue
        key, _, value = part.partition('=')
        try:
            fields[key] = float(value)
        except ValueError:
            continue
    return fields


def decode_expert_bytes_per_token(diagnostics, predicted_n):
    """Prefer the parsed metric (which includes lookahead); otherwise recompute."""
    parsed = diagnostics.get('expert_bytes_per_generated_token')
    if finite(parsed):
        return parsed
    decode = diagnostics.get('decode_read_bytes')
    if finite(decode) and predicted_n:
        return (decode + (diagnostics.get('lookahead_read_bytes') or 0)) / predicted_n
    return None


def parse_diagnostics(text, predicted_n=None):
    result = {'worker_diagnostics_seen': bool(text.strip()),
              'kv_growth_events': [], 'runtime_read_bytes': None,
              'prefill_read_bytes': None, 'decode_read_bytes': None,
              'lookahead_read_bytes': None, 'cached_copy_bytes': None,
              'expert_bytes_per_generated_token': None,
              'cache_misses': None, 'cache_hits': None, 'cache_hits_source': None,
              'demand_read_wait_ms': 0.0, 'demand_read_wait_count': 0,
              'prefetch_read': None, 'prefetch_published': None, 'prefetch_used': None,
              'prefetch_skipped': None, 'scratch_peak_bytes': None,
              'io_stats_source': None,
              'physical_ssd_bytes': None,
              'physical_ssd_note': 'not attributable from worker diagnostics; runtime read bytes are not SSD traffic'}
    totals = {}
    last_total = None
    summary = None
    demand_ms = 0.0
    demand_count = 0
    pf_hits = 0
    protected_hits = None
    for line in text.splitlines():
        if 'moeshift: request-summary' in line:
            summary = _summary_fields(line)
            continue
        match = _KV_FULL.search(line)
        if match:
            result['kv_growth_events'].append({
                'kind': match.group(1), 'full_estimate_mib': float(match.group(2)),
                'allocated_mib': float(match.group(3)),
                'cells': int(match.group(4)), 'limit': int(match.group(5))})
            continue
        match = _KV_PLAIN.search(line)
        if match:
            result['kv_growth_events'].append({
                'kind': 'grow', 'allocated_mib': float(match.group(1)),
                'cells': int(match.group(2)), 'limit': int(match.group(3))})
            continue
        match = _TOTAL.search(line)
        if match:
            # total[...] lines are cumulative snapshots, not per-phase or per-request values.
            last_total = {'miss': int(match.group(2)),
                          'bytes': int(float(match.group(3)) * 1024 * 1024),
                          'pread_ms': float(match.group(4))}
            totals[match.group(1)] = last_total
            continue
        match = _UBATCH.search(line)
        if match:
            demand_count += int(match.group(2))
            demand_ms += float(match.group(3))
            hit_match = _PFHIT.search(line)
            if hit_match:
                pf_hits += int(hit_match.group(1))
            continue
        match = _PROTECTED.search(line)
        if match:
            protected_hits = int(match.group(1))
    if summary is not None and 'decode_read_mib' in summary:
        result['decode_read_bytes'] = int(summary.get('decode_read_mib', 0.0) * 1024 * 1024)
        result['prefill_read_bytes'] = int(summary.get('prefill_read_mib', 0.0) * 1024 * 1024)
        if 'read_mib' in summary:
            result['runtime_read_bytes'] = int(summary['read_mib'] * 1024 * 1024)
        else:
            result['runtime_read_bytes'] = result['decode_read_bytes'] + result['prefill_read_bytes']
        result['cached_copy_bytes'] = int((summary.get('decode_cached_mib', 0.0) +
                                           summary.get('prefill_cached_mib', 0.0)) * 1024 * 1024)
        if 'lookahead_read_mib' in summary:
            result['lookahead_read_bytes'] = int(summary['lookahead_read_mib'] * 1024 * 1024)
        else:
            result['lookahead_read_bytes'] = max(
                0, result['runtime_read_bytes'] - result['decode_read_bytes'] - result['prefill_read_bytes'])
        result['cache_misses'] = int(summary.get('decode_miss', 0) + summary.get('prefill_miss', 0))
        result['demand_read_wait_count'] = int(summary.get('prefetch_wait', 0))
        result['demand_read_wait_ms'] = summary.get('prefetch_wait_ms', 0.0)
        result['prefetch_read'] = int(summary.get('prefetch_read', 0))
        result['prefetch_published'] = int(summary.get('prefetch_published', 0))
        result['prefetch_used'] = int(summary.get('prefetch_used', 0))
        result['prefetch_skipped'] = int(summary.get('prefetch_skipped', 0))
        if 'scratch_peak_mib' in summary:
            result['scratch_peak_bytes'] = int(summary['scratch_peak_mib'] * 1024 * 1024)
        result['io_stats_source'] = 'request-summary (per request)'
        result['demand_read_wait_note'] = 'lookahead/prefetch wait; demand-read wait is not separately reported'
        if 'kv_grow_events' in summary:
            result['kv_growth_count'] = int(summary['kv_grow_events'])
            result['kv_growth_ms'] = summary.get('kv_grow_ms', 0.0)
            if result['kv_growth_count'] and not result['kv_growth_events']:
                # The per-resize lines are logged below the worker's default verbosity;
                # the request summary still carries the count and elapsed time.
                result['kv_growth_events'].append({
                    'kind': 'request-summary', 'count': result['kv_growth_count'],
                    'total_ms': result['kv_growth_ms']})
    elif last_total is not None:
        result['runtime_read_bytes'] = last_total['bytes']
        result['cache_misses'] = last_total['miss']
        result['io_stats_source'] = 'cumulative total[...] diagnostics (last snapshot)'
    if result['decode_read_bytes'] is not None and predicted_n:
        decode_io = result['decode_read_bytes'] + (result['lookahead_read_bytes'] or 0)
        result['expert_bytes_per_generated_token'] = decode_io / predicted_n
    if summary is None:
        result['demand_read_wait_ms'] = demand_ms
        result['demand_read_wait_count'] = demand_count
    if protected_hits is not None:
        result['cache_hits'] = protected_hits
        result['cache_hits_source'] = 'protected-cache diagnostics'
    elif pf_hits:
        result['cache_hits'] = pf_hits
        result['cache_hits_source'] = 'sampled prefetch hit diagnostics'
    return result


# --- HTTP requests and measurement validation ------------------------------


def post_raw(port, path, payload, timeout):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('POST', path, body=json.dumps(payload),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def post_json(port, path, payload, timeout):
    status, body = post_raw(port, path, payload, timeout)
    if status != 200:
        raise ValueError(f'Server returned HTTP {status}; see the local server output.')
    try:
        value = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError('Server returned invalid JSON for a benchmark request.') from error
    if not isinstance(value, dict):
        raise ValueError('Server returned an unexpected JSON value for a benchmark request.')
    return value


def _choice_content(value):
    try:
        choice = value['choices'][0]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError('Server response is missing completion choices.') from error
    content = None
    message = choice.get('message') if isinstance(choice, dict) else None
    if isinstance(message, dict):
        content = message.get('content')
        if not content and isinstance(message.get('reasoning_content'), str):
            # Thinking models can emit the full reply in the reasoning channel when a
            # small output limit lands inside it; count it as completion content.
            content = message['reasoning_content']
    if content is None and isinstance(choice, dict):
        content = choice.get('text')
    if content is None:
        content = ''
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True)
    return content


def _finish_reason(value):
    try:
        choice = value['choices'][0]
    except (KeyError, IndexError, TypeError):
        return None
    reason = choice.get('finish_reason') if isinstance(choice, dict) else None
    return reason if isinstance(reason, str) else None


def measurement_from_response(value, wall_ms):
    try:
        timings = {key: value['timings'][key] for key in TIMINGS}
        speculation = {key: value['timings'][key] for key in OPTIONAL_SPEC_TIMINGS
                       if key in value['timings']}
        usage = value.get('usage')
        finish = _finish_reason(value)
    except (KeyError, TypeError) as error:
        raise ValueError('Server response is missing benchmark metrics.') from error
    content = _choice_content(value)
    return {'timings': timings, 'speculation': speculation,
            'usage': usage if isinstance(usage, dict) else None,
            'finish_reason': finish, 'content_sha256': sha256_bytes(content.encode('utf-8')),
            'content_chars': len(content), 'wall_ms': wall_ms, 'e2e_ms': wall_ms,
            'ttft_ms': None, 'inter_token_ms': None, 'streamed': False,
            'sse_done': None, 'sse_events': None, '_content': content}


def stream_completion(port, path, payload, timeout):
    started = time.perf_counter()
    deadline = time.monotonic() + timeout
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    parser = SSEParser()
    parts = []
    first_content = None
    last_content = None
    timings = None
    usage = None
    finish_reason = None
    done = False
    event_count = 0

    def consume(event, moment):
        nonlocal first_content, last_content, timings, usage, finish_reason, done, event_count
        if event == 'done':
            done = True
            return
        event_count += 1
        if isinstance(event.get('timings'), dict):
            candidate = {key: event['timings'].get(key) for key in TIMINGS}
            if all(value is not None for value in candidate.values()):
                candidate.update({key: event['timings'][key] for key in OPTIONAL_SPEC_TIMINGS
                                  if key in event['timings']})
                timings = candidate
        if isinstance(event.get('usage'), dict):
            usage = event['usage']
        choices = event.get('choices')
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict):
            return
        if isinstance(choice.get('finish_reason'), str):
            finish_reason = choice['finish_reason']
        content = None
        delta = choice.get('delta')
        if isinstance(delta, dict):
            content = delta.get('content')
            if not content and isinstance(delta.get('reasoning_content'), str):
                content = delta['reasoning_content']
        if content is None:
            content = choice.get('text')
        if isinstance(content, str) and content:
            if first_content is None:
                first_content = moment
            last_content = moment
            parts.append(content)

    try:
        connection.request('POST', path, body=json.dumps(payload),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'Server returned HTTP {response.status}; see the local server output.')
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('Streaming request exceeded the configured request timeout.')
            chunk = response.read1(8192)
            if not chunk:
                break
            moment = time.perf_counter()
            for event in parser.feed(chunk):
                consume(event, moment)
        for event in parser.finish():
            consume(event, time.perf_counter())
        wall_ms = (time.perf_counter() - started) * 1000
    finally:
        connection.close()

    content = ''.join(parts)
    ttft = (first_content - started) * 1000 if first_content is not None else None
    inter_token = None
    predicted_n = timings.get('predicted_n') if timings else None
    if (first_content is not None and last_content is not None and last_content > first_content
            and finite(predicted_n) and predicted_n > 1):
        inter_token = (last_content - first_content) * 1000 / (predicted_n - 1)
    speculation = ({key: timings[key] for key in OPTIONAL_SPEC_TIMINGS if key in timings}
                   if timings else {})
    if timings:
        timings = {key: timings[key] for key in TIMINGS}
    return {'timings': timings, 'speculation': speculation,
            'usage': usage if isinstance(usage, dict) else None,
            'finish_reason': finish_reason, 'content_sha256': sha256_bytes(content.encode('utf-8')),
            'content_chars': len(content), 'wall_ms': wall_ms, 'e2e_ms': wall_ms,
            'ttft_ms': ttft, 'inter_token_ms': inter_token, 'streamed': True,
            'sse_done': done, 'sse_events': event_count, '_content': content}


def cancel_stream(port, path, payload, timeout):
    """Open a streaming request, read at least one chunk, then close it like a cancelled client."""
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('POST', path, body=json.dumps(payload),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'Server returned HTTP {response.status} while starting a cancellable request.')
        response.read1(4096)
        return True
    finally:
        try:
            if connection.sock is not None:
                connection.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        connection.close()


def _check_timings(measurement):
    timings = measurement.get('timings')
    if not isinstance(timings, dict):
        raise ValueError('Server response is missing benchmark timings.')
    for key in TIMINGS:
        value = timings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Server returned a non-numeric benchmark timing.')
        if key == 'cache_n':
            if value < 0:
                raise ValueError('Server returned a negative cached token count.')
        elif key in ('prompt_n', 'prompt_ms', 'prompt_per_second', 'predicted_n',
                     'predicted_ms', 'predicted_per_second') and value < 0:
            raise ValueError('Server returned a negative benchmark metric.')
    if timings['prompt_n'] <= 0:
        raise ValueError('Server reported no processed prompt tokens.')
    usage = measurement.get('usage')
    if usage is not None:
        try:
            prompt_tokens = usage['prompt_tokens']
            completion_tokens = usage['completion_tokens']
        except (KeyError, TypeError) as error:
            raise ValueError('Server response is missing usage counts.') from error
        if type(prompt_tokens) not in (int, float) or type(completion_tokens) not in (int, float):
            raise ValueError('Server returned non-numeric usage counts.')
        if prompt_tokens != timings['prompt_n'] + timings['cache_n']:
            raise CountMismatch('usage.prompt_tokens does not equal processed plus cached prompt tokens')
        if completion_tokens != timings['predicted_n']:
            raise CountMismatch('usage.completion_tokens does not equal predicted_n')
    else:
        measurement['usage'] = {'prompt_tokens': timings['prompt_n'] + timings['cache_n'],
                                'completion_tokens': timings['predicted_n']}


def validate_measurement(measurement, expected):
    _check_timings(measurement)
    timings = measurement['timings']
    prompt_n = timings['prompt_n']
    predicted_n = timings['predicted_n']
    finish = measurement.get('finish_reason')
    if finish not in ('stop', 'length', 'tool_calls'):
        raise CountMismatch('completion did not report a supported finish reason')
    if expected.get('expected_prompt') is not None and prompt_n != expected['expected_prompt']:
        raise CountMismatch(f"processed prompt token count mismatch: expected "
                            f"{expected['expected_prompt']}, got {prompt_n}")
    prompt_range = expected.get('prompt_range')
    if prompt_range is not None and not prompt_range[0] <= prompt_n <= prompt_range[1]:
        raise CountMismatch(f'processed prompt token count {prompt_n} is outside the expected range '
                            f'{prompt_range[0]}..{prompt_range[1]}')
    if expected.get('requested_tokens') is not None and predicted_n != expected['requested_tokens']:
        raise CountMismatch(f"generated token count mismatch: requested {expected['requested_tokens']}, "
                            f"got {predicted_n}")
    if expected.get('cache_zero') and timings['cache_n'] != 0:
        raise CountMismatch(f'prompt cache used {timings["cache_n"]} tokens despite cache_prompt=false')
    if expected.get('cache_hit') and timings['cache_n'] <= 0:
        raise CountMismatch('prompt cache reuse was not observed')
    if expected.get('require_content', True) and not measurement.get('content_chars'):
        raise CountMismatch('completion content was empty')
    if expected.get('expect_stop') and finish == 'length':
        raise TruncatedOutput('completion hit the output limit before finishing')
    if expected.get('require_positive_speed'):
        if timings['prompt_per_second'] <= 0 or timings['predicted_per_second'] <= 0:
            raise CountMismatch('server reported nonpositive throughput')


def summarize_run(measurement):
    timings = measurement['timings']
    predicted_n = timings['predicted_n']
    inter_token = measurement.get('inter_token_ms')
    if inter_token is None and predicted_n > 0 and timings['predicted_ms'] > 0:
        inter_token = timings['predicted_ms'] / predicted_n
    speculation = measurement.get('speculation') or {}
    draft_n = speculation.get('draft_n')
    draft_n_accepted = speculation.get('draft_n_accepted')
    return {'wall_ms': measurement['wall_ms'], 'e2e_ms': measurement.get('e2e_ms', measurement['wall_ms']),
            'inference_ms': timings['prompt_ms'] + timings['predicted_ms'],
            'prompt_ms': timings['prompt_ms'],
            'prefill_tokens_per_second': timings['prompt_per_second'],
            'prompt_n': timings['prompt_n'], 'cache_n': timings['cache_n'],
            'predicted_ms': timings['predicted_ms'],
            'decode_tokens_per_second': timings['predicted_per_second'],
            'predicted_n': predicted_n,
            'ttft_ms': measurement.get('ttft_ms'),
            'inter_token_ms': inter_token,
            'server_decode_ms_per_token': timings['predicted_ms'] / predicted_n if predicted_n else None,
            'finish_reason': measurement.get('finish_reason'),
            'content_sha256': measurement.get('content_sha256'),
            'content_chars': measurement.get('content_chars'),
            'draft_n': draft_n, 'draft_n_accepted': draft_n_accepted,
            'draft_acceptance_rate': (draft_n_accepted / draft_n
                                      if finite(draft_n) and draft_n > 0 and finite(draft_n_accepted) else None),
            'sse_done': measurement.get('sse_done')}


def _median(values):
    values = [value for value in values if finite(value)]
    return statistics.median(values) if values else None


def aggregate_runs(runs, resources=None):
    if not runs:
        return {}
    keys = ('wall_ms', 'e2e_ms', 'inference_ms', 'prompt_ms', 'prefill_tokens_per_second',
            'prompt_n', 'cache_n', 'predicted_ms', 'decode_tokens_per_second', 'predicted_n',
            'ttft_ms', 'inter_token_ms', 'server_decode_ms_per_token', 'draft_n',
            'draft_n_accepted', 'draft_acceptance_rate')
    result = {key: _median([run.get(key) for run in runs]) for key in keys}
    result['runs'] = len(runs)
    for key in ('prompt_n', 'cache_n', 'predicted_n'):
        values = [run.get(key) for run in runs]
        if values and all(value == values[0] for value in values):
            result[key] = values[0]
    if resources:
        rss = [item.get('peak_worker_rss_bytes') for item in resources if finite(item.get('peak_worker_rss_bytes'))]
        pressure = [item.get('peak_memory_pressure_level') for item in resources
                    if finite(item.get('peak_memory_pressure_level'))]
        result['peak_worker_rss_bytes'] = max(rss) if rss else None
        footprints = [item.get('peak_worker_physical_footprint_bytes') for item in resources
                      if finite(item.get('peak_worker_physical_footprint_bytes'))]
        result['peak_worker_physical_footprint_bytes'] = max(footprints) if footprints else None
        result['peak_memory_pressure_level'] = max(pressure) if pressure else None
    return result


# --- case construction -----------------------------------------------------


def _case(name, suite, workload, outcome='pass', reasons=None, notes=None, **fields):
    if outcome not in OUTCOMES:
        outcome = 'failed'
    result = {'name': name, 'suite': suite, 'outcome': outcome,
              'reasons': list(reasons or []), 'notes': list(notes or []),
              'workload': workload}
    for key in ('config', 'server', 'measurements', 'runs', 'memory', 'io',
                'http_status', 'started_at', 'elapsed_ms', 'extra'):
        if key in fields:
            result[key] = fields[key]
    return result


def collect_case(name, suite, workload, body, details=None, on_interrupt=None):
    started_at = now_iso()
    started = time.perf_counter()
    data = {'notes': []}
    outcome = 'pass'
    reasons = []
    try:
        body(data)
    except ExperimentError as error:
        outcome = error.outcome
        reasons.append(str(error))
    except (TimeoutError, socket.timeout):
        outcome = 'timeout'
        reasons.append('request exceeded the configured timeout')
    except (OSError, http.client.HTTPException) as error:
        outcome = 'failed'
        reasons.append(f'request failed: {error.__class__.__name__}')
    except ValueError as error:
        outcome = 'failed'
        reasons.append(str(error))
    except KeyboardInterrupt:
        outcome = 'interrupted'
        reasons.append('interrupted by a signal')
        data['outcome'] = outcome
        data['reasons'] = reasons
        data['started_at'] = started_at
        data['elapsed_ms'] = (time.perf_counter() - started) * 1000
        if details:
            data.update(details(data))
        if on_interrupt is not None:
            on_interrupt(_case(name, suite, workload, **data))
        raise
    data.setdefault('outcome', outcome)
    data.setdefault('reasons', reasons)
    data['started_at'] = started_at
    data['elapsed_ms'] = (time.perf_counter() - started) * 1000
    if details:
        data.update(details(data) or {})
    data.pop('outcome_reason', None)
    return _case(name, suite, workload, **data)


# --- warmup, request repetition helpers ------------------------------------


def run_measurement(port, path, payload, timeout, stream, expected):
    if stream:
        measurement = stream_completion(port, path, payload, timeout)
    else:
        started = time.perf_counter()
        value = post_json(port, path, payload, timeout)
        measurement = measurement_from_response(value, (time.perf_counter() - started) * 1000)
    validate_measurement(measurement, expected)
    return measurement


def run_warmup(port, path, payload, timeout):
    started = time.perf_counter()
    value = post_json(port, path, payload, timeout)
    measurement = measurement_from_response(value, (time.perf_counter() - started) * 1000)
    _check_timings(measurement)
    return measurement


def execute_requests(port, request, timeout, repetitions, sampler=None):
    """Warm the worker, then run repetitions. Raises on the first failed repetition."""
    path = request['path']
    warmup = request.get('warmup')
    data = {'runs': [], 'resources': [], 'warmup': None, 'worker_startup_ms': None}
    if warmup is not None:
        warmed = run_warmup(port, path, warmup, timeout)
        data['warmup'] = summarize_run(warmed)
        data['worker_startup_ms'] = max(0.0, warmed['wall_ms'] - warmed['timings']['prompt_ms']
                                        - warmed['timings']['predicted_ms'])
        if sampler is not None:
            sampler.reset()
    for _ in range(repetitions):
        measurement = run_measurement(port, path, request['payload'], timeout,
                                      request.get('stream', False), request.get('expected', {}))
        run = summarize_run(measurement)
        content = measurement.get('_content')
        if content is not None:
            run['_content'] = content
        data['runs'].append(run)
        if sampler is not None:
            sampler.sample_footprint()
            data['resources'].append(sampler.snapshot())
            sampler.reset()
    return data


def _swap_delta(before, after):
    first = before.get('swap_used_bytes')
    second = after.get('swap_used_bytes')
    if finite(first) and finite(second):
        return second - first
    return None


# --- fixtures, payloads, and shared suite helpers --------------------------

BUILTIN_CODE = """\
def apply_retry_policy(request, attempt, budget):
    # Log fixture: keep the retry loop deterministic and bounded.
    if attempt > budget:
        raise RuntimeError("retry budget exhausted")
    delay = min(2 ** attempt, 30)
    request.headers["X-Attempt"] = str(attempt)
    request.timeout = max(1, request.timeout - delay // 2)
    return request
"""

BUILTIN_PROSE = """\
A local language-model server starts one worker and serves one request at a time.
The first request loads the model and therefore includes startup work that later
requests do not repeat. A useful measurement separates that startup cost from
prompt processing and generation, and it records the exact token counts the
server reports. Long prompts exercise a different part of the runtime from short
prompts: caches grow, buffers are allocated, and the machine may begin to page.
"""


def builtin_fixture(name):
    text = {'code': BUILTIN_CODE, 'prose': BUILTIN_PROSE}.get(name)
    if text is None:
        return None
    return {'name': name, 'text': text, 'tokens': None,
            'identity': {'name': name, 'builtin': True,
                         'text_chars': len(text), 'text_sha256': sha256_bytes(text.encode('utf-8'))}}


def resolve_fixture(profile, name):
    fixture = profile['fixtures'].get(name) or builtin_fixture(name)
    if fixture is None:
        raise ValueError(f"fixture '{name}' is not defined in the model profile and is not a builtin fixture")
    return fixture


def add_fixture_identity(report, fixture):
    report['model']['fixtures'][fixture['name']] = fixture['identity']


def build_text_prompt(text, tokens_target, chars_per_token=4.0, safety=1.0):
    target = max(1, int(tokens_target * chars_per_token * safety))
    if not text:
        raise ValueError('fixture text is empty')
    repeats = (target // max(1, len(text))) + 2
    return (text * repeats)[:target]


def build_prompt(fixture, occupancy, chars_per_token=4.0, safety=1.0):
    if fixture.get('tokens') is not None:
        tokens = fixture['tokens']
        if occupancy > len(tokens):
            raise UnsupportedCase(f"fixture '{fixture['name']}' has {len(tokens)} token IDs, "
                                  f"fewer than the requested occupancy {occupancy}")
        return list(tokens[:occupancy]), occupancy, 'fixture-tokens'
    if fixture.get('text') is None:
        raise UnsupportedCase(f"fixture '{fixture['name']}' has neither text nor token IDs")
    return build_text_prompt(fixture['text'], occupancy, chars_per_token, safety), None, 'text'


def completion_payload(alias, prompt, max_tokens, stream=False, cache_prompt=False,
                       ignore_eos=True):
    payload = {'model': alias, 'prompt': prompt, 'max_tokens': max_tokens,
               'temperature': 0, 'seed': 42, 'cache_prompt': cache_prompt,
               'ignore_eos': ignore_eos, 'stream': stream}
    if stream:
        payload['timings_per_token'] = True
    return payload


def chat_payload(alias, messages, max_tokens, stream=False, cache_prompt=False,
                 ignore_eos=False):
    payload = {'model': alias, 'messages': messages, 'max_tokens': max_tokens,
               'temperature': 0, 'seed': 42, 'cache_prompt': cache_prompt,
               'chat_template_kwargs': {'enable_thinking': False},
               'ignore_eos': ignore_eos, 'stream': stream}
    if stream:
        payload['timings_per_token'] = True
        payload['stream_options'] = {'include_usage': True}
    return payload


def warmup_completion(alias):
    return completion_payload(alias, 'warmup', 1, stream=False, cache_prompt=False)


def warmup_chat(alias):
    return chat_payload(alias, [{'role': 'user', 'content': 'warmup'}], 1, stream=False)


def get_json(port, path, timeout):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('GET', path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise ValueError(f'Server returned HTTP {response.status} for {path}; see the local server output.')
    finally:
        connection.close()
    try:
        value = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f'Server returned invalid JSON for {path}.') from error
    if not isinstance(value, dict):
        raise ValueError(f'Server returned an unexpected JSON value for {path}.')
    return value


def merge_variant(base, extra):
    result = {'args': dict(base.get('args', {})), 'env': dict(base.get('env', {}))}
    if extra:
        result['args'].update(extra.get('args', {}))
        result['env'].update(extra.get('env', {}))
    return result


def effective_context_size(profile, variant=None):
    entry = profile['config']['models'].get(profile['alias'], {})
    args = entry.get('args', {}) if isinstance(entry, dict) else {}
    value = variant.get('args', {}).get('ctx-size', args.get('ctx-size')) if variant else args.get('ctx-size')
    return int(value) if type(value) is int and value > 0 else 65536


def _workload_object(profile, suite):
    workload = profile['workloads'].get(suite, {})
    if not isinstance(workload, dict):
        raise ValueError(f'model profile workloads.{suite} must be an object')
    return copy.deepcopy(workload)


def _positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{label} must be a positive integer')
    return value


def single_case(spec, context, index):
    profile = context['profile']
    variant = spec.get('variant') or {'args': {}, 'env': {}}
    config_path = Path(context['tempdir']) / f'config-{index}.json'
    log_path = Path(context['tempdir']) / f'case-{index}.log'
    config = materialize_config(profile, variant, context['port'], config_path)
    request = spec.get('request')

    def body(data):
        data['config'] = config
        with experiment_server(context['binary'], config_path, context['port'], log_path,
                               startup_timeout=profile['timeouts']['startup'],
                               cleanup_timeout=profile['timeouts']['cleanup']) as server:
            data['server'] = {'router_startup_ms': server['router_startup_ms'],
                              'worker_startup_ms': None}
            memory_before = capture_memory_state()
            sampler = ResourceSampler(server['router_pid'], log_path).start()
            data['runs'] = []
            data['resources'] = []
            try:
                custom = spec.get('custom')
                if custom is not None:
                    custom(data, sampler)
                else:
                    measured = execute_requests(context['port'], request,
                                                profile['timeouts']['request'],
                                                spec.get('repetitions', 1), sampler)
                    data['runs'] = measured['runs']
                    data['resources'] = measured['resources']
                    data['server']['worker_startup_ms'] = measured['worker_startup_ms']
                    data['server']['warmup'] = measured.get('warmup')
            finally:
                resources = sampler.stop()
            memory_after = capture_memory_state()
            data['measurements'] = aggregate_runs(data['runs'], data['resources'] + [resources])
            data['measurements']['warmup_startup_ms'] = data['server'].get('worker_startup_ms')
            data['memory'] = {'before': memory_before, 'after': memory_after,
                              'swap_delta_bytes': _swap_delta(memory_before, memory_after),
                              'peak_worker_rss_bytes': data['measurements'].get('peak_worker_rss_bytes'),
                              'peak_worker_physical_footprint_bytes':
                                  data['measurements'].get('peak_worker_physical_footprint_bytes'),
                              'peak_memory_pressure_level': data['measurements'].get('peak_memory_pressure_level'),
                              'resources': resources}
            note_memory_pressure(data, profile, memory_before, memory_after)
        # Read the log after the owned process group has stopped so final diagnostics are included.
        log_text = log_path.read_text(encoding='utf-8', errors='replace')
        last_predicted = (data['runs'][-1].get('predicted_n') if data['runs'] else None) or None
        data['io'] = parse_diagnostics(log_text, last_predicted)
        retrieval = spec.get('retrieval')
        if retrieval:
            values = retrieval['values']
            content = ' '.join(run.get('_content', '') for run in data['runs'])
            normalized = ' '.join(content.lower().split())
            found = [value.lower() in normalized for value in values]
            data['extra'] = {'retrieval': {'values_expected': len(values),
                                           'values_found': sum(found),
                                           'passed': all(found)}}
            if not all(found):
                raise RetrievalMismatch(f'retrieval failed: found {sum(found)} of {len(values)} known values')

    def details(data):
        for run in data.get('runs', []):
            run.pop('_content', None)
        return {}

    return collect_case(spec['name'], spec['suite'], spec['workload'], body, details,
                        on_interrupt=context['on_interrupt'])


def note_memory_pressure(data, profile, memory_before, memory_after):
    if data.get('outcome', 'pass') != 'pass':
        return
    delta = _swap_delta(memory_before, memory_after)
    peak = data.get('measurements', {}).get('peak_memory_pressure_level')
    limit = profile.get('limits', {}).get('max_swap_growth_bytes')
    if finite(peak) and peak >= 4:
        data['outcome'] = 'memory_pressure'
        data.setdefault('reasons', []).append('system memory pressure reached critical during the case')
    elif finite(delta) and finite(limit) and delta > limit:
        data['outcome'] = 'memory_pressure'
        data.setdefault('reasons', []).append(
            f'swap grew by {int(delta)} bytes, above the {int(limit)}-byte limit')


def record_case(context, case):
    context['append'](case)


def skipped_case(name, suite, workload, reason):
    return _case(name, suite, workload, outcome='unsupported', reasons=[f'skipped: {reason}'])


# --- smoke suite -----------------------------------------------------------


def run_smoke(context):
    profile = context['profile']
    workload = _workload_object(profile, 'smoke')
    unknown = set(workload) - {'prompt', 'max_tokens', 'recovery_timeout', 'variant'}
    _require(not unknown, 'model profile workloads.smoke has unsupported fields: ' + ', '.join(sorted(unknown)))
    alias = profile['alias']
    prompt = workload.get('prompt', 'Reply with the single word READY.')
    _require(isinstance(prompt, str) and prompt, 'model profile workloads.smoke.prompt must be a nonempty string')
    max_tokens = _positive_int(workload.get('max_tokens', 8), 'model profile workloads.smoke.max_tokens')
    recovery_timeout = workload.get('recovery_timeout', 15)
    _require(finite(recovery_timeout) and recovery_timeout > 0,
             'model profile workloads.smoke.recovery_timeout must be positive')
    variant = normalize_variant(workload.get('variant'), 'smoke')
    config_path = Path(context['tempdir']) / 'smoke-config.json'
    log_path = Path(context['tempdir']) / 'smoke.log'
    config = materialize_config(profile, variant, context['port'], config_path)
    skip = context['skip']
    append = context['append']
    startup_recorded = False

    try:
        with experiment_server(context['binary'], config_path, context['port'], log_path,
                               startup_timeout=profile['timeouts']['startup'],
                               cleanup_timeout=profile['timeouts']['cleanup']) as server:
            startup_recorded = True
            if 'smoke/startup' not in skip:
                append(_case('smoke/startup', 'smoke', {'kind': 'startup'},
                             config=config,
                             server={'router_startup_ms': server['router_startup_ms']}))
            sampler = ResourceSampler(server['router_pid'], log_path).start()
            try:
                if 'smoke/models' not in skip:
                    def check_models(data):
                        value = get_json(context['port'], '/v1/models', profile['timeouts']['request'])
                        data['measurements'] = {'model_count': len(value.get('data', []))}
                        ids = [item.get('id') for item in value.get('data', []) if isinstance(item, dict)]
                        data['extra'] = {'model_ids': ids}
                        if alias not in ids:
                            raise CountMismatch(f"model discovery did not list the configured alias '{alias}'")
                    record_case(context, collect_case('smoke/models', 'smoke', {'kind': 'discovery'},
                                                      check_models,
                                                      on_interrupt=context['on_interrupt']))

                model_ready = True
                if 'smoke/warmup' not in skip:
                    def warm(data):
                        measurement = run_warmup(context['port'], '/v1/completions',
                                                 warmup_completion(alias), profile['timeouts']['request'])
                        data['measurements'] = summarize_run(measurement)
                        data['server'] = {'worker_startup_ms':
                                          max(0.0, measurement['wall_ms']
                                              - measurement['timings']['prompt_ms']
                                              - measurement['timings']['predicted_ms'])}
                        data['memory'] = {'before': capture_memory_state(),
                                          'after': capture_memory_state()}
                    warm_case = collect_case('smoke/warmup', 'smoke', {'kind': 'warmup'}, warm,
                                             on_interrupt=context['on_interrupt'])
                    record_case(context, warm_case)
                    model_ready = warm_case['outcome'] == 'pass'
                sampler.reset()

                if 'smoke/completion/deterministic' not in skip:
                    if model_ready:
                        def deterministic(data):
                            payload = completion_payload(alias, prompt, max_tokens,
                                                         stream=False, cache_prompt=False)
                            first = run_measurement(context['port'], '/v1/completions', payload,
                                                    profile['timeouts']['request'], False,
                                                    {'cache_zero': True})
                            second = run_measurement(context['port'], '/v1/completions', payload,
                                                     profile['timeouts']['request'], False,
                                                     {'cache_zero': True})
                            data['runs'] = [summarize_run(first), summarize_run(second)]
                            data['measurements'] = aggregate_runs(data['runs'], [sampler.snapshot()])
                            data['notes'].append('two identical requests compared by content hash')
                            if first['content_sha256'] != second['content_sha256']:
                                raise CountMismatch('deterministic completion produced different content')
                        record_case(context, collect_case('smoke/completion/deterministic', 'smoke',
                                                          {'kind': 'completion', 'cache_prompt': False},
                                                          deterministic,
                                                          on_interrupt=context['on_interrupt']))
                    else:
                        record_case(context, skipped_case('smoke/completion/deterministic', 'smoke',
                                                          {'kind': 'completion'}, 'model warmup failed'))

                if 'smoke/chat' not in skip:
                    if model_ready:
                        def chat(data):
                            payload = chat_payload(alias, [{'role': 'user', 'content': prompt}],
                                                   max_tokens, stream=False)
                            measurement = run_measurement(context['port'], '/v1/chat/completions',
                                                          payload, profile['timeouts']['request'], False,
                                                          {'cache_zero': True})
                            data['runs'] = [summarize_run(measurement)]
                            data['measurements'] = aggregate_runs(data['runs'], [sampler.snapshot()])
                        record_case(context, collect_case('smoke/chat', 'smoke',
                                                          {'kind': 'chat', 'cache_prompt': False},
                                                          chat, on_interrupt=context['on_interrupt']))
                    else:
                        record_case(context, skipped_case('smoke/chat', 'smoke',
                                                          {'kind': 'chat'}, 'model warmup failed'))

                if 'smoke/completion/sse' not in skip:
                    if model_ready:
                        def sse(data):
                            payload = completion_payload(alias, prompt, max_tokens,
                                                         stream=True, cache_prompt=False)
                            measurement = run_measurement(context['port'], '/v1/completions',
                                                          payload, profile['timeouts']['request'], True,
                                                          {'cache_zero': True})
                            if not measurement.get('sse_done'):
                                raise TruncatedOutput('SSE completion ended without [DONE]')
                            if measurement.get('ttft_ms') is None:
                                raise CountMismatch('SSE completion produced no content token')
                            data['runs'] = [summarize_run(measurement)]
                            data['measurements'] = aggregate_runs(data['runs'], [sampler.snapshot()])
                            data['notes'].append(f"SSE events parsed: {measurement.get('sse_events')}")
                        record_case(context, collect_case('smoke/completion/sse', 'smoke',
                                                          {'kind': 'completion', 'stream': True,
                                                           'cache_prompt': False},
                                                          sse, on_interrupt=context['on_interrupt']))
                    else:
                        record_case(context, skipped_case('smoke/completion/sse', 'smoke',
                                                          {'kind': 'completion', 'stream': True},
                                                          'model warmup failed'))

                if 'smoke/cancellation/recovery' not in skip:
                    if model_ready:
                        def cancellation(data):
                            payload = completion_payload(alias, prompt, max_tokens,
                                                         stream=True, cache_prompt=False)
                            cancel_started = time.perf_counter()
                            cancel_stream(context['port'], '/v1/completions', payload,
                                          profile['timeouts']['request'])
                            recovery_payload = completion_payload(alias, prompt, max_tokens,
                                                                  stream=False, cache_prompt=False)
                            deadline = time.monotonic() + recovery_timeout
                            attempts = 0
                            while True:
                                attempts += 1
                                try:
                                    measurement = run_measurement(
                                        context['port'], '/v1/completions', recovery_payload,
                                        profile['timeouts']['request'], False,
                                        {'cache_zero': True})
                                    break
                                except ValueError:
                                    if time.monotonic() >= deadline:
                                        raise TimeoutError('no successful request after cancellation')
                                    time.sleep(0.2)
                            data['runs'] = [summarize_run(measurement)]
                            data['measurements'] = aggregate_runs(data['runs'], [sampler.snapshot()])
                            data['extra'] = {'recovery_attempts': attempts,
                                             'cancel_return_ms': (time.perf_counter() - cancel_started) * 1000,
                                             'recovered': True}
                        record_case(context, collect_case('smoke/cancellation/recovery', 'smoke',
                                                          {'kind': 'cancellation'}, cancellation,
                                                          on_interrupt=context['on_interrupt']))
                    else:
                        record_case(context, skipped_case('smoke/cancellation/recovery', 'smoke',
                                                          {'kind': 'cancellation'}, 'model warmup failed'))

                if 'smoke/model/tiny' not in skip:
                    if profile.get('model_path') and Path(profile['model_path']).is_file():
                        def tiny(data):
                            payload = completion_payload(alias, prompt, 4, stream=False,
                                                         cache_prompt=False, ignore_eos=False)
                            measurement = run_measurement(context['port'], '/v1/completions',
                                                          payload, profile['timeouts']['request'], False,
                                                          {'require_content': True})
                            data['runs'] = [summarize_run(measurement)]
                            data['measurements'] = aggregate_runs(data['runs'], [sampler.snapshot()])
                        record_case(context, collect_case('smoke/model/tiny', 'smoke',
                                                          {'kind': 'completion', 'real_model': True},
                                                          tiny, on_interrupt=context['on_interrupt']))
                    else:
                        record_case(context, skipped_case('smoke/model/tiny', 'smoke',
                                                          {'kind': 'completion', 'real_model': True},
                                                          'no GGUF resolved from the profile'))
            finally:
                sampler.stop()
    except (OSError, ValueError, http.client.HTTPException) as error:
        if not startup_recorded:
            append(_case('smoke/startup', 'smoke', {'kind': 'startup'},
                         outcome='failed', reasons=[str(error)]))
        else:
            raise


# --- performance suite -----------------------------------------------------


def _performance_specs(context, workload):
    profile = context['profile']
    alias = profile['alias']
    screen_tokens = _positive_int(workload.get('screen_tokens', 128),
                                  'model profile workloads.performance.screen_tokens')
    finalist_tokens = _positive_int(workload.get('finalist_tokens', 512),
                                    'model profile workloads.performance.finalist_tokens')
    requested_tokens = finalist_tokens if context['finalists'] else screen_tokens
    repetitions = context['repetitions'] or _positive_int(
        workload.get('repetitions', 3), 'model profile workloads.performance.repetitions')
    base_variant = normalize_variant(workload.get('variant'), 'performance')
    ctx_size = effective_context_size(profile, base_variant)
    margin = workload.get('near_limit_margin', 256)
    _require(type(margin) is int and margin >= 0,
             'model profile workloads.performance.near_limit_margin must be a nonnegative integer')
    fixtures = workload.get('fixtures', ['code', 'prose'])
    _require(isinstance(fixtures, list) and fixtures and all(isinstance(item, str) for item in fixtures),
             'model profile workloads.performance.fixtures must be a nonempty array of names')
    specs = []
    cases = workload.get('cases')
    if cases is not None:
        _require(isinstance(cases, list) and cases,
                 'model profile workloads.performance.cases must be a nonempty array')
        for item in cases:
            _require(isinstance(item, dict), 'performance case entries must be objects')
            unknown = set(item) - {'name', 'fixture', 'occupancy', 'requested_tokens', 'stream',
                                   'cache_prompt', 'variant'}
            _require(not unknown, 'performance case has unsupported fields: ' + ', '.join(sorted(unknown)))
            fixture_name = item.get('fixture')
            _require(isinstance(fixture_name, str), 'performance case requires fixture')
            occupancy = _positive_int(item.get('occupancy'), 'performance case occupancy')
            requested = item.get('requested_tokens', requested_tokens)
            _positive_int(requested, 'performance case requested_tokens')
            variant = merge_variant(base_variant, normalize_variant(item.get('variant'), 'performance case'))
            specs.append({'fixture': fixture_name, 'occupancy': occupancy,
                          'requested_tokens': requested,
                          'stream': item.get('stream', True),
                          'cache_prompt': item.get('cache_prompt', False),
                          'variant': variant, 'ctx_size': effective_context_size(profile, variant),
                          'name': item.get('name')})
    else:
        occupancies = workload.get('occupancies', ['short', 8192, 32768, 'near_limit'])
        _require(isinstance(occupancies, list) and occupancies,
                 'model profile workloads.performance.occupancies must be a nonempty array')
        for fixture_name in fixtures:
            for occupancy in occupancies:
                if occupancy == 'short':
                    target = _positive_int(workload.get('short_tokens', 256),
                                           'model profile workloads.performance.short_tokens')
                elif occupancy == 'near_limit':
                    target = ctx_size - requested_tokens - margin
                    if target <= 0:
                        continue
                else:
                    target = _positive_int(occupancy, 'performance occupancy')
                specs.append({'fixture': fixture_name, 'occupancy': target,
                              'requested_tokens': requested_tokens, 'stream': True,
                              'cache_prompt': False, 'variant': base_variant,
                              'ctx_size': ctx_size, 'name': None})
    result = []
    for spec in specs:
        fixture = resolve_fixture(profile, spec['fixture'])
        add_fixture_identity(context['report'], fixture)
        near_limit = spec['occupancy'] >= spec['ctx_size'] - spec['requested_tokens'] - margin
        safety = 0.9 if near_limit and fixture.get('tokens') is None else 1.0
        try:
            prompt, expected_prompt, prompt_source = build_prompt(
                fixture, spec['occupancy'], chars_per_token=workload.get('chars_per_token', 4.0),
                safety=safety)
        except ExperimentError as error:
            name = spec['name'] or f"performance/{spec['fixture']}/{spec['occupancy']}/{spec['requested_tokens']}"
            result.append({'name': name, 'skip': str(error),
                           'workload': {'fixture': spec['fixture'], 'occupancy': spec['occupancy'],
                                        'requested_tokens': spec['requested_tokens'],
                                        'ctx_size': spec['ctx_size']}})
            continue
        if spec['occupancy'] + spec['requested_tokens'] + margin > spec['ctx_size']:
            name = spec['name'] or f"performance/{spec['fixture']}/{spec['occupancy']}/{spec['requested_tokens']}"
            result.append({'name': name, 'skip': f"occupancy and output do not fit ctx-size {spec['ctx_size']}",
                           'workload': {'fixture': spec['fixture'], 'occupancy': spec['occupancy'],
                                        'requested_tokens': spec['requested_tokens'],
                                        'ctx_size': spec['ctx_size']}})
            continue
        stream = bool(spec['stream'])
        payload = completion_payload(alias, prompt, spec['requested_tokens'], stream=stream,
                                     cache_prompt=bool(spec['cache_prompt']))
        expected = {'expected_prompt': expected_prompt,
                    'requested_tokens': spec['requested_tokens'],
                    'cache_zero': not spec['cache_prompt'],
                    'require_positive_speed': True}
        name = spec['name'] or (f"performance/{spec['fixture']}/{spec['occupancy']}/"
                                f"{spec['requested_tokens']}" + ('/cached' if spec['cache_prompt'] else ''))
        result.append({'name': name, 'workload': {'fixture': spec['fixture'],
                                                  'occupancy': spec['occupancy'],
                                                  'requested_tokens': spec['requested_tokens'],
                                                  'ctx_size': spec['ctx_size'],
                                                  'stream': stream,
                                                  'cache_prompt': bool(spec['cache_prompt']),
                                                  'prompt_source': prompt_source,
                                                  'variant': spec['variant']},
                       'variant': spec['variant'], 'request': {
                           'path': '/v1/completions',
                           'payload': payload,
                           'stream': stream,
                           'expected': expected,
                           'warmup': warmup_completion(alias)},
                       'repetitions': repetitions})
    return result


def run_performance(context):
    profile = context['profile']
    workload = _workload_object(profile, 'performance')
    unknown = set(workload) - {'screen_tokens', 'finalist_tokens', 'repetitions', 'fixtures',
                               'occupancies', 'cases', 'short_tokens', 'near_limit_margin',
                               'chars_per_token', 'variant'}
    _require(not unknown, 'model profile workloads.performance has unsupported fields: '
             + ', '.join(sorted(unknown)))
    specs = _performance_specs(context, workload)
    for index, spec in enumerate(specs):
        if spec['name'] in context['skip']:
            continue
        if spec.get('skip'):
            error = UnsupportedCase(spec['skip'])
            case = _case(spec['name'], 'performance', spec['workload'],
                         outcome=error.outcome, reasons=[str(error)])
            record_case(context, case)
            continue
        spec['suite'] = 'performance'
        case = single_case(spec, context, index)
        record_case(context, case)


# --- context suite ---------------------------------------------------------


def build_retrieval_prompt(fixture, occupancy, values, chars_per_token=4.0, safety=0.95):
    if fixture.get('text') is None:
        raise UnsupportedCase(f"fixture '{fixture['name']}' has no text for retrieval")
    target = max(1, int(occupancy * chars_per_token * safety))
    text = fixture['text']
    repeats = (target // max(1, len(text))) + 2
    body = (text * repeats)[:target]
    cuts = sorted(int(len(body) * fraction) for fraction in (0.05, 0.5, 0.95))
    pieces = []
    previous = 0
    for index, (cut, value) in enumerate(zip(cuts, values)):
        newline = body.find('\n', cut)
        if newline < 0:
            newline = len(body)
        pieces.append(body[previous:newline])
        pieces.append(f'\nReference code {index + 1}: {value}\n')
        previous = newline
    pieces.append(body[previous:])
    question = ('\nThree reference codes appear above. Reply with only those three codes, '
                'in order, separated by single spaces. Do not explain.\n')
    return ''.join(pieces) + question


def run_context(context):
    profile = context['profile']
    workload = _workload_object(profile, 'context')
    unknown = set(workload) - {'rungs', 'output_tokens', 'headroom_tokens', 'max_context',
                               'retrieval', 'retrieval_rungs', 'retrieval_values', 'fixture',
                               'growth_occupancy', 'over_limit', 'chars_per_token', 'variant',
                               'prompt_tolerance', 'retrieval_max_tokens'}
    _require(not unknown, 'model profile workloads.context has unsupported fields: '
             + ', '.join(sorted(unknown)))
    output_tokens = _positive_int(workload.get('output_tokens', 64),
                                  'model profile workloads.context.output_tokens')
    headroom = workload.get('headroom_tokens', 512)
    _require(type(headroom) is int and headroom >= 0,
             'model profile workloads.context.headroom_tokens must be a nonnegative integer')
    rungs = workload.get('rungs', [65536, 98304, 131072, 196608, 262144])
    _require(isinstance(rungs, list) and rungs, 'model profile workloads.context.rungs must be nonempty')
    rungs = sorted({_positive_int(item, 'context rung') for item in rungs})
    base_variant = normalize_variant(workload.get('variant'), 'context')
    base_ctx = effective_context_size(profile, base_variant)
    max_context = workload.get('max_context', base_ctx)
    _positive_int(max_context, 'model profile workloads.context.max_context')
    fixture_name = workload.get('fixture', 'prose')
    _require(isinstance(fixture_name, str), 'model profile workloads.context.fixture must be a string')
    fixture = resolve_fixture(profile, fixture_name)
    add_fixture_identity(context['report'], fixture)
    chars_per_token = workload.get('chars_per_token', 4.0)
    _require(finite(chars_per_token) and chars_per_token > 0,
             'model profile workloads.context.chars_per_token must be positive')
    tolerance = workload.get('prompt_tolerance', 0.35)
    _require(finite(tolerance) and 0 <= tolerance < 1,
             'model profile workloads.context.prompt_tolerance must be in [0, 1)')
    retrieval = workload.get('retrieval', True)
    _require(isinstance(retrieval, bool), 'model profile workloads.context.retrieval must be a boolean')
    retrieval_values = workload.get('retrieval_values', list(DEFAULT_RETRIEVAL_VALUES))
    _require(isinstance(retrieval_values, list) and len(retrieval_values) == 3
             and all(isinstance(item, str) and item for item in retrieval_values),
             'model profile workloads.context.retrieval_values must be three nonempty strings')
    retrieval_max = _positive_int(workload.get('retrieval_max_tokens', 48),
                                  'model profile workloads.context.retrieval_max_tokens')
    retrieval_rungs = workload.get('retrieval_rungs', rungs)
    _require(isinstance(retrieval_rungs, list), 'model profile workloads.context.retrieval_rungs must be an array')
    retrieval_rungs = {_positive_int(item, 'context retrieval rung') for item in retrieval_rungs}
    skip = context['skip']
    alias = profile['alias']
    ladder_failed = None

    for index, rung in enumerate(rungs):
        ctx_size = rung + output_tokens + headroom
        validation_name = f'context/{rung}/validation'
        retrieval_name = f'context/{rung}/retrieval'
        if rung > max_context:
            for name, kind in ((validation_name, 'validation'), (retrieval_name, 'retrieval')):
                if name not in skip:
                    record_case(context, skipped_case(name, 'context',
                                                      {'rung': rung, 'kind': kind, 'ctx_size': ctx_size},
                                                      f'exceeds configured max_context {max_context}'))
            continue
        if ladder_failed is not None:
            for name, kind in ((validation_name, 'validation'), (retrieval_name, 'retrieval')):
                if name not in skip:
                    record_case(context, skipped_case(name, 'context',
                                                      {'rung': rung, 'kind': kind, 'ctx_size': ctx_size},
                                                      f'skipped after the {ladder_failed} rung failed'))
            continue
        if validation_name in skip and (not retrieval or retrieval_name in skip):
            continue
        near_boundary = rung >= max_context
        safety = 0.95 if fixture.get('tokens') is None else 1.0
        try:
            prompt, expected_prompt, prompt_source = build_prompt(fixture, rung, chars_per_token,
                                                                  safety=safety)
        except ExperimentError as error:
            record_case(context, skipped_case(validation_name, 'context',
                                              {'rung': rung, 'kind': 'validation', 'ctx_size': ctx_size},
                                              str(error)))
            ladder_failed = rung
            continue
        variant = merge_variant(base_variant, {'args': {'ctx-size': ctx_size}})
        validation = None
        if validation_name not in skip:
            expected = {'expected_prompt': expected_prompt, 'requested_tokens': output_tokens,
                        'cache_zero': True, 'require_positive_speed': True}
            if expected_prompt is None:
                expected['prompt_range'] = (int(rung * (1 - tolerance)), int(rung * (1 + tolerance)))
            request = {'path': '/v1/completions',
                       'payload': completion_payload(alias, prompt, output_tokens, stream=False,
                                                     cache_prompt=False),
                       'stream': False, 'expected': expected,
                       'warmup': warmup_completion(alias)}
            spec = {'name': validation_name, 'suite': 'context',
                    'workload': {'rung': rung, 'kind': 'validation', 'ctx_size': ctx_size,
                                 'prompt_source': prompt_source},
                    'variant': variant, 'request': request, 'repetitions': 1}
            validation = single_case(spec, context, index * 3)
            if near_boundary:
                validation['notes'].append('rung equals the configured max_context')
            record_case(context, validation)
            if validation['outcome'] != 'pass':
                ladder_failed = rung
        if retrieval and retrieval_name not in skip and (validation is None or validation['outcome'] == 'pass') \
                and rung in retrieval_rungs:
            try:
                retrieval_prompt = build_retrieval_prompt(fixture, rung, retrieval_values,
                                                          chars_per_token)
            except ExperimentError as error:
                record_case(context, skipped_case(retrieval_name, 'context',
                                                  {'rung': rung, 'kind': 'retrieval', 'ctx_size': ctx_size},
                                                  str(error)))
                continue
            request = {'path': '/v1/completions',
                       'payload': completion_payload(alias, retrieval_prompt, retrieval_max,
                                                     stream=False, cache_prompt=False,
                                                     ignore_eos=False),
                       'stream': False,
                       'expected': {'cache_zero': True, 'require_content': True,
                                    'require_positive_speed': True},
                       'warmup': warmup_completion(alias)}
            spec = {'name': retrieval_name, 'suite': 'context',
                    'workload': {'rung': rung, 'kind': 'retrieval', 'ctx_size': ctx_size},
                    'variant': variant, 'request': request, 'repetitions': 1,
                    'retrieval': {'values': retrieval_values}}
            case = single_case(spec, context, index * 3 + 1)
            record_case(context, case)
        elif retrieval and retrieval_name not in skip and rung in retrieval_rungs:
            record_case(context, skipped_case(retrieval_name, 'context',
                                              {'rung': rung, 'kind': 'retrieval', 'ctx_size': ctx_size},
                                              'skipped after the validation case failed'))

    growth_occupancy = workload.get('growth_occupancy', min(65536, max_context // 2))
    _positive_int(growth_occupancy, 'model profile workloads.context.growth_occupancy')
    growth_ctx = min(max_context, growth_occupancy * 2)
    growth_name = f'context/{growth_occupancy}/kv-growth'
    if growth_name not in skip:
        if growth_ctx <= growth_occupancy + output_tokens + headroom:
            record_case(context, skipped_case(growth_name, 'context',
                                              {'occupancy': growth_occupancy, 'ctx_size': growth_ctx},
                                              'max_context is too small for a KV growth boundary case'))
        else:
            safety = 0.9 if fixture.get('tokens') is None else 1.0
            try:
                prompt, expected_prompt, prompt_source = build_prompt(
                    fixture, growth_occupancy, chars_per_token, safety=safety)
            except ExperimentError as error:
                record_case(context, skipped_case(growth_name, 'context',
                                                  {'occupancy': growth_occupancy, 'ctx_size': growth_ctx},
                                                  str(error)))
                prompt = None
            if prompt is None:
                pass
            else:
                expected = {'expected_prompt': expected_prompt, 'requested_tokens': output_tokens,
                            'cache_zero': True, 'require_positive_speed': True}
                if expected_prompt is None:
                    expected['prompt_range'] = (int(growth_occupancy * (1 - tolerance)),
                                                int(growth_occupancy * (1 + tolerance)))
                request = {'path': '/v1/completions',
                           'payload': completion_payload(alias, prompt, output_tokens, stream=False,
                                                         cache_prompt=False),
                           'stream': False, 'expected': expected,
                           'warmup': warmup_completion(alias)}
                spec = {'name': growth_name, 'suite': 'context',
                        'workload': {'occupancy': growth_occupancy, 'kind': 'kv-growth',
                                     'ctx_size': growth_ctx, 'prompt_source': prompt_source},
                        'variant': merge_variant(base_variant, {'args': {'ctx-size': growth_ctx}}),
                        'request': request, 'repetitions': 1}
                case = single_case(spec, context, len(rungs) * 3 + 2)
                events = case.get('io', {}).get('kv_growth_events', []) if isinstance(case.get('io'), dict) else []
                growth_count = case.get('io', {}).get('kv_growth_count', len(events))
                case.setdefault('notes', []).append(f"KV growth events observed: {growth_count}")
                if not growth_count:
                    case['notes'].append('no KV growth event appeared in the captured worker diagnostics')
                record_case(context, case)

    if workload.get('over_limit', True) and 'context/over-limit' not in skip:
        ctx_size = max_context
        over_target = ctx_size + 1024
        safety = 1.0
        try:
            prompt, _, prompt_source = build_prompt(fixture, over_target, chars_per_token, safety=safety)
        except ExperimentError as error:
            record_case(context, skipped_case('context/over-limit', 'context',
                                              {'kind': 'over-limit', 'ctx_size': ctx_size},
                                              str(error)))
            prompt = None

        def over_limit(data, sampler):
            payload = completion_payload(alias, prompt, 8, stream=False, cache_prompt=False)
            status, _ = post_raw(context['port'], '/v1/completions', payload,
                                 profile['timeouts']['request'])
            data['http_status'] = status
            if status == 200:
                raise CountMismatch('over-limit request unexpectedly succeeded')
            if status < 400:
                raise CountMismatch(f'over-limit request returned unexpected HTTP {status}')
            followup = run_measurement(context['port'], '/v1/completions',
                                       completion_payload(alias, 'Reply with the word OK.', 4,
                                                          stream=False, cache_prompt=False,
                                                          ignore_eos=False),
                                       profile['timeouts']['request'], False,
                                       {'cache_zero': True, 'require_content': True})
            data['runs'] = [summarize_run(followup)]
            data['resources'] = [sampler.snapshot()]
            data['measurements'] = aggregate_runs(data['runs'], data['resources'])
            data['notes'].append('server accepted a normal request after the rejected over-limit request')

        if prompt is not None:
            spec = {'name': 'context/over-limit', 'suite': 'context',
                    'workload': {'kind': 'over-limit', 'ctx_size': ctx_size,
                                 'requested_prompt_tokens': over_target, 'prompt_source': prompt_source},
                    'variant': merge_variant(base_variant, {'args': {'ctx-size': ctx_size}}),
                    'custom': over_limit}
            record_case(context, single_case(spec, context, len(rungs) * 3 + 3))


# --- conversation suite ----------------------------------------------------


DEFAULT_CONVERSATION_SYSTEM = (
    'You are a careful coding assistant working in a Python repository. '
    'Answer concisely and keep changes small.')
DEFAULT_CONVERSATION_PREFIX = (
    'We are adding a retry helper to benchmarks/run.py. The helper must validate '
    'its inputs, use the standard library only, and avoid changing the community '
    'benchmark report format. Explain the test you would add first.')
DEFAULT_CONVERSATION_TURNS = (
    'Now add cancellation cleanup for a request that is still streaming.',
    'Now add a timeout path and make sure the owned server is stopped.',
    'Now describe how you would compare two saved reports without rerunning them.',
)


def run_conversation_variant(context, checkpoint, workload):
    profile = context['profile']
    alias = profile['alias']
    variant = merge_variant(normalize_variant(workload.get('variant'), 'conversation'),
                            {'args': {'ctx-checkpoints': checkpoint}})
    config_path = Path(context['tempdir']) / f'conversation-config-{checkpoint}.json'
    log_path = Path(context['tempdir']) / f'conversation-{checkpoint}.log'
    config = materialize_config(profile, variant, context['port'], config_path)
    system = workload.get('system', DEFAULT_CONVERSATION_SYSTEM)
    prefix = workload.get('prefix', DEFAULT_CONVERSATION_PREFIX)
    turns = workload.get('turns', list(DEFAULT_CONVERSATION_TURNS))
    _require(isinstance(system, str) and system, 'model profile workloads.conversation.system must be a string')
    _require(isinstance(prefix, str) and prefix, 'model profile workloads.conversation.prefix must be a string')
    _require(isinstance(turns, list) and turns and all(isinstance(item, str) and item for item in turns),
             'model profile workloads.conversation.turns must be a nonempty array of strings')
    max_tokens = _positive_int(workload.get('max_tokens', 32),
                               'model profile workloads.conversation.max_tokens')
    skip = context['skip']
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': prefix}]
    names = [f'conversation/checkpoints-{checkpoint}/turn-{index + 1}/cached'
             for index in range(len(turns))]
    names += [f'conversation/checkpoints-{checkpoint}/final/cached',
              f'conversation/checkpoints-{checkpoint}/final/fresh']
    if all(name in skip for name in names):
        return

    previous_io = {'runtime_read_bytes': 0, 'decode_read_bytes': 0, 'prefill_read_bytes': 0,
                   'cache_misses': 0}

    def run_turn(data, cache_prompt, expected, case_name, workload_entry):
        offset = _log_offset(log_path)
        memory_before = capture_memory_state()
        payload = chat_payload(alias, messages, max_tokens, stream=False,
                               cache_prompt=cache_prompt)
        measurement = run_measurement(context['port'], '/v1/chat/completions', payload,
                                      profile['timeouts']['request'], False, expected)
        memory_after = capture_memory_state()
        data['runs'] = [summarize_run(measurement)]
        sampler.sample_footprint()
        data['resources'] = [sampler.snapshot()]
        data['measurements'] = aggregate_runs(data['runs'], data['resources'])
        data['memory'] = {'before': memory_before, 'after': memory_after,
                          'swap_delta_bytes': _swap_delta(memory_before, memory_after)}
        data['measurements']['peak_memory_pressure_level'] = sampler.peak_pressure_level
        note_memory_pressure(data, profile, memory_before, memory_after)
        log_text, _ = read_log_since(log_path, offset)
        diagnostics = parse_diagnostics(log_text, data['measurements'].get('predicted_n'))
        if not str(diagnostics.get('io_stats_source', '')).startswith('request-summary'):
            for key in ('runtime_read_bytes', 'decode_read_bytes', 'prefill_read_bytes',
                        'lookahead_read_bytes', 'cached_copy_bytes', 'cache_misses'):
                current = diagnostics.get(key)
                previous = previous_io.get(key, 0)
                if finite(current) and current >= previous:
                    diagnostics[key] = current - previous
                    previous_io[key] = current
        metric = decode_expert_bytes_per_token(diagnostics, data['measurements'].get('predicted_n'))
        if metric is not None:
            diagnostics['expert_bytes_per_generated_token'] = metric
        data['io'] = diagnostics
        cache_n = data['measurements'].get('cache_n')
        data['notes'].append(f'cache_n={cache_n}')
        if cache_prompt and not cache_n:
            data['notes'].append('no prompt-cache reuse: hybrid/recurrent state forces full re-processing')
        sampler.reset()

    with experiment_server(context['binary'], config_path, context['port'], log_path,
                           startup_timeout=profile['timeouts']['startup'],
                           cleanup_timeout=profile['timeouts']['cleanup']) as server:
        started_info = {'router_startup_ms': server['router_startup_ms'],
                        'worker_startup_ms': None}
        sampler = ResourceSampler(server['router_pid'], log_path).start()
        try:
            try:
                warmed = run_warmup(context['port'], '/v1/chat/completions', warmup_chat(alias),
                                    profile['timeouts']['request'])
                started_info['worker_startup_ms'] = max(
                    0.0, warmed['wall_ms'] - warmed['timings']['prompt_ms'] - warmed['timings']['predicted_ms'])
                sampler.reset()
                failed = False
            except (ExperimentError, OSError, ValueError, http.client.HTTPException) as error:
                if f'conversation/checkpoints-{checkpoint}/warmup' not in skip:
                    record_case(context, _case(f'conversation/checkpoints-{checkpoint}/warmup',
                                               'conversation', {'checkpoints': checkpoint},
                                               outcome='failed', reasons=[str(error)]))
                for name in names:
                    if name not in skip:
                        record_case(context, skipped_case(name, 'conversation',
                                                          {'checkpoints': checkpoint},
                                                          'conversation warmup failed'))
                return
            for index, turn in enumerate(turns):
                messages.append({'role': 'user', 'content': turn})
                name = names[index]
                if failed:
                    if name not in skip:
                        record_case(context, skipped_case(name, 'conversation',
                                                          {'turn': index + 1, 'cache_prompt': True,
                                                           'checkpoints': checkpoint},
                                                          'skipped after an earlier conversation turn failed'))
                    continue
                expected = {'cache_zero': False, 'require_content': True,
                            'require_positive_speed': True}
                case = collect_case(
                    name, 'conversation',
                    {'turn': index + 1, 'cache_prompt': True, 'checkpoints': checkpoint,
                     'max_tokens': max_tokens},
                    lambda data, turn_index=index: run_turn(data, True, expected, name,
                                                            {'turn': turn_index + 1}),
                    on_interrupt=context['on_interrupt'])
                case['config'] = config
                case['server'] = dict(started_info)
                if case['outcome'] != 'pass':
                    failed = True
                record_case(context, case)
            for cache_prompt, suffix in ((True, 'cached'), (False, 'fresh')):
                name = f'conversation/checkpoints-{checkpoint}/final/{suffix}'
                if failed:
                    if name not in skip:
                        record_case(context, skipped_case(name, 'conversation',
                                                          {'cache_prompt': cache_prompt,
                                                           'checkpoints': checkpoint},
                                                          'skipped after an earlier conversation turn failed'))
                    continue
                expected = {'cache_zero': not cache_prompt, 'require_content': True,
                            'require_positive_speed': True}
                case = collect_case(
                    name, 'conversation',
                    {'conversation': 'final', 'cache_prompt': cache_prompt,
                     'checkpoints': checkpoint, 'max_tokens': max_tokens},
                    lambda data, cached=cache_prompt: run_turn(data, cached, expected, name, {}),
                    on_interrupt=context['on_interrupt'])
                case['config'] = config
                case['server'] = dict(started_info)
                if case['outcome'] != 'pass':
                    failed = True
                if cache_prompt and isinstance(case.get('measurements'), dict):
                    case['notes'].append('cached continuation of the same conversation')
                if not cache_prompt and isinstance(case.get('measurements'), dict):
                    case['notes'].append('fresh evaluation of the same conversation')
                record_case(context, case)
        finally:
            sampler.stop()


def run_conversation(context):
    profile = context['profile']
    workload = _workload_object(profile, 'conversation')
    unknown = set(workload) - {'system', 'prefix', 'turns', 'max_tokens', 'checkpoints',
                               'variant'}
    _require(not unknown, 'model profile workloads.conversation has unsupported fields: '
             + ', '.join(sorted(unknown)))
    checkpoints = workload.get('checkpoints', [1, 0])
    _require(isinstance(checkpoints, list) and checkpoints
             and all(type(item) is int and item >= 0 for item in checkpoints),
             'model profile workloads.conversation.checkpoints must be an array of nonnegative integers')
    for checkpoint in checkpoints:
        run_conversation_variant(context, checkpoint, workload)


def _log_offset(path):
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


# --- report comparison -----------------------------------------------------

MATCH_FIELDS = ('kind', 'fixture', 'occupancy', 'requested_tokens', 'cache_prompt',
                'ctx_size', 'checkpoints', 'stream', 'turn', 'conversation', 'real_model',
                'prompt_source')
COMPARE_METRICS = ('prefill_tokens_per_second', 'decode_tokens_per_second',
                   'prompt_ms', 'predicted_ms', 'ttft_ms', 'inter_token_ms',
                   'e2e_ms', 'wall_ms', 'peak_worker_rss_bytes',
                   'peak_worker_physical_footprint_bytes', 'peak_memory_pressure_level',
                   'swap_delta_bytes', 'expert_bytes_per_generated_token', 'cache_n',
                   'draft_acceptance_rate')


def load_experiment_report(path):
    path = Path(path)
    report = read_json_file(path, 'experiment report')
    if report.get('protocol') != EXPERIMENT_PROTOCOL:
        raise ValueError(f'{path.name} is not a {EXPERIMENT_PROTOCOL} report')
    if report.get('schema_version') != 1:
        raise ValueError(f'{path.name} has an unsupported schema_version')
    if not isinstance(report.get('cases'), list):
        raise ValueError(f'{path.name} has no cases array')
    for case in report['cases']:
        if not isinstance(case, dict) or not isinstance(case.get('name'), str):
            raise ValueError(f'{path.name} contains an invalid case entry')
    return report


def case_match_key(case):
    workload = case.get('workload') if isinstance(case.get('workload'), dict) else {}
    fields = [(key, workload[key]) for key in MATCH_FIELDS if key in workload]
    return json.dumps(fields, sort_keys=True) if fields else case.get('name')


def group_cases(report):
    grouped = {}
    for case in report['cases']:
        grouped.setdefault(case_match_key(case), []).append(case)
    return grouped


def index_cases(grouped, name_keys):
    """Index cases, using names only for workloads that collide in either report.

    The same workload can appear once in one report and several times in the
    other. Deciding per workload across both reports keeps the shared case
    comparable while preserving the distinct variants.
    """
    indexed = {}
    for key, cases in grouped.items():
        if key not in name_keys:
            indexed[key] = cases[0]
            continue
        seen = {}
        for case in cases:
            name = case['name']
            count = seen.get(name, 0)
            seen[name] = count + 1
            suffix = name if count == 0 else f'{name}#{count}'
            indexed[f'{key}\x00{suffix}'] = case
    return indexed


def case_metrics(case):
    measurements = case.get('measurements') if isinstance(case.get('measurements'), dict) else {}
    result = {key: measurements.get(key) for key in COMPARE_METRICS}
    memory = case.get('memory') if isinstance(case.get('memory'), dict) else {}
    if result.get('swap_delta_bytes') is None:
        result['swap_delta_bytes'] = memory.get('swap_delta_bytes')
    diagnostics = case.get('io') if isinstance(case.get('io'), dict) else {}
    if result.get('expert_bytes_per_generated_token') is None:
        result['expert_bytes_per_generated_token'] = diagnostics.get('expert_bytes_per_generated_token')
    return {key: value for key, value in result.items() if finite(value)}


def _outcome(case):
    outcome = case.get('outcome', 'failed')
    return outcome if outcome in OUTCOMES else 'failed'


def compare_experiment_reports(report_a, report_b):
    alias_a = (report_a.get('model') or {}).get('alias')
    alias_b = (report_b.get('model') or {}).get('alias')
    groups_a = group_cases(report_a)
    groups_b = group_cases(report_b)
    name_keys = {key for key in set(groups_a) | set(groups_b)
                 if len(groups_a.get(key, [])) > 1 or len(groups_b.get(key, [])) > 1}
    cases_a = index_cases(groups_a, name_keys)
    cases_b = index_cases(groups_b, name_keys)
    entries = []
    for key in sorted(set(cases_a) | set(cases_b)):
        case_a = cases_a.get(key)
        case_b = cases_b.get(key)
        if case_a is None:
            entries.append({'case': case_b['name'], 'status': 'only_in_b',
                            'outcomes': {'b': _outcome(case_b)},
                            'reasons': ['case is absent from the first report']})
            continue
        if case_b is None:
            entries.append({'case': case_a['name'], 'status': 'only_in_a',
                            'outcomes': {'a': _outcome(case_a)},
                            'reasons': ['case is absent from the second report']})
            continue
        outcome_a = _outcome(case_a)
        outcome_b = _outcome(case_b)
        entry = {'case': case_a['name'], 'status': 'matched',
                 'outcomes': {'a': outcome_a, 'b': outcome_b}, 'reasons': []}
        if outcome_a == 'unsupported' and outcome_b == 'unsupported':
            entry['status'] = 'skipped'
            entry['reasons'].append('both reports skipped this case')
        elif outcome_a == 'unsupported' or outcome_b == 'unsupported':
            if outcome_a == 'pass' or outcome_b == 'pass':
                entry['status'] = 'skipped'
                entry['reasons'].append('one report skipped this case')
            else:
                entry['status'] = 'failed'
                entry['reasons'].append(f'outcome_a={outcome_a}, outcome_b={outcome_b}')
        elif outcome_a != 'pass' or outcome_b != 'pass':
            entry['status'] = 'failed'
            entry['reasons'].append(f'outcome_a={outcome_a}, outcome_b={outcome_b}')
        elif alias_a != alias_b:
            entry['status'] = 'incomparable'
            entry['reasons'].append(f'model aliases differ: {alias_a} vs {alias_b}')
        else:
            metrics_a = case_metrics(case_a)
            metrics_b = case_metrics(case_b)
            compared = {}
            for metric in COMPARE_METRICS:
                first = metrics_a.get(metric)
                second = metrics_b.get(metric)
                if first is None or second is None:
                    continue
                delta = second - first
                percent = (delta / abs(first) * 100.0) if first != 0 else None
                compared[metric] = {'a': first, 'b': second, 'delta': delta, 'percent': percent}
            entry['metrics'] = compared
            if not compared:
                entry['status'] = 'incomparable'
                entry['reasons'].append('no comparable numeric measurements')
        entries.append(entry)
    summary = {'matched': 0, 'failed': 0, 'skipped': 0, 'incomparable': 0,
               'only_in_a': 0, 'only_in_b': 0}
    for entry in entries:
        summary[entry['status']] = summary.get(entry['status'], 0) + 1
    return {'schema_version': 1, 'protocol': COMPARISON_PROTOCOL,
            'created_at': now_iso(),
            'reports': {
                'a': {'path': None, 'alias': alias_a, 'suite': report_a.get('suite'),
                      'created_at': report_a.get('created_at'),
                      'git_revision': (report_a.get('environment') or {}).get('git_revision')},
                'b': {'path': None, 'alias': alias_b, 'suite': report_b.get('suite'),
                      'created_at': report_b.get('created_at'),
                      'git_revision': (report_b.get('environment') or {}).get('git_revision')}},
            'summary': summary, 'cases': entries}


def _metric_line(name, values):
    first, second = values['a'], values['b']
    delta = values['delta']
    percent = values.get('percent')
    suffix = f' ({percent:+.1f}%)' if finite(percent) else ''
    return f'  {name}: {first:.4g} -> {second:.4g}  ({delta:+.4g}){suffix}'


def print_comparison(result, path_a, path_b):
    reports = result['reports']
    print('Experiment comparison')
    print(f"  A: {Path(path_a).name}  alias={reports['a']['alias']}  suite={reports['a']['suite']}")
    print(f"  B: {Path(path_b).name}  alias={reports['b']['alias']}  suite={reports['b']['suite']}")
    summary = result['summary']
    print('  cases: ' + ', '.join(f'{key}={value}' for key, value in summary.items()))
    for entry in result['cases']:
        status = entry['status']
        print(f"\n{entry['case']}  [{status}]")
        if entry.get('outcomes'):
            print('  outcomes: ' + ', '.join(f'{key}={value}' for key, value in entry['outcomes'].items()))
        for reason in entry.get('reasons', []):
            print(f'  reason: {reason}')
        for metric, values in entry.get('metrics', {}).items():
            print(_metric_line(metric, values))


def compare_command(args):
    report_a = load_experiment_report(args.compare[0])
    report_b = load_experiment_report(args.compare[1])
    result = compare_experiment_reports(report_a, report_b)
    result['reports']['a']['path'] = str(Path(args.compare[0]).resolve())
    result['reports']['b']['path'] = str(Path(args.compare[1]).resolve())
    print_comparison(result, args.compare[0], args.compare[1])
    if args.output_dir is not None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        path = write_json_unique(Path(args.output_dir), f'comparison-{stamp}', result)
        print(f'Comparison written to {path}')
    return 0


# --- experiment entry point ------------------------------------------------


def run_experiment(args, suite):
    if args.profile is not None:
        profile = load_profile(args.profile, suite)
    else:
        if suite != 'smoke':
            raise ValueError('--profile is required for the performance, context, and conversation suites')
        if args.config is None:
            raise ValueError('the smoke suite requires --profile or --config')
        profile = load_config_profile(args.config)
    args.binary = str(resolve_executable(args.binary))
    with tempfile.TemporaryDirectory(prefix='moeshift-experiment-') as temporary:
        tempdir = Path(temporary)
        path, report = start_experiment_report(args, suite, profile)
        skip = {case['name'] for case in report['cases'] if case.get('outcome') == 'pass'} \
            if args.resume else set()

        def append(case):
            append_case(report, path, case)

        def interrupted(case):
            append_case(report, path, case)

        context = {'profile': profile, 'binary': args.binary, 'port': args.port,
                   'tempdir': tempdir, 'report': report, 'report_path': path,
                   'skip': skip, 'append': append, 'on_interrupt': interrupted,
                   'repetitions': args.repetitions, 'finalists': args.finalists}
        try:
            if suite == 'smoke':
                run_smoke(context)
            elif suite == 'performance':
                run_performance(context)
            elif suite == 'context':
                run_context(context)
            elif suite == 'conversation':
                run_conversation(context)
            else:
                raise ValueError(f'unknown suite: {suite}')
        except KeyboardInterrupt:
            report['error'] = 'interrupted'
            finalize_report(report, path, False)
            print('Experiment interrupted; partial report kept in the output directory.', file=sys.stderr)
            return 130
        except Exception as error:  # keep the CLI free of tracebacks
            report['error'] = f'{error.__class__.__name__}: {error}'
            finalize_report(report, path, False)
            print(f'Experiment failed: {error}', file=sys.stderr)
            return 1
        finalize_report(report, path, True)
        outcomes = report['summary'].get('outcomes', {})
        print('Experiment complete: ' + ', '.join(f'{key}={value}' for key, value in sorted(outcomes.items())))
        print(f'Report: {path}')
        failed = any(outcome not in ('pass', 'unsupported') for outcome in outcomes)
        return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='moeshift', help='MoEShift executable (default: moeshift on PATH)')
    parser.add_argument('--config', help='Optional MoEShift JSON configuration; otherwise normal discovery applies')
    parser.add_argument('--port', type=int, default=8080, help='Local server port (default: 8080)')
    parser.add_argument('--output', type=Path, default=PAYLOADS / 'benchmark-results.json')
    parser.add_argument('--suite', choices=SUITES,
                        help='Run an opt-in local experiment suite instead of the community benchmark')
    parser.add_argument('--profile', type=Path, help='Model profile JSON for an experiment suite')
    parser.add_argument('--output-dir', type=Path,
                        help='Directory for experiment reports; never overwrites a report')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('REPORT_A', 'REPORT_B'),
                        help='Compare two saved experiment reports without running a model')
    parser.add_argument('--repetitions', type=int,
                        help='Measured repetitions per performance case (default: profile or 3)')
    parser.add_argument('--finalists', action='store_true',
                        help='Use the finalist output length in the performance suite')
    parser.add_argument('--resume', action='store_true',
                        help='Resume passed cases from the newest matching report in --output-dir')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if args.compare is not None and args.suite is not None:
        parser.error('--compare and --suite cannot be combined')
    if args.suite is None and args.compare is None:
        if args.repetitions is not None or args.finalists or args.resume:
            parser.error('--repetitions, --finalists, and --resume require --suite')
    if args.suite is not None:
        if args.output_dir is None:
            parser.error('--suite requires --output-dir')
        if args.profile is None and not (args.suite == 'smoke' and args.config is not None):
            parser.error('--suite requires --profile (smoke also accepts --config)')
        if args.finalists and args.suite != 'performance':
            parser.error('--finalists is only valid with --suite performance')
        if args.repetitions is not None and not 1 <= args.repetitions <= 20:
            parser.error('--repetitions must be between 1 and 20')
        if args.resume and args.output_dir is None:
            parser.error('--resume requires --output-dir')

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if args.compare is not None:
        try:
            return compare_command(args)
        except (OSError, ValueError, http.client.HTTPException) as error:
            print(f'Comparison failed: {error}', file=sys.stderr)
            return 1
    if args.suite is not None:
        try:
            return run_experiment(args, args.suite)
        except KeyboardInterrupt:
            print('Experiment interrupted; no new report was written.', file=sys.stderr)
            return 130
        except (OSError, ValueError, http.client.HTTPException) as error:
            print(f'Experiment failed: {error}', file=sys.stderr)
            return 1
    try:
        run(args)
    except KeyboardInterrupt:
        print('Benchmark interrupted; no report was written.', file=sys.stderr)
        return 130
    except (OSError, ValueError, http.client.HTTPException) as error:
        # HTTP error bodies may contain private paths: never print or save them.
        print(f'Benchmark failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
