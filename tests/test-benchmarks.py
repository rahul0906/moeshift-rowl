#!/usr/bin/env python3
"""Benchmark runner checks with a local fake MoEShift process; no model needed."""

import http.server
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'benchmarks/run.py'


def fake_server():
    args = sys.argv
    config = json.loads(Path(args[args.index('--config') + 1]).read_text())
    port = int(args[args.index('--port') + 1])
    experiment = config.get('_fake') if isinstance(config.get('_fake'), dict) else None
    alias = next(iter(config.get('models', {})), 'fake')
    calls = 0

    def event(value):
        with open(config['events'], 'a') as output:
            output.write(json.dumps(value) + '\n')

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, value, status=200):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                event({'cancelled': True})

        def do_GET(self):
            if experiment is not None and self.path == '/v1/models':
                self.send_json({'object': 'list', 'data': [
                    {'id': name, 'object': 'model', 'owned_by': 'local', 'created': 0}
                    for name in config.get('models', {})]})
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            nonlocal calls
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls += 1
            event({'request': body, 'call': calls})
            if experiment is None:
                if config.get('mode') == 'slow':
                    time.sleep(60)
                if config.get('mode') == 'http-error':
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'/Users/private-user/secret-model')
                    return
                timings = dict(cache_n=0, prompt_n=60, prompt_ms=100 * calls,
                               prompt_per_second=600 / calls, predicted_n=512,
                               predicted_ms=1000 * calls, predicted_per_second=512 / calls)
                if config.get('mode') == 'early-stop':
                    timings['predicted_n'] = 64
                if config.get('mode') == 'cached':
                    timings['cache_n'] = 5
                if config.get('mode') == 'invalid':
                    timings['predicted_per_second'] = None
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({
                    'timings': timings, 'usage': {'prompt_tokens': 60, 'completion_tokens': timings['predicted_n']},
                    'choices': [{'finish_reason': 'stop' if config.get('mode') == 'early-stop' else 'length', 'message': {'content': 'private-user'}}],
                    'system_fingerprint': '/Users/private-user/build',
                }).encode())
                return

            if experiment.get('mode') == 'slow':
                time.sleep(float(experiment.get('timeout_seconds', 30)))
            if experiment.get('mode') == 'timeout' or calls in experiment.get('timeout_calls', []):
                time.sleep(float(experiment.get('timeout_seconds', 3)))
            prompt_tokens = 1
            prompt = body.get('prompt')
            if isinstance(prompt, list):
                prompt_tokens = len(prompt)
            elif isinstance(prompt, str):
                prompt_tokens = max(1, len(prompt) // 4)
            elif isinstance(body.get('messages'), list):
                chars = sum(len(str(item.get('content', ''))) for item in body['messages']
                            if isinstance(item, dict))
                prompt_tokens = max(1, chars // 4)
            ctx_size = experiment.get('ctx_size')
            if ctx_size is None:
                ctx_size = config.get('models', {}).get(alias, {}).get('args', {}).get('ctx-size', 4096)
            threshold = experiment.get('timeout_prompt_tokens_over')
            if threshold is not None and prompt_tokens > threshold:
                time.sleep(float(experiment.get('timeout_seconds', 3)))
            if prompt_tokens > ctx_size:
                event({'rejected_over_limit': prompt_tokens})
                self.send_json({'error': {'message': 'prompt exceeds context', 'code': 400}}, status=400)
                return
            max_tokens = int(body.get('max_tokens', body.get('n_predict', 16)))
            predicted = min(int(experiment.get('predicted_n', max_tokens)), max_tokens)
            cache_n = 0
            if experiment.get('cache_after_first') and body.get('cache_prompt') and calls > 1:
                cache_n = min(5, max(0, prompt_tokens - 1))
            if experiment.get('cache_n') is not None:
                cache_n = int(experiment['cache_n'])
            processed = max(1, prompt_tokens - cache_n)
            processed += int(experiment.get('prompt_n_delta', 0))
            total_prompt = processed + cache_n
            timings = dict(cache_n=cache_n, prompt_n=processed, prompt_ms=100,
                           prompt_per_second=processed * 10.0, predicted_n=predicted,
                           predicted_ms=max(1, predicted * 20),
                           predicted_per_second=predicted * 1000.0 / max(1, predicted * 20))
            usage = {'prompt_tokens': total_prompt, 'completion_tokens': predicted}
            content = experiment.get('reply', 'deterministic local reply')
            finish = experiment.get('finish_reason')
            if finish is None:
                finish = 'length' if body.get('ignore_eos') or predicted == max_tokens else 'stop'
            chat = self.path == '/v1/chat/completions'
            if not body.get('stream'):
                choice = ({'index': 0, 'finish_reason': finish,
                           'message': {'role': 'assistant', 'content': content}}
                          if chat else {'index': 0, 'finish_reason': finish, 'text': content})
                self.send_json({'choices': [choice], 'timings': timings, 'usage': usage,
                                'model': alias})
                fake_diagnostics()
                return

            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True

            def write_chunk(payload):
                try:
                    self.wfile.write(payload)
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    event({'cancelled': True})
                    return False

            def content_event(piece, final=False):
                if chat:
                    choice = {'index': 0, 'delta': {} if final else {'content': piece},
                              'finish_reason': finish if final else None}
                else:
                    choice = {'index': 0, 'text': '' if final else piece,
                              'finish_reason': finish if final else None}
                value = {'choices': [choice]}
                if final:
                    value['timings'] = timings
                    value['usage'] = usage
                return ('data: ' + json.dumps(value) + '\n\n').encode()

            midpoint = max(1, len(content) // 2)
            for index, piece in enumerate((content[:midpoint], content[midpoint:])):
                if not piece:
                    continue
                payload = content_event(piece)
                split = max(1, len(payload) // 2)
                if not write_chunk(payload[:split]):
                    return
                time.sleep(0.05)
                if not write_chunk(payload[split:]):
                    return
            if not write_chunk(content_event('', final=True)):
                return
            if not experiment.get('omit_done') and not write_chunk(b'data: [DONE]\n\n'):
                return
            fake_diagnostics()

    def fake_diagnostics():
        lookup = experiment.get('lookahead_mib', 0.0) if experiment else 0.0
        read_mib = 6.0 + float(lookup)
        print('[moeshift] KV grow [rung]: full-estimate=64.00 MiB allocated=32.00 MiB '
              'cells=128/256 (KV backend buffers, not process RSS)', file=sys.stderr, flush=True)
        print('[moeshift] decode #32 tok=1 used=8 layers=24 unique/l=4 miss=2 hit=6 '
              'pack=24/24 nth=4 pread_wall=4ms pread_sum=8ms bytes=4.0MiB par=2.00 '
              'io=100MiB/s readall=4.0MiB calls=8 realio=100MiB/s span=1 pmgmt=0.1ms '
              'pfskip=0 pfwait=1/2.5ms pfread=2 pfpub=2 pfhit=1 pfpredict=2 pevsave=0 '
              'pevforced=0 pfcached=0 usedpf=1 runs=2 avg_run=2.0 max_run=4 zerocopy=100%',
              file=sys.stderr, flush=True)
        print('[moeshift] total[decode]: miss=2 bytes=4.0 MiB pread=8ms',
              file=sys.stderr, flush=True)
        print('[moeshift] total[final]: miss=3 bytes=6.0 MiB pread=12ms',
              file=sys.stderr, flush=True)
        print('moeshift: request-summary prompt_n=8 generated_n=4 process_ms=1.0 '
              'readids_ms=0.1 install_ms=0.5 writeids_ms=0.1 miss=3 read_mib=%.1f unique=32 '
              'prefetch_read=2 prefetch_published=2 prefetch_used=1 prefetch_wait=1 '
              'prefetch_wait_ms=2.5 prefetch_skipped=0 lookahead_read_mib=%.1f '
              'decode_miss=2 decode_read_mib=4.0 '
              'decode_cached_mib=1.0 prefill_miss=1 prefill_read_mib=2.0 '
              'prefill_cached_mib=0.5 kv_grow_events=1 kv_grow_ms=3.0 '
              'scratch_peak_mib=12.0' % (read_mib, float(lookup)), file=sys.stderr, flush=True)

    def stop(*_):
        event({'stopped': os.getpid()})
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    event({'started': os.getpid()})
    if config.get('mode') == 'exit':
        return
    if experiment is not None:
        print(f'moeshift: loading {alias} (pid {os.getpid()})', file=sys.stderr, flush=True)
    with http.server.HTTPServer(('127.0.0.1', port), Handler) as server:
        server.serve_forever(poll_interval=0.05)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='benchmark test ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.events = self.directory / 'events.jsonl'
        self.config = self.directory / 'config.json'
        self.config.write_text(json.dumps({'events': str(self.events)}))
        self.binary = self.directory / 'fake moeshift'
        self.binary.write_text(
            f'#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, "--fake-server")\n'
            f'runpy.run_path({str(Path(__file__).resolve())!r}, run_name="__main__")\n')
        self.binary.chmod(0o755)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.output = self.directory / 'report.json'

    def command(self):
        return [sys.executable, str(RUNNER), '--binary', str(self.binary),
                '--config', str(self.config), '--port', str(self.port), '--output', str(self.output)]

    def run_benchmark(self):
        return subprocess.run(self.command(), capture_output=True, text=True, timeout=20)

    def read_events(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    def test_sequence_medians_and_privacy(self):
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        self.assertEqual(set(report), {'schema_version', 'protocol', 'benchmarks'})
        self.assertNotIn('private-user', self.output.read_text())
        self.assertNotIn(str(self.directory), self.output.read_text())
        self.assertEqual([item['name'] for item in report['benchmarks']], ['short', 'long'])
        for item in report['benchmarks']:
            self.assertEqual(len(item['runs']), 3)
            self.assertEqual(item['warmup']['timings']['prompt_ms'], 100)
            self.assertEqual(item['median']['prompt_ms'], 300)
            self.assertEqual(item['median']['predicted_ms'], 3000)
            self.assertEqual(item['median']['inference_ms'], 3300)
            self.assertEqual(len(item['payload_sha256']), 64)
        events = self.read_events()
        self.assertEqual(len([e for e in events if 'started' in e]), 2)
        self.assertEqual(len([e for e in events if 'stopped' in e]), 2)
        requests = [e['request'] for e in events if 'request' in e]
        self.assertEqual(len(requests), 8)
        for index, name in enumerate(('short', 'long')):
            payload = json.loads((ROOT / f'benchmarks/{name}.json').read_text())
            self.assertEqual(requests[index * 4:(index + 1) * 4], [payload] * 4)
            self.assertEqual(payload['max_tokens'], 512)
            self.assertFalse(payload['cache_prompt'])
            self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])

    def test_failures_stop_owned_server_without_uploading_errors(self):
        for mode in ('http-error', 'cached', 'invalid'):
            with self.subTest(mode=mode):
                self.config.write_text(json.dumps({'events': str(self.events), 'mode': mode}))
                result = self.run_benchmark()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())
                self.assertNotIn('private-user', result.stderr)
                self.assertIn('stopped', self.read_events()[-1])

    def test_occupied_port_is_untouched(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', self.port))
            sock.listen()
            result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.events.exists())
        self.assertFalse(self.output.exists())

    def test_early_completion_keeps_actual_counts(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'early-stop'}))
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        for benchmark in report['benchmarks']:
            for run in [benchmark['warmup']] + benchmark['runs']:
                self.assertEqual(run['usage']['completion_tokens'], 64)
                self.assertEqual(run['timings']['predicted_n'], 64)
                self.assertEqual(run['finish_reason'], 'stop')

    def test_early_server_exit_fails_without_report(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'exit'}))
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exited before becoming ready', result.stderr)
        self.assertFalse(self.output.exists())

    def test_interrupt_stops_server_without_report(self):
        self.config.write_text(json.dumps({'events': str(self.events), 'mode': 'slow'}))
        process = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10
            while not self.events.exists() or not any('request' in e for e in self.read_events()):
                self.assertLess(time.monotonic(), deadline, 'Runner did not send a request')
                time.sleep(0.05)
            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 130, stderr)
            self.assertIn('stopped', self.read_events()[-1])
            self.assertFalse(self.output.exists())
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=15)

    def test_existing_output_is_not_overwritten(self):
        self.output.write_text('keep this')
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(), 'keep this')
        self.assertFalse(self.events.exists())


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='benchmark experiment ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.events = self.directory / 'events.jsonl'
        self.config = self.directory / 'config.json'
        self.model = self.directory / 'model.gguf'
        self.model.write_bytes(b'fake-gguf')
        self.binary = self.directory / 'fake moeshift'
        self.binary.write_text(
            f'#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, "--fake-server")\n'
            f'runpy.run_path({str(Path(__file__).resolve())!r}, run_name="__main__")\n')
        self.binary.chmod(0o755)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.output_dir = self.directory / 'reports'
        self.profile = self.directory / 'profile.json'
        self.config.write_text(json.dumps({'events': str(self.events)}))

    def write_config(self, fake):
        fake = dict(fake)
        fake.setdefault('events', str(self.events))
        self.config.write_text(json.dumps({
            'host': '127.0.0.1', 'port': 8080, 'check-updates': False,
            'events': str(self.events),
            'models': {'fake': {
                'args': {'model': str(self.model), 'alias': 'fake',
                         'ctx-size': 65536, 'threads': 2},
                'env': {'LLAMA_MOE_QUIET': 0}}},
            '_fake': fake,
        }))

    def write_profile(self, workloads, fixtures=None, timeouts=None, model=None):
        data = {'schema_version': 1,
                'model': model or {'alias': 'fake', 'config': str(self.config),
                                   'gguf': str(self.model)},
                'fixtures': fixtures or {},
                'workloads': workloads}
        if timeouts is not None:
            data['timeouts'] = timeouts
        self.profile.write_text(json.dumps(data))

    def command(self, suite, extra=()):
        return [sys.executable, str(RUNNER), '--binary', str(self.binary),
                '--suite', suite, '--profile', str(self.profile),
                '--port', str(self.port), '--output-dir', str(self.output_dir), *extra]

    def run_suite(self, suite, extra=(), timeout=40):
        return subprocess.run(self.command(suite, extra), capture_output=True, text=True,
                              timeout=timeout)

    def reports(self):
        return sorted(self.output_dir.glob('experiment-*.json'))

    def latest_report(self):
        reports = self.reports()
        self.assertTrue(reports, 'no experiment report was written')
        return json.loads(reports[-1].read_text())

    def read_events(self):
        if not self.events.exists():
            return []
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    def outcomes(self, report):
        return {case['name']: case['outcome'] for case in report['cases']}

    def test_smoke_suite(self):
        self.write_config({'reply': 'READY'})
        self.write_profile({'smoke': {'prompt': 'Say READY.', 'max_tokens': 4,
                                      'recovery_timeout': 3}})
        result = self.run_suite('smoke')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        self.assertEqual(report['schema_version'], 1)
        self.assertEqual(report['protocol'], 'moeshift-experiment-v1')
        self.assertTrue(report['complete'])
        outcomes = self.outcomes(report)
        for name in ('smoke/startup', 'smoke/models', 'smoke/warmup',
                     'smoke/completion/deterministic', 'smoke/chat',
                     'smoke/completion/sse', 'smoke/cancellation/recovery',
                     'smoke/model/tiny'):
            self.assertEqual(outcomes.get(name), 'pass', name)
        self.assertNotIn('private-user', json.dumps(report))
        cancel_case = next(case for case in report['cases']
                           if case['name'] == 'smoke/cancellation/recovery')
        self.assertTrue(cancel_case['extra']['recovered'])
        self.assertGreaterEqual(cancel_case['extra']['recovery_attempts'], 1)
        events = self.read_events()
        self.assertTrue(any(event.get('cancelled') for event in events))
        self.assertTrue(any(event.get('request', {}).get('stream') for event in events))

    def test_smoke_suite_without_profile(self):
        self.write_config({'reply': 'READY'})
        command = [sys.executable, str(RUNNER), '--binary', str(self.binary),
                   '--config', str(self.config), '--suite', 'smoke',
                   '--port', str(self.port), '--output-dir', str(self.output_dir)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        self.assertEqual(report['model']['alias'], 'fake')
        self.assertEqual(self.outcomes(report).get('smoke/model/tiny'), 'unsupported')

    def test_performance_counts_fixture_hash_and_diagnostics(self):
        self.write_config({'reply': 'OK'})
        self.write_profile(
            {'performance': {'cases': [{'fixture': 'exact', 'occupancy': 8,
                                        'requested_tokens': 4}], 'repetitions': 2}},
            fixtures={'exact': {'tokens': list(range(16))}})
        result = self.run_suite('performance', extra=['--repetitions', '2'])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        case = report['cases'][0]
        self.assertEqual(case['outcome'], 'pass')
        measurements = case['measurements']
        self.assertEqual(measurements['prompt_n'], 8)
        self.assertEqual(measurements['cache_n'], 0)
        self.assertEqual(measurements['predicted_n'], 4)
        self.assertGreater(measurements['prefill_tokens_per_second'], 0)
        self.assertGreater(measurements['decode_tokens_per_second'], 0)
        self.assertGreater(measurements['ttft_ms'], 0)
        self.assertEqual(len(case['runs']), 2)
        self.assertEqual(len(report['model']['fixtures']['exact']['tokens_sha256']), 64)
        diagnostics = case['io']
        self.assertEqual(diagnostics['runtime_read_bytes'], 6 * 1024 * 1024)
        self.assertEqual(diagnostics['decode_read_bytes'], 4 * 1024 * 1024)
        self.assertGreater(diagnostics['expert_bytes_per_generated_token'], 0)
        self.assertGreaterEqual(len(diagnostics['kv_growth_events']), 1)
        self.assertEqual(diagnostics['kv_growth_events'][0]['allocated_mib'], 32.0)
        self.assertEqual(diagnostics['kv_growth_count'], 1)
        self.assertEqual(diagnostics['kv_growth_ms'], 3.0)
        self.assertEqual(diagnostics['cached_copy_bytes'], int(1.5 * 1024 * 1024))
        self.assertEqual(diagnostics['lookahead_read_bytes'], 0)
        self.assertAlmostEqual(diagnostics['demand_read_wait_ms'], 2.5)
        self.assertEqual(diagnostics['io_stats_source'], 'request-summary (per request)')
        self.assertEqual(diagnostics['scratch_peak_bytes'], 12 * 1024 * 1024)
        self.assertEqual(diagnostics['physical_ssd_bytes'], None)
        self.assertIn('git_revision', report['environment'])
        self.assertIn('effective', case['config'])

    def test_saved_token_array_file_is_sent_exactly(self):
        self.write_config({'reply': 'OK'})
        token_file = self.directory / 'tokens.json'
        token_file.write_text(json.dumps(list(range(16))))
        self.write_profile(
            {'performance': {'cases': [{'fixture': 'exact', 'occupancy': 8,
                                        'requested_tokens': 4}], 'repetitions': 1}},
            fixtures={'exact': {'tokens_path': str(token_file)}})
        result = self.run_suite('performance')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        case = report['cases'][0]
        self.assertEqual(case['measurements']['prompt_n'], 8)
        self.assertEqual(len(report['model']['fixtures']['exact']['tokens_sha256']), 64)
        requests = [event['request'] for event in self.read_events() if 'request' in event]
        self.assertEqual(requests[-1]['prompt'], list(range(8)))

    def test_count_mismatch_is_a_correctness_failure(self):
        self.write_config({'reply': 'OK', 'prompt_n_delta': 1})
        self.write_profile(
            {'performance': {'cases': [{'fixture': 'exact', 'occupancy': 8,
                                        'requested_tokens': 4}], 'repetitions': 1}},
            fixtures={'exact': {'tokens': list(range(16))}})
        result = self.run_suite('performance')
        self.assertEqual(result.returncode, 1)
        report = self.latest_report()
        case = report['cases'][0]
        self.assertEqual(case['outcome'], 'correctness_mismatch')
        self.assertTrue(any('expected 8' in reason for reason in case['reasons']))

    def test_timeout_keeps_partial_results_and_stops_owned_servers(self):
        self.write_config({'reply': 'OK', 'timeout_prompt_tokens_over': 32,
                           'timeout_seconds': 2})
        self.write_profile(
            {'performance': {'cases': [
                {'fixture': 'exact', 'occupancy': 64, 'requested_tokens': 4},
                {'fixture': 'exact', 'occupancy': 8, 'requested_tokens': 4}],
                'repetitions': 1}},
            fixtures={'exact': {'tokens': list(range(128))}},
            timeouts={'request': 0.5})
        result = self.run_suite('performance')
        self.assertEqual(result.returncode, 1)
        report = self.latest_report()
        outcomes = self.outcomes(report)
        self.assertEqual(list(outcomes.values()), ['timeout', 'pass'])
        self.assertTrue(report['complete'])
        events = self.read_events()
        self.assertEqual(len([event for event in events if 'started' in event]), 2)
        self.assertEqual(len([event for event in events if 'stopped' in event]), 2)

    def test_context_ladder_retrieval_and_over_limit(self):
        values = ['AAA-BBB-CCC', 'DDD-EEE-FFF', 'GGG-HHH-III']
        self.write_config({'reply': ' '.join(values)})
        prose = self.directory / 'prose.txt'
        prose.write_text('A deterministic local prose fixture for the context ladder. ' * 200)
        self.write_profile(
            {'context': {'rungs': [1024], 'max_context': 2048, 'output_tokens': 8,
                         'headroom_tokens': 128, 'retrieval_rungs': [1024],
                         'retrieval_values': values, 'growth_occupancy': 1024}},
            fixtures={'prose': {'path': str(prose)}})
        result = self.run_suite('context')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        outcomes = self.outcomes(report)
        self.assertEqual(outcomes['context/1024/validation'], 'pass')
        self.assertEqual(outcomes['context/1024/retrieval'], 'pass')
        self.assertEqual(outcomes['context/1024/kv-growth'], 'pass')
        self.assertEqual(outcomes['context/over-limit'], 'pass')
        retrieval = next(case for case in report['cases']
                         if case['name'] == 'context/1024/retrieval')
        self.assertTrue(retrieval['extra']['retrieval']['passed'])
        over = next(case for case in report['cases'] if case['name'] == 'context/over-limit')
        self.assertEqual(over['http_status'], 400)

    def test_context_retrieval_failure_is_reported(self):
        values = ['AAA-BBB-CCC', 'DDD-EEE-FFF', 'GGG-HHH-III']
        self.write_config({'reply': 'I cannot find those codes.'})
        prose = self.directory / 'prose.txt'
        prose.write_text('A deterministic local prose fixture. ' * 200)
        self.write_profile(
            {'context': {'rungs': [1024], 'max_context': 1024, 'output_tokens': 8,
                         'headroom_tokens': 128, 'retrieval_rungs': [1024],
                         'retrieval_values': values, 'growth_occupancy': 512,
                         'over_limit': False}},
            fixtures={'prose': {'path': str(prose)}})
        result = self.run_suite('context')
        self.assertEqual(result.returncode, 1)
        outcomes = self.outcomes(self.latest_report())
        self.assertEqual(outcomes['context/1024/validation'], 'pass')
        self.assertEqual(outcomes['context/1024/retrieval'], 'correctness_mismatch')

    def test_conversation_cache_and_fresh_variants(self):
        self.write_config({'reply': 'OK', 'cache_after_first': True, 'lookahead_mib': 0.5})
        self.write_profile(
            {'conversation': {'turns': ['first change', 'second change'],
                              'max_tokens': 4, 'checkpoints': [1]}})
        result = self.run_suite('conversation')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.latest_report()
        outcomes = self.outcomes(report)
        for name, outcome in outcomes.items():
            self.assertEqual(outcome, 'pass', name)
        cached = next(case for case in report['cases']
                      if case['name'] == 'conversation/checkpoints-1/final/cached')
        fresh = next(case for case in report['cases']
                     if case['name'] == 'conversation/checkpoints-1/final/fresh')
        self.assertEqual(cached['measurements']['cache_n'], 5)
        self.assertEqual(fresh['measurements']['cache_n'], 0)
        self.assertGreater(fresh['measurements']['prompt_n'], 0)
        predicted = cached['measurements']['predicted_n']
        self.assertAlmostEqual(cached['io']['expert_bytes_per_generated_token'],
                               (4.0 + 0.5) * 1024 * 1024 / predicted)

    def test_sse_parser_handles_split_chunks_and_done(self):
        spec = importlib.util.spec_from_file_location('benchmark_runner_sse', RUNNER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parser = module.SSEParser()
        events = []
        for chunk in (b'data: {"choices": [{"text": "he', b'llo"}]}\r\n\r\n',
                      b': keep-alive\r\n\r\n', b'data: [DONE]\r\n\r\n'):
            events.extend(parser.feed(chunk))
        self.assertEqual(events[0]['choices'][0]['text'], 'hello')
        self.assertEqual(events[1], 'done')
        parser = module.SSEParser()
        parser.feed(b'data: {"x": 1}')
        self.assertEqual(parser.finish(), [{'x': 1}])
        with self.assertRaises(ValueError) as caught:
            module.SSEParser().feed(b'data: not-json\n\n')
        self.assertNotIn('not-json', str(caught.exception))

    def test_diagnostics_separate_actual_reads_from_cached_copies(self):
        spec = importlib.util.spec_from_file_location('benchmark_runner_io', RUNNER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        line = ('moeshift: request-summary prompt_n=16 generated_n=2 process_ms=1.0 '
                'readids_ms=0.0 install_ms=0.0 writeids_ms=0.0 miss=3 read_mib=10.0 '
                'unique=8 prefetch_read=2 prefetch_published=2 prefetch_used=1 '
                'prefetch_wait=0 prefetch_wait_ms=0.0 prefetch_skipped=0 decode_miss=2 '
                'decode_read_mib=4.0 decode_cached_mib=1.0 prefill_miss=1 '
                'prefill_read_mib=3.0 prefill_cached_mib=0.5 kv_grow_events=0 '
                'kv_grow_ms=0.0 scratch_peak_mib=1.0')
        diagnostics = module.parse_diagnostics(line, predicted_n=2)
        self.assertEqual(diagnostics['runtime_read_bytes'], 10 * 1024 * 1024)
        self.assertEqual(diagnostics['decode_read_bytes'], 4 * 1024 * 1024)
        self.assertEqual(diagnostics['prefill_read_bytes'], 3 * 1024 * 1024)
        self.assertEqual(diagnostics['lookahead_read_bytes'], 3 * 1024 * 1024)
        self.assertEqual(diagnostics['cached_copy_bytes'], int(1.5 * 1024 * 1024))
        self.assertEqual(diagnostics['expert_bytes_per_generated_token'], 7 * 1024 * 1024 / 2)
        self.assertEqual(module.decode_expert_bytes_per_token(diagnostics, 2),
                         7 * 1024 * 1024 / 2)
        self.assertEqual(module.decode_expert_bytes_per_token(
            {'decode_read_bytes': 4 * 1024 * 1024, 'lookahead_read_bytes': 3 * 1024 * 1024,
             'expert_bytes_per_generated_token': None}, 2), 7 * 1024 * 1024 / 2)

    def test_interrupt_writes_interrupted_partial_report(self):
        self.write_config({'reply': 'OK', 'mode': 'slow'})
        self.write_profile(
            {'performance': {'cases': [{'fixture': 'exact', 'occupancy': 8,
                                        'requested_tokens': 4}], 'repetitions': 1}},
            fixtures={'exact': {'tokens': list(range(16))}},
            timeouts={'request': 30})
        process = subprocess.Popen(self.command('performance'),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10
            while not any('request' in event for event in self.read_events()):
                self.assertLess(time.monotonic(), deadline, 'runner sent no request')
                time.sleep(0.05)
            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 130, stderr)
            report = self.latest_report()
            self.assertFalse(report['complete'])
            self.assertEqual(self.outcomes(report).get('performance/exact/8/4'), 'interrupted')
            self.assertIn('stopped', self.read_events()[-1])
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=15)

    def test_reports_are_never_overwritten(self):
        self.write_config({'reply': 'READY'})
        self.write_profile({'smoke': {'max_tokens': 4, 'recovery_timeout': 3}})
        first = self.run_suite('smoke')
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_suite('smoke')
        self.assertEqual(second.returncode, 0, second.stderr)
        reports = self.reports()
        self.assertEqual(len(reports), 2)
        self.assertNotEqual(reports[0].name, reports[1].name)
        for path in reports:
            self.assertTrue(json.loads(path.read_text())['complete'])

    def test_profile_validation_is_clear(self):
        self.profile.write_text(json.dumps({'schema_version': 1}))
        result = self.run_suite('smoke')
        self.assertEqual(result.returncode, 1)
        self.assertIn('model profile requires a model object', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def make_report(self, alias, cases):
        return {'schema_version': 1, 'protocol': 'moeshift-experiment-v1',
                'suite': 'performance', 'created_at': '2026-01-01T00:00:00+00:00',
                'complete': True, 'model': {'alias': alias},
                'environment': {'git_revision': 'abc123'}, 'cases': cases}

    def make_case(self, name, workload, outcome='pass', measurements=None):
        return {'name': name, 'outcome': outcome, 'workload': workload,
                'measurements': measurements or {}, 'reasons': []}

    def test_sse_truncation_is_reported(self):
        self.write_config({'reply': 'READY', 'omit_done': True})
        self.write_profile({'smoke': {'prompt': 'Say READY.', 'max_tokens': 4,
                                      'recovery_timeout': 3}})
        result = self.run_suite('smoke')
        self.assertEqual(result.returncode, 1)
        outcomes = self.outcomes(self.latest_report())
        self.assertEqual(outcomes.get('smoke/completion/sse'), 'truncation')
        self.assertEqual(outcomes.get('smoke/chat'), 'pass')

    def test_resume_updates_the_matching_report(self):
        self.write_config({'reply': 'READY'})
        self.write_profile({'smoke': {'max_tokens': 4, 'recovery_timeout': 3}})
        first = self.run_suite('smoke')
        self.assertEqual(first.returncode, 0, first.stderr)
        reports = self.reports()
        self.assertEqual(len(reports), 1)
        before = json.loads(reports[0].read_text())
        second = self.run_suite('smoke', extra=['--resume'])
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(self.reports()), 1)
        after = json.loads(reports[0].read_text())
        self.assertEqual(after['resume_count'], before.get('resume_count', 0) + 1)
        self.assertEqual(self.outcomes(after), self.outcomes(before))
        self.assertTrue(after['complete'])

    def test_compare_reports_matched_incomparable_failed_and_skipped(self):
        workload = {'kind': 'completion', 'occupancy': 1024, 'cache_prompt': False}
        a_cases = [
            self.make_case('performance/a', workload,
                           measurements={'prefill_tokens_per_second': 100.0,
                                         'decode_tokens_per_second': 50.0,
                                         'peak_worker_rss_bytes': 1000.0}),
            self.make_case('performance/only-a', {'kind': 'completion', 'occupancy': 2048}),
            self.make_case('performance/failed',
                           {'kind': 'completion', 'occupancy': 4096}, outcome='timeout'),
            self.make_case('performance/skipped',
                           {'kind': 'completion', 'occupancy': 8192}, outcome='unsupported'),
        ]
        b_cases = [
            self.make_case('performance/a', workload,
                           measurements={'prefill_tokens_per_second': 110.0,
                                         'decode_tokens_per_second': 40.0,
                                         'peak_worker_rss_bytes': 800.0}),
            self.make_case('performance/only-b', {'kind': 'completion', 'occupancy': 16384}),
            self.make_case('performance/failed',
                           {'kind': 'completion', 'occupancy': 4096}),
            self.make_case('performance/skipped',
                           {'kind': 'completion', 'occupancy': 8192}, outcome='unsupported'),
        ]
        path_a = self.directory / 'a.json'
        path_b = self.directory / 'b.json'
        path_a.write_text(json.dumps(self.make_report('fake', a_cases)))
        path_b.write_text(json.dumps(self.make_report('fake', b_cases)))
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(path_a),
                                 str(path_b), '--output-dir', str(self.output_dir)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        for text in ('matched=1', 'failed=1', 'skipped=1', 'only_in_a=1', 'only_in_b=1',
                     '+10.0%', '-20.0%', 'performance/skipped  [skipped]'):
            self.assertIn(text, result.stdout)
        self.assertTrue(list(self.output_dir.glob('comparison-*.json')))

        path_b.write_text(json.dumps(self.make_report('other-model', b_cases)))
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(path_a),
                                 str(path_b)], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('incomparable=1', result.stdout)

    def test_compare_keeps_same_workload_variants(self):
        workload = {'kind': 'completion', 'occupancy': 1024, 'cache_prompt': False}
        a_cases = [
            self.make_case('performance/a/compact', workload,
                           measurements={'decode_tokens_per_second': 50.0}),
            self.make_case('performance/a/dense', workload,
                           measurements={'decode_tokens_per_second': 40.0}),
        ]
        b_cases = [
            self.make_case('performance/a/dense', workload,
                           measurements={'decode_tokens_per_second': 45.0}),
            self.make_case('performance/a/compact', workload,
                           measurements={'decode_tokens_per_second': 60.0}),
        ]
        path_a = self.directory / 'a.json'
        path_b = self.directory / 'b.json'
        path_a.write_text(json.dumps(self.make_report('fake', a_cases)))
        path_b.write_text(json.dumps(self.make_report('fake', b_cases)))
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(path_a),
                                 str(path_b), '--output-dir', str(self.output_dir)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('matched=2', result.stdout)
        comparison = json.loads(sorted(self.output_dir.glob('comparison-*.json'))[-1].read_text())
        names = {entry['case'] for entry in comparison['cases']}
        self.assertEqual(names, {'performance/a/compact', 'performance/a/dense'})

    def test_binary_default_is_resolved_from_path_end_to_end(self):
        self.write_config({'reply': 'READY'})
        self.write_profile({'smoke': {'max_tokens': 4, 'recovery_timeout': 3}})
        bindir = self.directory / 'bin'
        bindir.mkdir()
        executable = bindir / 'moeshift'
        executable.write_bytes(self.binary.read_bytes())
        executable.chmod(0o755)
        command = [sys.executable, str(RUNNER), '--suite', 'smoke',
                   '--profile', str(self.profile), '--port', str(self.port),
                   '--output-dir', str(self.output_dir), '--binary', 'moeshift']
        previous = os.environ.get('PATH', '')
        os.environ['PATH'] = str(bindir) + os.pathsep + previous
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=40)
        finally:
            os.environ['PATH'] = previous
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.latest_report()['complete'])

    def test_compare_shared_case_when_variant_counts_differ(self):
        workload = {'kind': 'completion', 'occupancy': 1024, 'cache_prompt': False}
        path_a = self.directory / 'a.json'
        path_b = self.directory / 'b.json'
        path_a.write_text(json.dumps(self.make_report('fake', [
            self.make_case('performance/a/compact', workload,
                           measurements={'decode_tokens_per_second': 50.0}),
            self.make_case('performance/a/dense', workload,
                           measurements={'decode_tokens_per_second': 40.0}),
        ])))
        path_b.write_text(json.dumps(self.make_report('fake', [
            self.make_case('performance/a/compact', workload,
                           measurements={'decode_tokens_per_second': 60.0}),
        ])))
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(path_a),
                                 str(path_b), '--output-dir', str(self.output_dir)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('matched=1', result.stdout)
        self.assertIn('only_in_a=1', result.stdout)
        comparison = json.loads(sorted(self.output_dir.glob('comparison-*.json'))[-1].read_text())
        statuses = {entry['case']: entry['status'] for entry in comparison['cases']}
        self.assertEqual(statuses, {'performance/a/compact': 'matched',
                                    'performance/a/dense': 'only_in_a'})

    def test_binary_is_resolved_from_path(self):
        spec = importlib.util.spec_from_file_location('benchmark_runner_path', RUNNER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        executable = self.directory / 'moeshift'
        executable.write_text('#!/bin/sh\nexit 0\n')
        executable.chmod(0o755)
        previous = os.environ.get('PATH', '')
        os.environ['PATH'] = str(self.directory) + os.pathsep + previous
        try:
            self.assertEqual(module.resolve_executable('moeshift'), executable.resolve())
        finally:
            os.environ['PATH'] = previous
        with self.assertRaises(ValueError):
            module.resolve_executable('definitely-not-a-moeshift-binary')

    def test_compare_rejects_unusable_reports(self):
        missing = self.directory / 'missing.json'
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(missing),
                                 str(missing)], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 1)
        self.assertIn('Comparison failed', result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        wrong = self.directory / 'wrong.json'
        wrong.write_text(json.dumps({'schema_version': 1, 'protocol': 'other', 'cases': []}))
        result = subprocess.run([sys.executable, str(RUNNER), '--compare', str(wrong),
                                 str(wrong)], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 1)
        self.assertIn('not a moeshift-experiment-v1 report', result.stderr)


if __name__ == '__main__':
    if '--fake-server' in sys.argv:
        fake_server()
    else:
        unittest.main()
