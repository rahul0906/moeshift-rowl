#!/usr/bin/env python3
"""Checks for the expert-cache planner; synthetic traces, no model needed."""

from collections import OrderedDict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PLANNER = ROOT / 'scripts/les/plan_expert_cache.py'


def lru_misses(steps, capacity):
    """Independent exact LRU replay, used to check the planner's curves."""
    cache = OrderedDict()
    misses = 0
    for experts in steps:
        for expert in experts:
            if expert in cache:
                cache.move_to_end(expert)
                continue
            misses += 1
            if capacity:
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[expert] = None
    return misses


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='les planner ')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.trace = self.directory / 'sweep.txt'

    def run_planner(self, *arguments):
        return subprocess.run([sys.executable, str(PLANNER), *arguments],
                              capture_output=True, text=True, timeout=30)

    def write_trace(self, lines):
        self.trace.write_text('\n'.join(lines) + '\n')

    def write_steps(self, steps):
        lines = ['# synthetic routing trace']
        for index in range(len(next(iter(steps.values())))):
            for layer in sorted(steps):
                lines.append(f'L{layer} E:' + ','.join(map(str, steps[layer][index])))
        self.write_trace(lines)

    def windows(self, *arguments):
        result = self.run_planner('windows', '--trace', str(self.trace), *arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    @staticmethod
    def parse_windows(text):
        pairs = []
        for item in text.strip().split(','):
            layer, width = item.split(':')
            pairs.append((int(layer), int(width)))
        return pairs

    def simple_steps(self):
        steps = {0: [], 1: []}
        for step in range(40):
            steps[0].append([step % 8, (step + 1) % 8])
            steps[1].append([step % 16, (step + 1) % 16])
        return steps

    def test_windows_format_and_budget(self):
        self.write_steps(self.simple_steps())
        result = self.windows('--min-width', '8', '--max-width', '32', '--step', '8',
                              '--budget', '48', '--current-width', '24')
        pairs = self.parse_windows(result.stdout)
        widths = dict(pairs)
        self.assertEqual([layer for layer, _ in pairs], [0, 1])
        self.assertEqual(sum(widths.values()), 48)
        for layer in (0, 1):
            self.assertGreaterEqual(widths[layer], 8)
            self.assertLessEqual(widths[layer], 32)
        self.assertTrue(result.stdout.endswith('\n'))
        self.assertNotIn(' ', result.stdout)
        self.assertIn('layers=2', result.stderr)
        self.assertIn('budget=48', result.stderr)
        self.assertIn('used=48', result.stderr)

    def test_windows_output_file(self):
        self.write_steps(self.simple_steps())
        output = self.directory / 'layer windows.txt'
        expected = self.windows('--budget', '32').stdout
        result = self.windows('--budget', '32', '--output', str(output))
        self.assertEqual(result.stdout, '')
        self.assertEqual(output.read_text(), expected)

    def test_windows_is_deterministic(self):
        self.write_steps(self.simple_steps())
        first = self.windows('--min-width', '8', '--max-width', '32', '--step', '8',
                             '--budget', '48')
        second = self.windows('--min-width', '8', '--max-width', '32', '--step', '8',
                              '--budget', '48')
        self.assertEqual(first.stdout, second.stdout)

    def test_skewed_allocation_beats_uniform(self):
        # Layer 0 reuses a small hot set; layer 1 scans 64 experts and gets no
        # hits below capacity 64.  Uniform width 8 cannot capture layer 0's
        # second reuse tier, the budgeted allocation can.
        steps = {0: [], 1: []}
        for step in range(400):
            steps[0].append([0, 1, 2, 3, 4 + (step // 20) % 12])
            block = step % 16
            steps[1].append([4 * block, 4 * block + 1, 4 * block + 2, 4 * block + 3])
        self.write_steps(steps)
        result = self.windows('--min-width', '8', '--max-width', '32', '--step', '8',
                              '--budget', '64', '--current-width', '8')
        widths = dict(self.parse_windows(result.stdout))
        self.assertEqual(sum(widths.values()), 64)
        uniform = sum(lru_misses(steps[layer], 8) for layer in steps)
        allocated = sum(lru_misses(steps[layer], widths[layer]) for layer in steps)
        self.assertLess(allocated, uniform)
        self.assertIn('reduction=', result.stderr)
        self.assertNotIn('reduction=n/a', result.stderr)

    def test_manifest_weights_steer_allocation(self):
        steps = {0: [], 1: []}
        for step in range(200):
            steps[0].append([step % 16])
            steps[1].append([step % 16])
        self.write_steps(steps)
        experts = self.directory / 'experts'
        experts.mkdir()
        # Layer 1 wins only if both of its entries are summed (60 + 60 > 100).
        (experts / 'manifest.json').write_text(json.dumps({'schema_version': 1, 'entries': [
            {'layer': 0, 'bytes_per_expert': 100},
            {'layer': 1, 'bytes_per_expert': 60},
            {'layer': 1, 'bytes_per_expert': 60},
        ]}))
        result = self.windows('--min-width', '8', '--max-width', '16', '--step', '8',
                              '--budget', '24', '--current-width', '8',
                              '--experts-dir', str(experts))
        widths = dict(self.parse_windows(result.stdout))
        self.assertEqual(widths, {0: 8, 1: 16})

    def test_prewarm_ranking_and_cap(self):
        self.write_trace(['L0 E:5,3', 'L0 E:5,1', 'L0 E:5,3',
                          'L1 E:7,2', 'L1 E:2', 'L1 E:7'])
        result = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ['5,3', '2,7'])
        capped = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '1')
        self.assertEqual(capped.returncode, 0, capped.stderr)
        self.assertEqual(capped.stdout.splitlines(), ['5', '2'])

    def test_prewarm_include_prefill(self):
        self.write_trace(['L0 E:1', 'L0 E:2', 'P0 E:2'])
        default = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '2')
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(default.stdout.splitlines(), ['1,2'])
        included = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '2',
                                    '--include-prefill')
        self.assertEqual(included.returncode, 0, included.stderr)
        self.assertEqual(included.stdout.splitlines(), ['2,1'])

    def test_prewarm_rejects_missing_layers(self):
        # The runtime skips blank/comment lines without consuming a layer, so a
        # table for layers {1, 2} cannot represent the absent layer 0.
        self.write_trace(['P1 E:4,9', 'P1 E:4', 'L2 E:7,2', 'L2 E:2', 'L2 E:7'])
        result = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '2',
                                  '--include-prefill')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('layer 0', result.stderr)
        self.assertIn('one non-empty line per layer', result.stderr)

    def test_malformed_trace_reports_line_number(self):
        self.write_trace(['L0 E:1,2', 'L1 E:1,x'])
        result = self.run_planner('windows', '--trace', str(self.trace), '--budget', '32')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(':2:', result.stderr)
        self.assertIn('malformed layer line', result.stderr)

    def test_unreadable_trace_exits_nonzero(self):
        missing = self.directory / 'missing sweep.txt'
        result = self.run_planner('prewarm', '--trace', str(missing))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('cannot read trace', result.stderr)
        self.assertIn(missing.name, result.stderr)

    def test_invalid_options_fail(self):
        self.write_steps(self.simple_steps())
        base = ['windows', '--trace', str(self.trace)]
        cases = [
            (['--min-width', '-1'], '--min-width'),
            (['--min-width', '16', '--max-width', '8'], 'greater than'),
            (['--budget', '8'], 'smaller than'),
            (['--min-width', '8'], 'provide --budget'),
            (['--step', '0', '--budget', '32'], '--step'),
        ]
        for extra, message in cases:
            with self.subTest(extra=extra):
                result = self.run_planner(*base, *extra)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
        negative = self.run_planner('prewarm', '--trace', str(self.trace), '--per-layer', '-1')
        self.assertNotEqual(negative.returncode, 0)
        self.assertIn('--per-layer', negative.stderr)


if __name__ == '__main__':
    unittest.main()
