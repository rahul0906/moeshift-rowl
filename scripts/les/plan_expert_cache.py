#!/usr/bin/env python3
"""Plan per-layer decode windows and a prewarm table from an LLAMA_MOE_SWEEP trace.

The trace has one line per MoE layer per decode step:

    L<layer> E:<real experts> P:<predicted experts>

Prefill seed lines record the last prompt token's experts:

    P<layer> E:<experts>

Both subcommands are pure standard library and need no model files:

    plan_expert_cache.py windows --trace sweep.txt --budget 2048
    plan_expert_cache.py prewarm --trace sweep.txt --per-layer 24

Layer indices are 0-based and, on the supported all-MoE models, are the same
indices LLAMA_MOE_LAYER_WINDOWS expects.  An experts manifest.json is optional
and is matched by each entry's `layer` field.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

LAYER_LINE = re.compile(r'^L(\d+)\s+E:(.*?)(?:\s+P:(.*))?$')
PREFILL_LINE = re.compile(r'^P(\d+)\s+E:(.*)$')


class PlannerError(Exception):
    """Invalid arguments or input; main() reports it and exits non-zero."""


class Trace:
    """Decode expert steps and prefill seeds, grouped by layer and kept in order."""

    def __init__(self) -> None:
        self.layers: Dict[int, List[List[int]]] = {}
        self.prefill: Dict[int, List[List[int]]] = {}


class LayerCurve:
    """Exact LRU miss counts for one layer at any capacity, plus a byte weight.

    Distances are positions in the LRU stack: an access that was last seen after
    `d` distinct experts misses in a cache of capacity `c` iff `d >= c`.  A first
    use is always a compulsory miss.  One pass therefore yields the whole curve.
    """

    def __init__(self, steps: Sequence[Sequence[int]], weight: float) -> None:
        stack: List[int] = []
        histogram: Dict[int, int] = defaultdict(int)
        compulsory = 0
        total = 0
        for experts in steps:
            for expert in experts:
                total += 1
                try:
                    distance = stack.index(expert)
                except ValueError:
                    compulsory += 1
                    stack.insert(0, expert)
                else:
                    histogram[distance] += 1
                    stack.pop(distance)
                    stack.insert(0, expert)
        self.histogram = histogram
        self.compulsory = compulsory
        self.total = total
        self.weight = weight
        self._misses: Dict[int, int] = {}

    def misses(self, capacity: int) -> int:
        if capacity in self._misses:
            return self._misses[capacity]
        if capacity <= 0:
            count = self.total
        else:
            count = self.compulsory + sum(
                occurrences for distance, occurrences in self.histogram.items()
                if distance >= capacity)
        self._misses[capacity] = count
        return count

    def saved(self, capacity: int) -> float:
        """Bytes not read compared with a cache of capacity zero."""
        return (self.total - self.misses(capacity)) * self.weight


def parse_expert_ids(value: str) -> List[int]:
    ids: List[int] = []
    for token in value.split(','):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f'invalid expert id {token!r}')
        ids.append(int(token))
    return list(dict.fromkeys(ids))   # a step uses a set; duplicates are not extra reads


def parse_trace(path: Path) -> Trace:
    trace = Trace()

    def malformed(location: str, text: str, detail: str) -> PlannerError:
        return PlannerError(
            f'{location}: malformed layer line {text!r}: {detail}; expected '
            "'L<layer> E:<ids> [P:<ids>]' or 'P<layer> E:<ids>'")

    try:
        with path.open('r', encoding='utf-8') as stream:
            for line_number, raw in enumerate(stream, 1):
                text = raw.strip()
                if not text or text.startswith('#'):
                    continue
                location = f'{path}:{line_number}'
                match = LAYER_LINE.match(text)
                if match:
                    layer = int(match.group(1))
                    try:
                        ids = parse_expert_ids(match.group(2))
                    except ValueError as error:
                        raise malformed(location, text, str(error)) from error
                    trace.layers.setdefault(layer, []).append(ids)
                    continue
                match = PREFILL_LINE.match(text)
                if match:
                    layer = int(match.group(1))
                    try:
                        ids = parse_expert_ids(match.group(2))
                    except ValueError as error:
                        raise malformed(location, text, str(error)) from error
                    trace.prefill.setdefault(layer, []).append(ids)
                    continue
                raise malformed(
                    location, text,
                    'unrecognised line; comments must start with #')
    except (OSError, UnicodeError) as error:
        raise PlannerError(f'cannot read trace {path}: {error}') from error
    return trace


def load_expert_weights(directory: Path) -> Dict[int, float]:
    path = directory / 'manifest.json'
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError) as error:
        raise PlannerError(f'cannot read experts manifest {path}: {error}') from error
    except json.JSONDecodeError as error:
        raise PlannerError(f'invalid JSON in experts manifest {path}: {error}') from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get('entries'), list):
        raise PlannerError(f'{path}: expected an object with an "entries" list')
    weights: Dict[int, float] = defaultdict(float)
    for index, entry in enumerate(manifest['entries']):
        if not isinstance(entry, dict):
            raise PlannerError(f'{path}: entry {index} is not an object')
        layer = entry.get('layer')
        size = entry.get('bytes_per_expert')
        if type(layer) is not int or layer < 0:
            raise PlannerError(f'{path}: entry {index} has an invalid "layer"')
        if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
            raise PlannerError(f'{path}: entry {index} has an invalid "bytes_per_expert"')
        weights[layer] += float(size)
    return dict(weights)


def validate_width_options(min_width: int, max_width: int, step: int,
                           current_width: Optional[int], budget: Optional[int]) -> None:
    if min_width < 0:
        raise PlannerError('--min-width must not be negative')
    if max_width < 0:
        raise PlannerError('--max-width must not be negative')
    if step < 1:
        raise PlannerError('--step must be at least 1')
    if min_width > max_width:
        raise PlannerError(
            f'--min-width {min_width} is greater than --max-width {max_width}')
    if current_width is not None and current_width < 0:
        raise PlannerError('--current-width must not be negative')
    if budget is not None and budget < 0:
        raise PlannerError('--budget must not be negative')


def allocate(curves: Dict[int, LayerCurve], layers: Sequence[int], budget: int,
             min_width: int, max_width: int, step: int) -> Dict[int, int]:
    """Greedy marginal-gain allocation; ties go to the lowest layer index."""
    widths = {layer: min_width for layer in layers}
    remaining = budget - min_width * len(layers)
    while remaining > 0:
        best: Optional[Tuple[float, int, int]] = None   # rate, layer, increment
        for layer in layers:
            width = widths[layer]
            if width >= max_width:
                continue
            increment = min(step, max_width - width)
            if increment > remaining:
                continue
            gain = (curves[layer].saved(width + increment)
                    - curves[layer].saved(width))
            rate = gain / increment
            if best is None or rate > best[0]:
                best = (rate, layer, increment)
        if best is None:
            break
        _, layer, increment = best
        widths[layer] += increment
        remaining -= increment
    return widths


def write_output(text: str, output: Optional[Path]) -> None:
    if output is None:
        sys.stdout.write(text)
        return
    try:
        output.write_text(text, encoding='utf-8')
    except OSError as error:
        raise PlannerError(f'cannot write {output}: {error}') from error


def run_windows(args: argparse.Namespace) -> int:
    validate_width_options(args.min_width, args.max_width, args.step,
                           args.current_width, args.budget)
    trace = parse_trace(args.trace)
    layers = sorted(trace.layers)
    if not layers:
        raise PlannerError(
            f'{args.trace}: no decode lines (L<layer> E:<ids>) found; '
            'windows needs a decode trace')

    weights: Dict[int, float] = {}
    if args.experts_dir is not None:
        weights = load_expert_weights(args.experts_dir)
        missing = [layer for layer in layers if layer not in weights]
        if missing:
            shown = ', '.join(str(layer) for layer in missing[:8])
            suffix = ', ...' if len(missing) > 8 else ''
            print(f'warning: no manifest entry for layer(s) {shown}{suffix}; '
                  'using byte weight 1.0', file=sys.stderr)

    if args.budget is None:
        if args.current_width is None:
            raise PlannerError('provide --budget, or --current-width to derive it')
        budget = args.current_width * len(layers)
        baseline = args.current_width
    else:
        budget = args.budget
        # Without an explicit baseline, compare with the same budget spread evenly.
        baseline = (args.current_width if args.current_width is not None
                    else budget // len(layers))

    minimum = args.min_width * len(layers)
    if budget < minimum:
        raise PlannerError(
            f'--budget {budget} is smaller than {len(layers)} layers x '
            f'{args.min_width} = {minimum}')

    curves = {layer: LayerCurve(trace.layers[layer], weights.get(layer, 1.0))
              for layer in layers}
    widths = allocate(curves, layers, budget, args.min_width, args.max_width, args.step)

    steps = max(len(trace.layers[layer]) for layer in layers)
    used = sum(widths.values())
    uniform_misses = sum(curve.misses(baseline) * curve.weight
                         for curve in curves.values())
    allocated_misses = sum(curves[layer].misses(width) * curves[layer].weight
                           for layer, width in widths.items())
    if uniform_misses > 0:
        reduction = f'{100.0 * (uniform_misses - allocated_misses) / uniform_misses:.1f}%'
    else:
        reduction = 'n/a'
    print(f'windows: layers={len(layers)} steps={steps} budget={budget} used={used} '
          f'uniform={baseline} miss_bytes={uniform_misses:.0f}->{allocated_misses:.0f} '
          f'reduction={reduction}', file=sys.stderr)

    text = ','.join(f'{layer}:{widths[layer]}' for layer in layers) + '\n'
    write_output(text, args.output)
    return 0


def run_prewarm(args: argparse.Namespace) -> int:
    if args.per_layer < 0:
        raise PlannerError('--per-layer must not be negative')
    trace = parse_trace(args.trace)
    recorded = set(trace.layers)
    if args.include_prefill:
        recorded |= set(trace.prefill)
    if not recorded:
        hint = ('' if args.include_prefill
                else ' (prefill seed lines need --include-prefill)')
        raise PlannerError(f'{args.trace}: no expert lines found{hint}')

    counts: Dict[int, Counter] = defaultdict(Counter)
    for layer, steps in trace.layers.items():
        for experts in steps:
            counts[layer].update(experts)
    if args.include_prefill:
        for layer, seeds in trace.prefill.items():
            for experts in seeds:
                counts[layer].update(experts)

    lines: List[str] = []
    # LLAMA_MOE_PREWARM reads one non-empty line per layer: its parser skips
    # blank and comment lines without consuming a layer index.  A blank
    # placeholder would silently shift every later layer, so reject gaps.
    for layer in range(max(recorded) + 1):
        if not counts[layer]:
            raise PlannerError(
                f'layer {layer} has no experts to prewarm; LLAMA_MOE_PREWARM needs '
                'one non-empty line per layer, so a missing layer would shift the rest')
        ranked = sorted(counts[layer].items(), key=lambda item: (-item[1], item[0]))
        chosen = [str(expert) for expert, _ in ranked[:args.per_layer]]
        lines.append(','.join(chosen))
    write_output('\n'.join(lines) + '\n', args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    formatter = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(
        prog='plan_expert_cache.py',
        description='Plan LLAMA_MOE_LAYER_WINDOWS and LLAMA_MOE_PREWARM from a '
                    'routing sweep trace.',
        epilog="Trace lines: 'L<layer> E:<real experts> P:<predicted experts>' "
               "and prefill seeds 'P<layer> E:<experts>'; '#' starts a comment.")
    subparsers = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')

    windows = subparsers.add_parser(
        'windows',
        help='solve per-layer decode window widths for a total slot budget',
        description='Replay exact LRU misses per layer and allocate a slot budget '
                    'by greedy marginal byte savings.',
        formatter_class=formatter)
    windows.add_argument('--trace', required=True, type=Path,
                         help='LLAMA_MOE_SWEEP trace to read')
    windows.add_argument('--experts-dir', type=Path,
                         help='directory containing manifest.json for byte weights')
    windows.add_argument('--min-width', type=int, default=8,
                         help='width every layer starts at')
    windows.add_argument('--max-width', type=int, default=512,
                         help='per-layer width cap')
    windows.add_argument('--step', type=int, default=8,
                         help='slots added per allocation step')
    windows.add_argument('--budget', type=int,
                         help='total slots across layers; default is '
                              '--current-width x number of layers')
    windows.add_argument('--current-width', type=int,
                         help='uniform width to compare against and, when '
                              '--budget is omitted, to derive the budget')
    windows.add_argument('--output', type=Path,
                         help='write the LLAMA_MOE_LAYER_WINDOWS value here instead '
                              'of stdout')
    windows.set_defaults(func=run_windows)

    prewarm = subparsers.add_parser(
        'prewarm',
        help='emit the most frequent experts per layer as LLAMA_MOE_PREWARM',
        description='Rank expert ids by decode frequency per layer and write one '
                    'comma-separated line per layer.',
        formatter_class=formatter)
    prewarm.add_argument('--trace', required=True, type=Path,
                         help='LLAMA_MOE_SWEEP trace to read')
    prewarm.add_argument('--per-layer', type=int, default=24,
                         help='maximum experts listed per layer')
    prewarm.add_argument('--include-prefill', action='store_true',
                         help='also count P<layer> E: prefill seed lines')
    prewarm.add_argument('--output', type=Path,
                         help='write the LLAMA_MOE_PREWARM table here instead of stdout')
    prewarm.set_defaults(func=run_prewarm)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except PlannerError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
