#!/usr/bin/env python3
"""Measure the application after its production burst emitter finishes spawning."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile


def duration(value):
    ms = float(value)
    if not math.isfinite(ms) or ms < 0:
        raise ValueError(f'Invalid duration: {value}')
    return ms


def read_result(args, count, result_path, frame_path):
    with result_path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise RuntimeError(f'Incomplete benchmark in {result_path}')
    row = rows[0]
    if int(row['particles']) != count or int(row['frames']) != args.samples:
        raise RuntimeError(f'Unexpected benchmark population or sample count in {result_path}')
    result = {'particles': count, 'mean_ms': duration(row['total_ms']) / args.samples,
              'presentation': args.presentation, 'shuffle_storage': args.shuffle_storage,
              'packing': args.packing, 'warmup': args.warmup, 'samples': args.samples,
              'speed': args.speed, 'motion': args.motion}
    result['framebuffer_width'] = int(row['framebuffer_width'])
    result['framebuffer_height'] = int(row['framebuffer_height'])
    duration(row['mean_ms'])
    if min(result['framebuffer_width'], result['framebuffer_height']) <= 0:
        raise ValueError('Invalid framebuffer dimensions')
    times = []
    with frame_path.open() as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if int(row['sample']) != index:
                raise ValueError(f'Expected sample {index} in {frame_path}')
            times.append(duration(row['post_tick_ms']))
    times.sort()
    if len(times) != args.samples:
        raise RuntimeError(f'Incomplete frame timings: {frame_path}')
    result['post_tick_ms'] = {
        'p50': times[math.ceil(len(times) * .50) - 1],
        'p95': times[math.ceil(len(times) * .95) - 1],
        'p99': times[math.ceil(len(times) * .99) - 1],
        'max': times[-1],
        'over_60fps_budget': sum(t > 1000 / 60 for t in times),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path(__file__).resolve().parents[2] / 'build/bin/verlet_cuda')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--particles', type=int, nargs='+', default=[2000000, 3000000, 4000000])
    parser.add_argument('--speed', type=float, default=80.)
    parser.add_argument('--motion', choices=['linear', 'radial'], default='radial')
    parser.add_argument('--warmup', type=int, default=120)
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--presentation', choices=['visible', 'offscreen'], default='visible')
    parser.add_argument('--shuffle-storage', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--packing', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 1 or any(n < 1 for n in args.particles):
        parser.error('particle counts, warmup and samples must be positive')
    if args.warmup + args.samples + 1 >= 2**64 or any(n >= 2**32 for n in args.particles):
        parser.error('particle count or frame interval overflows')
    if not math.isfinite(args.speed) or not 0 <= args.speed <= 240:
        parser.error('speed must be finite and between 0 and 240')
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if len(set(args.particles)) != len(args.particles):
        parser.error('particle counts must be unique')
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        run_batch(args, binary, output, stage)
        for artifact in stage.iterdir():
            artifact.replace(output / artifact.name)


def run_batch(args, binary, output, stage):
    results = []
    for count in args.particles:
        name = str(count)
        result_path = stage / f'{name}.csv'
        frame_path = Path(str(result_path) + '.frames.csv')
        config = {
            'version': 2, 'presentation': args.presentation,
            'clock': {'mode': 'fixed', 'fps': 60},
            'exit': {'frame': args.warmup + args.samples + 1},
            'application': {'burst_benchmark': {
                'particles': count, 'warmup': args.warmup, 'samples': args.samples,
                'shuffle_storage': args.shuffle_storage, 'packing': args.packing,
                'speed': args.speed, 'motion': args.motion,
                'output': str(result_path),
            }},
        }
        if args.presentation == 'offscreen':
            config['size'] = [1920, 1080]
            config['captures'] = [{'frame': args.warmup + args.samples + 1,
                                   'path': str(stage / f'{name}.ppm'), 'include_ui': False}]
        config_path = stage / f'{name}.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        with (output / f'{name}.log').open('w') as log:
            subprocess.run([str(binary), '--klvk', 'run', str(config_path)],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        result = read_result(args, count, result_path, frame_path)
        config['application']['burst_benchmark']['output'] = str(output / result_path.name)
        if args.presentation == 'offscreen':
            capture = stage / f'{name}.ppm'
            if not capture.is_file() or not capture.stat().st_size:
                raise RuntimeError(f'Missing capture: {capture}')
            config['captures'][0]['path'] = str(output / capture.name)
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        results.append(result)
        print(f"{count:,}: {result['mean_ms']:.3f} ms ({args.presentation})", flush=True)
    (stage / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
