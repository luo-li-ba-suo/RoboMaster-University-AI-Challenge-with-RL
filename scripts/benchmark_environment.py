import argparse
import cProfile
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--envs', type=int, default=1)
parser.add_argument('--steps', type=int, default=128)
parser.add_argument('--profile', action='store_true')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
args = parser.parse_args()
root = args.root
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'robomaster2D'))
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
from elegantrl_dq.envs.env import VecEnvironments

rng = np.random.default_rng(123)
env = VecEnvironments('Robomaster-v0', args.envs, seed_offset=900)
env.init(1, 0, True)
profiler = cProfile.Profile() if args.profile else None
digest = hashlib.sha256()
try:
    states, info = env.reset(evaluation=True)
    def step():
        global states, info
        actions = []
        for metadata in info:
            row = [None] * 4
            for robot in metadata['trainers_']:
                row[robot] = np.array([*rng.integers(0, 3, 3), 1, int(rng.integers(0, 2))])
            actions.append(row)
        states, rewards, dones, info = env.step(actions, evaluation=True)
        digest.update(np.asarray(dones).tobytes())
        for r in rewards:
            digest.update(np.asarray(r, dtype=np.float32).tobytes())
        for arena in states:
            for robot in arena:
                if np.ndim(robot) == 0:
                    digest.update(b'dead')
                else:
                    for observation in robot:
                        digest.update(np.asarray(observation, dtype=np.float32).tobytes())
    for _ in range(8):
        step()
    if profiler:
        profiler.enable()
    started = time.perf_counter()
    for _ in range(args.steps):
        step()
    duration = time.perf_counter() - started
    if profiler:
        profiler.disable()
    result = {'envs': args.envs, 'vector_steps': args.steps, 'environment_steps': args.envs * args.steps,
              'seconds': duration, 'environment_steps_per_second': args.envs * args.steps / duration,
              'trace_hash': digest.hexdigest(), 'instrumented': bool(profiler), 'source_root': str(root),
              'threads': {k: os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    if profiler:
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats('cumulative').print_stats(30)
        args.output.with_suffix('.profile.txt').write_text(stream.getvalue())
    print(json.dumps(result), flush=True)
finally:
    env.stop()
