"""Supervise the fixed-source, accelerated recurrent or feedforward PPO reproduction."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ('actor.pth', 'critic.pth', 'actor_optimizer.pth', 'critic_optimizer.pth', 'actor_best.pth')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_valid(directory):
    try:
        manifest = json.loads((directory / 'checkpoint-manifest.json').read_text())
        progress = json.loads((directory / 'progress.json').read_text())
        if progress != manifest['progress']:
            return False
        if not set(MODEL_FILES[:4]).issubset(manifest['files']):
            return False
        return all(name in MODEL_FILES and digest(directory / name) == expected
                   for name, expected in manifest['files'].items())
    except (OSError, KeyError, ValueError):
        return False


def backup_checkpoint(run):
    if not checkpoint_valid(run):
        return None
    manifest = json.loads((run / 'checkpoint-manifest.json').read_text())
    step = manifest['progress']['total_steps']
    parent = run / 'recovery'
    parent.mkdir(exist_ok=True)
    final = parent / f'step-{step:012d}'
    if final.exists():
        return step
    temporary = Path(tempfile.mkdtemp(prefix='.pending-', dir=parent))
    try:
        for name in manifest['files']:
            shutil.copy2(run / name, temporary / name)
        atomic_json(temporary / 'progress.json', manifest['progress'])
        atomic_json(temporary / 'checkpoint-manifest.json', manifest)
        if not checkpoint_valid(temporary):
            return None
        temporary.replace(final)
        return step
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def restore_checkpoint(run):
    if checkpoint_valid(run):
        return 'latest'
    for candidate in sorted((run / 'recovery').glob('step-*'), reverse=True):
        if not checkpoint_valid(candidate):
            continue
        manifest = json.loads((candidate / 'checkpoint-manifest.json').read_text())
        for name in manifest['files']:
            temporary = run / (name + '.restore')
            shutil.copy2(candidate / name, temporary)
            temporary.replace(run / name)
        atomic_json(run / 'progress.json', manifest['progress'])
        atomic_json(run / 'checkpoint-manifest.json', manifest)
        metrics = run / 'metrics.jsonl'
        if metrics.exists():
            kept = []
            for line in metrics.read_text().splitlines():
                try:
                    if json.loads(line)['steps'] <= manifest['progress']['total_steps']:
                        kept.append(line)
                except (ValueError, KeyError):
                    pass
            temporary = metrics.with_suffix('.restore')
            temporary.write_text('\n'.join(kept) + ('\n' if kept else ''))
            temporary.replace(metrics)
        return candidate.name
    raise RuntimeError('No complete, verified checkpoint is available for continuation')


def plot_metrics(run, output):
    source = run / 'metrics.jsonl'
    if not source.exists():
        return
    rows = []
    for line in source.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # The writer may currently be appending its next row.
    evaluations = [row for row in rows if 'avgR_eval' in row]
    if not evaluations:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout='constrained')
    axes[0].plot([r['steps'] for r in evaluations], [r['red_win'] for r in evaluations])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel('Evaluation win rate')
    config = json.loads((run / 'config.json').read_text())
    model = 'LSTM' if config['algorithm']['if_use_rnn'] else 'feedforward'
    protocol = 'full matches' if config['environment']['episode_step'] == 0 else '128-step episodes'
    axes[0].set_title(f'PPO + {model} | mixed original opponents | {protocol}')
    axes[1].plot([r['steps'] for r in evaluations], [r['avgR_eval'] for r in evaluations])
    axes[1].set_ylabel('Evaluation reward')
    axes[2].plot([r['steps'] for r in rows], [r['objC'] for r in rows])
    axes[2].set_ylabel('Critic loss')
    axes[2].set_xlabel('Robot transitions')
    for ax in axes:
        ax.grid(alpha=0.2)
    temporary = output / 'learning-curves.tmp.png'
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    temporary.replace(output / 'learning-curves.png')
    shutil.copy2(source, output / 'metrics.jsonl')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name')
    parser.add_argument('--env-id', choices=('Robomaster-v0', 'Robomaster-v1'), default='Robomaster-v0')
    parser.add_argument('--no-lstm', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip-final-evaluation', action='store_true')
    options = parser.parse_args()
    architecture = 'feedforward' if options.no_lstm else 'lstm'
    if options.run_name is None:
        options.run_name = 'ppo-feedforward-full-100m-20261215' if options.no_lstm else 'ppo-lstm-full-100m-20261214'
        if options.env_id == 'Robomaster-v1':
            options.run_name = f'ppo-{architecture}-v1-100m'
    if Path(options.run_name).name != options.run_name:
        parser.error('run-name must be one directory name')
    output = options.output_dir.resolve()
    run = ROOT / 'reproduction_runs' / options.run_name
    output.mkdir(parents=True, exist_ok=True)
    target = 100_000_000
    python = str(ROOT / '.venv/bin/python')
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONPATH=f'{ROOT / "robomaster2D"}:{ROOT}')
    command = [python, '-u', 'scripts/reproduce.py', 'train', '--opponent', 'mixed',
               '--env-id', options.env_id,
               '--steps', str(target), '--target-step', '65536', '--batch-size', '8192',
               '--num-envs', '16', '--eval-envs', '2', '--eval-episodes', '20',
               '--eval-gap', '180', '--threads', '2', '--seed', '1', '--run-name', options.run_name]
    if options.no_lstm:
        command.append('--no-lstm')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    if dirty:
        raise RuntimeError('The training source must be committed and clean')
    if options.resume:
        original = json.loads((output / 'manifest.json').read_text())
        if original.get('env_id', 'Robomaster-v0') != options.env_id:
            raise RuntimeError('Continuation environment mismatch')
        if original.get('architecture', 'lstm') != architecture:
            raise RuntimeError('Continuation architecture mismatch')
        if original['source_commit'] != commit:
            raise RuntimeError('Continuation requires the original source commit')
        recovered = restore_checkpoint(run)
        (run / 'stop').unlink(missing_ok=True)
        command.append('--resume')
    else:
        if run.exists() or (output / 'manifest.json').exists():
            raise FileExistsError('Preserving existing run; use --resume to continue')
        recovered = None
        manifest = {'source_commit': commit,
                    'source_tree': subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=ROOT,text=True).strip(),
                    'performance_parent': 'f8afde483f0d8ee95bcf9b54ec59756deae0aaf9',
                    'branch': subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                    'architecture': architecture, 'env_id': options.env_id,
                    'update_path': 'native feedforward PPO (random minibatches with replacement)' if options.no_lstm else 'recurrent PPO (shuffled sequence minibatches)', 'source_directory': str(ROOT),
                    'target_robot_transitions': target, 'from_scratch': True, 'seed': 1,
                    'command': command, 'thread_environment': {k: environment[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
                    'parallelism_note': '16 train / 2 eval / 2 Torch threads, original PPO hyperparameters and reward',
                    'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
        atomic_json(output / 'manifest.json', manifest)
        freeze = subprocess.check_output([python,'-m','pip','freeze','--exclude-editable'],env=environment,text=True)
        (output / 'environment-freeze.txt').write_text(freeze)
    state = {'state':'training', 'architecture':architecture, 'env_id':options.env_id, 'source_commit':commit, 'supervisor_pid':os.getpid(),
             'run_directory':str(run), 'target_steps':target, 'resume':options.resume,
             'recovered_checkpoint':recovered, 'started_at':time.time()}
    atomic_json(output / 'status.json', state)
    child = None
    last_backup = 0
    last_iteration = -1

    def tick():
        nonlocal last_backup, last_iteration
        progress_path = run / 'progress.json'
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            state['progress'] = progress
            rate = progress['steps_per_second']
            state['remaining_seconds_estimate'] = max(0, target-progress['total_steps']) / rate if rate else None
            state['fraction_complete'] = min(1, progress['total_steps']/target)
            if progress['iteration'] != last_iteration:
                plot_metrics(run, output)
                last_iteration = progress['iteration']
            if last_backup == 0 or progress['total_steps']-last_backup >= 1_000_000:
                saved = backup_checkpoint(run)
                if saved is not None:
                    last_backup = saved
                    state['last_recovery_snapshot_steps'] = saved
        state['checked_at'] = time.time()
        atomic_json(output / 'status.json', state)

    def execute(arguments, logpath, monitor=False):
        nonlocal child
        with logpath.open('a' if options.resume else 'w') as log:
            child = subprocess.Popen(arguments,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['active_pid'] = child.pid
            atomic_json(output / 'status.json',state)
            while child.poll() is None:
                time.sleep(15)
                if monitor:
                    tick()
            code = child.returncode
            if code:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                child = None
                raise RuntimeError(f'Process exited with code {code}; inspect {logpath.name}')
            child = None

    try:
        execute(command, output / 'training.log', monitor=True)
        tick()
        summary = json.loads((run/'summary.json').read_text())
        state['training_summary'] = summary
        backup_checkpoint(run)
        shutil.copy2(run/'summary.json', output/'summary.json')
        shutil.copy2(run/'config.json', output/'config.json')
        if summary['total_steps'] < target:
            state['state']='stopped'
            atomic_json(output/'status.json',state)
            return
        if not options.skip_final_evaluation:
            state['state']='evaluating'
            historic = ROOT/'scripts/results/models/2023-01-04_10-22-01/actor_best.pth'
            cases=[('best-handcrafted-full',run/'actor_best.pth','handcrafted',0,'persistent'),
                   ('latest-handcrafted-full',run/'actor.pth','handcrafted',0,'persistent'),
                   ('historic-handcrafted-full',historic,'handcrafted',0,'persistent'),
                   ('best-mixed-128',run/'actor_best.pth','mixed',128,'persistent'),
                   ('best-elite-full',run/'actor_best.pth','elite',0,'persistent'),
                   ('best-handcrafted-legacy-reset',run/'actor_best.pth','handcrafted',0,'legacy-reset')]
            if options.no_lstm:
                cases = [row for row in cases if row[4] != 'legacy-reset']
                lstm_reference = ROOT.parent / 'RoboMaster-RL-full-training/reproduction_runs/ppo-lstm-full-100m-20261214/actor_best.pth'
                if lstm_reference.exists():
                    cases.append(('lstm-reference-handcrafted-full',lstm_reference,'handcrafted',0,'persistent'))
            for index,(name,checkpoint,opponent,limit,memory) in enumerate(cases):
                state['evaluation']={'case':name,'completed_cases':index,'total_cases':len(cases)}
                arguments=[python,'-u','scripts/reproduce.py','evaluate','--checkpoint',str(checkpoint),
                           '--env-id', options.env_id if limit == 0 else 'Robomaster-v0',
                           '--opponent',opponent,'--episodes','100','--seed','10001',
                           '--episode-steps',str(limit),'--rnn-state',memory,'--output',str(output/f'{name}.json')]
                execute(arguments,output/f'{name}.log')
        state.update(state='completed',finished_at=time.time())
        atomic_json(output/'status.json',state)
        (output/'完成记录.md').write_text(f'训练已完成。\n\n源码提交：`{commit}`\n\n训练摘要：\n\n```json\n{json.dumps(summary,indent=2)}\n```\n\n固定种子为 10001–10100；每组 100 局，完整比赛与 128 步协议分开保存。最佳权重按训练内评估奖励选择，不代表全局最高胜率。结果文件见同目录各评估 JSON。\n')
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        state.update(state='failed',error=str(exc),finished_at=time.time())
        atomic_json(output/'status.json',state)
        (output/'failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
