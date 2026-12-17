"""Repeatable evaluation and a bounded PPO training run on the original simulator."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import numpy as np
import torch

CHECKPOINT = ROOT / 'scripts/results/models/2023-01-04_10-22-01/actor_best.pth'
ENV_IDS = ('Robomaster-v0', 'Robomaster-v1')
OPPONENTS = {
    'handcrafted': ['src.agents.handcrafted_enemy'],
    'retreat': ['src.agents.retreat_enemy'],
    'elite': ['src.agents.elite_enemy'],
    'mixed': ['src.agents.handcrafted_enemy', 'src.agents.retreat_enemy'],
    'mixed-elite': ['src.agents.handcrafted_enemy', 'src.agents.retreat_enemy', 'src.agents.elite_enemy'],
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metadata():
    return {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'python': sys.version.split()[0], 'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda, 'numpy': np.__version__,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def evaluate(options):
    if options.record_dir:
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    from robomaster2D.envs.options import Parameters
    from robomaster2D.envs import FullMatchEnv, RMUA_Multi_agent_Env
    from elegantrl_dq.agents.net import MultiAgentActorDiscretePPO

    device = torch.device(options.device)
    torch.set_num_threads(options.threads)
    seed_all(options.seed)
    parameters = Parameters()
    parameters.episode_step = options.episode_steps
    parameters.render = bool(options.record_dir or options.watch)
    parameters.time_delay_frame = 1 / parameters.frame_num_one_second if options.watch else 0
    parameters.render_per_frame = 1
    parameters.do_plot = [False] * 4
    parameters.blue_agents_path = list(OPPONENTS[options.opponent])
    parameters.eval_blue_agents_path = list(OPPONENTS[options.opponent])
    env = FullMatchEnv(parameters) if options.env_id == 'Robomaster-v1' else RMUA_Multi_agent_Env(parameters)
    checkpoint = options.checkpoint.resolve()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    mid_dim, state_dim = weights['vector_net.0.weight'].shape
    recurrent = 'rnn.weight_hh_l0' in weights
    hidden_size = weights['rnn.weight_hh_l0'].shape[1] if recurrent else mid_dim
    actor = MultiAgentActorDiscretePPO(
        mid_dim, state_dim, env.action_space.nvec, if_use_cnn=True,
        state_cnn_channel=env.observation_matrix_shape[0], if_use_conv1D=True,
        state_seq_len=env.observation_matrix_shape[-1], if_use_rnn=recurrent,
        rnn_state_size=hidden_size, LSTM_or_GRU=True,
    ).to(device)
    actor.load_state_dict(weights, strict=True)
    actor.eval()
    result = {
        **metadata(), 'checkpoint': str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'device': str(device), 'opponent': options.opponent,
        'env_id': options.env_id, 'episode_step_limit': env.args.episode_step,
        'episode_time_seconds': parameters.episode_time,
        'policy': 'deterministic argmax', 'network_has_lstm': recurrent,
        'rnn_state': options.rnn_state if recurrent else 'not applicable (feedforward checkpoint)',
        'seed_start': options.seed, 'episodes': [],
    }
    output = options.output.resolve()
    record_dir = options.record_dir.resolve() if options.record_dir else None
    frames = []
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for episode in range(options.episodes):
                seed = options.seed + episode
                seed_all(seed)
                state, info = env.reset(evaluation=True)
                if record_dir:
                    record_dir.mkdir(parents=True, exist_ok=True)
                if record_dir or options.watch:
                    env.render()
                    env.simulator.module_UI.show_figure = False
                memory = {i: [torch.zeros(1, hidden_size, device=device) for _ in range(2)] for i in info['trainers_']}
                rewards = np.zeros(parameters.robot_r_num)
                step = 0
                while True:
                    if options.watch and env.simulator.state.pause:
                        env.simulator.render()
                        if not env.simulator.render_inited:
                            return
                        time.sleep(0.05)
                        continue
                    ids = list(info['trainers_'])
                    actions = [None] * env.robot_num
                    if ids:
                        vectors = torch.as_tensor(np.stack([state[i][0] for i in ids]), dtype=torch.float32, device=device)
                        matrices = torch.as_tensor(np.stack([state[i][1] for i in ids]), dtype=torch.float32, device=device)
                        rnn = [torch.cat([memory[i][j] for i in ids]) for j in range(2)] if recurrent else None
                        predicted, new_memory = actor.get_deterministic_action(vectors, matrices, rnn)
                        predicted = torch.stack(predicted, dim=1).cpu().numpy()
                        for index, robot_id in enumerate(ids):
                            actions[robot_id] = predicted[index]
                            if recurrent and options.rnn_state == 'persistent':
                                memory[robot_id] = [part[index:index + 1] for part in new_memory]
                    state, reward, done, info = env.step(actions)
                    if options.watch and not env.simulator.render_inited:
                        return
                    for robot_id, value in zip(ids, reward):
                        rewards[robot_id] += value
                    step += 1
                    if record_dir and step % 2 == 0:
                        import pygame
                        from PIL import Image
                        screen = env.simulator.module_UI.screen
                        frame = Image.frombytes('RGB', screen.get_size(), pygame.image.tobytes(screen, 'RGB'))
                        frame.thumbnail((1100, 700))
                        frames.append(frame)
                    if done:
                        break
                    if step > int(parameters.episode_time * parameters.frame_num_one_second / parameters.frame_num_one_step) + 1:
                        raise RuntimeError('Simulator did not terminate within its match duration')
                row = {
                    'seed': seed, 'win': int(info['win']), 'loss': int(info['fail']),
                    'draw': int(not info['win'] and not info['fail']), 'steps': step,
                    'mean_robot_reward': float(rewards.mean()),
                    'red_hp': [float(r.hp) for r in env.simulator.state.robots[:2]],
                    'blue_hp': [float(r.hp) for r in env.simulator.state.robots[2:]],
                }
                result['episodes'].append(row)
                result['completed_episodes'] = len(result['episodes'])
                for key, plural in (('win', 'wins'), ('loss', 'losses'), ('draw', 'draws')):
                    result[plural] = sum(r[key] for r in result['episodes'])
                result['win_rate'] = result['wins'] / result['completed_episodes']
                result['mean_robot_reward'] = float(np.mean([r['mean_robot_reward'] for r in result['episodes']]))
                result['elapsed_seconds'] = time.perf_counter() - started
                write_json(output, result)
                if (episode + 1) % 10 == 0 or episode + 1 == options.episodes:
                    print(f"{episode + 1}/{options.episodes}: wins={result['wins']} losses={result['losses']} draws={result['draws']} win_rate={result['win_rate']:.1%} elapsed={result['elapsed_seconds']:.1f}s", flush=True)
        if record_dir and frames:
            env.simulator.module_UI.update_display()
            screen = env.simulator.module_UI.screen
            final_frame = Image.frombytes('RGB', screen.get_size(), pygame.image.tobytes(screen, 'RGB'))
            final_frame.thumbnail((1100, 700))
            frames.append(final_frame)
            pygame.image.save(env.simulator.module_UI.screen, str(record_dir / 'match.png'))
            frames[0].save(record_dir / 'match.gif', save_all=True, append_images=frames[1:], duration=100, loop=0)
    finally:
        env.close()
        if record_dir or options.watch:
            import pygame
            pygame.quit()
    print(f'Results: {output}', flush=True)


class LocalTrainingLog:
    def __init__(self, directory):
        self.directory = directory

    def log(self, values, step):
        data = {key: value.item() if isinstance(value, np.generic) else value for key, value in values.items()}
        data.update(steps=int(step), timestamp=time.time())
        with (self.directory / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(data, allow_nan=False) + '\n')

    def save(self, path):
        pass

    def finish(self):
        pass


def train(options):
    from scripts.demo import build_args
    from elegantrl_dq.train.run import train_and_evaluate

    torch.set_num_threads(options.threads)
    seed_all(options.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this GPU training verification')
    directory = ROOT / 'reproduction_runs' / options.run_name
    if directory.exists() and not options.resume:
        raise FileExistsError(f'Choose a new --run-name or --resume: {directory}')
    if options.resume and not (directory / 'progress.json').exists():
        raise FileNotFoundError('A resumable run requires progress.json')
    if options.env_id == 'Robomaster-v0' and options.target_step <= options.num_envs * 2 * 128:
        raise ValueError('--target-step must exceed num-envs * 2 robots * 128 steps')
    if options.target_step < options.batch_size or options.batch_size < 1:
        raise ValueError('Expected target-step >= batch-size >= 1')
    if not options.no_lstm and options.batch_size % 8:
        raise ValueError('LSTM batch-size must be a multiple of the 8-step sequence length')
    if options.resume:
        previous_config = json.loads((directory / 'config.json').read_text())
        if previous_config.get('env_id', 'Robomaster-v0') != options.env_id:
            raise ValueError('Cannot resume a different environment version')
    args = build_args(options.num_envs, options.eval_envs, options.seed, OPPONENTS[options.opponent],
                      env_id=options.env_id)
    config = args.config
    config.if_use_rnn = not options.no_lstm
    config.cwd = str(directory)
    config.break_step = options.steps
    config.target_step = options.target_step
    config.batch_size = options.batch_size
    config.eval_times = options.eval_episodes
    config.eval_gap = options.eval_gap
    config.num_threads = options.threads
    config.if_print_time = True
    args.time_limit_seconds = options.max_minutes * 60 if options.max_minutes else None
    args.initial_steps = 0
    if options.resume:
        for key in ('num_envs', 'target_step', 'batch_size', 'random_seed', 'if_use_rnn'):
            if previous_config['algorithm'][key] != getattr(config, key):
                raise ValueError(f'Resume configuration mismatch: {key}')
        if previous_config['environment'] != args.env.args.get_dict():
            raise ValueError('Resume environment mismatch')
        progress = json.loads((directory / 'progress.json').read_text())
        args.initial_steps = progress['total_steps']
        args.agent.iteration = progress['iteration']
        args.agent.r_max = progress.get('best_reward', -float('inf'))
    directory.mkdir(parents=True, exist_ok=True)
    args.local_logger = LocalTrainingLog(directory)
    session_start = args.initial_steps
    def on_iteration(total_steps, agent, elapsed):
        agent.save_load_model(str(directory), if_save=True)
        torch.save(agent.act_optimizer.state_dict(), directory / 'actor_optimizer.pth')
        if not agent.if_share_network:
            torch.save(agent.cri_optimizer.state_dict(), directory / 'critic_optimizer.pth')
        progress = {
            'total_steps': int(total_steps), 'elapsed_seconds': elapsed,
            'session_steps': int(total_steps - session_start),
            'steps_per_second': (total_steps - session_start) / max(elapsed, 1e-6),
            'updated_at': time.time(), 'iteration': agent.iteration, 'best_reward': agent.r_max,
            'optimizer_steps': max(int(v['step']) for v in agent.act_optimizer.state.values()),
        }
        write_json(directory / 'progress.json', progress)
        checkpoint_files = ('actor.pth', 'critic.pth', 'actor_optimizer.pth', 'critic_optimizer.pth', 'actor_best.pth')
        checksums = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                     for name in checkpoint_files if (directory / name).is_file()}
        write_json(directory / 'checkpoint-manifest.json', {'progress': progress, 'files': checksums})
    args.on_iteration = on_iteration
    try:
        config_path = directory / ('resume-config.json' if options.resume else 'config.json')
        write_json(config_path, {**metadata(), 'env_id': args.env.env_name,
                                 'algorithm': vars(config), 'environment': args.env.args.get_dict(),
                                 'time_budget_seconds': args.time_limit_seconds,
                                 'resume_note': 'Model/optimizer continuation; simulator trajectories and RNG are restarted' if options.resume else None})
        result = train_and_evaluate(args)
        result['env_id'] = args.env.env_name
        result['finite_parameters'] = all(bool(torch.isfinite(p).all()) for p in args.agent.act.parameters())
        result['actor_checkpoint_exists'] = (directory / 'actor.pth').is_file()
        result['network_has_lstm'] = bool(args.agent.act.if_use_rnn)
        result['optimizer_steps'] = max(int(value['step']) for value in args.agent.act_optimizer.state.values())
        write_json(directory / 'summary.json', result)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        args.env.stop()
        args.env_eval.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    evaluation = modes.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    evaluation.add_argument('--episodes', type=int, default=100)
    evaluation.add_argument('--opponent', choices=tuple(OPPONENTS), default='handcrafted')
    evaluation.add_argument('--env-id', choices=ENV_IDS, default=ENV_IDS[0])
    evaluation.add_argument('--episode-steps', type=int, help='v0 default: 128; 0: full match (required for v1 if set)')
    evaluation.add_argument('--rnn-state', choices=['persistent', 'legacy-reset'], default='persistent')
    evaluation.add_argument('--device', default='cuda')
    evaluation.add_argument('--seed', type=int, default=1)
    evaluation.add_argument('--threads', type=int, default=1)
    evaluation.add_argument('--output', type=Path, default=ROOT / 'reproduction_runs/evaluation.json')
    evaluation.add_argument('--watch', action='store_true', help='Open the native simulator window at real-time speed')
    evaluation.add_argument('--record-dir', type=Path, help='Save the native simulator screenshot and GIF (one episode only)')
    training = modes.add_parser('train')
    training.add_argument('--env-id', choices=ENV_IDS, default=ENV_IDS[0])
    training.add_argument('--no-lstm', action='store_true', help='Use the existing CNN/MLP feedforward PPO path')
    training.add_argument('--preset', choices=['smoke', 'original'], default='smoke')
    training.add_argument('--max-minutes', type=float)
    training.add_argument('--eval-gap', type=float, default=0)
    training.add_argument('--resume', action='store_true')
    training.add_argument('--opponent', choices=tuple(OPPONENTS), default='mixed')
    training.add_argument('--steps', type=int, default=4096)
    training.add_argument('--target-step', type=int, default=2048)
    training.add_argument('--batch-size', type=int, default=256)
    training.add_argument('--num-envs', type=int, default=2)
    training.add_argument('--eval-envs', type=int, default=2)
    training.add_argument('--eval-episodes', type=int, default=4)
    training.add_argument('--threads', type=int, default=2)
    training.add_argument('--seed', type=int, default=1)
    training.add_argument('--run-name', default=time.strftime('train-smoke-%Y%m%d-%H%M%S'))
    options = parser.parse_args()
    if options.mode == 'evaluate':
        if options.episode_steps is None:
            options.episode_steps = 0 if options.env_id == 'Robomaster-v1' else 128
        if options.env_id == 'Robomaster-v1' and options.episode_steps != 0:
            parser.error('Robomaster-v1 uses full matches. Use v0 for a step limit.')
        if options.episodes < 1 or options.episode_steps < 0:
            parser.error('episodes must be positive and episode-steps nonnegative')
        if options.watch and options.record_dir:
            parser.error('--watch and --record-dir are separate viewing modes')
        if options.record_dir and options.episodes != 1:
            parser.error('--record-dir requires --episodes 1')
        evaluate(options)
    else:
        if options.max_minutes is not None and options.max_minutes <= 0:
            parser.error('--max-minutes must be positive')
        if options.preset == 'original':
            options.steps = 100000000
            options.target_step = 65536
            options.batch_size = 8192
            options.num_envs = 10
            options.eval_envs = 10
            options.eval_episodes = 20
            options.eval_gap = 180
            options.threads = 8
        train(options)


if __name__ == '__main__':
    main()
