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
OPPONENTS = {
    'handcrafted': ['src.agents.handcrafted_enemy'],
    'retreat': ['src.agents.retreat_enemy'],
    'elite': ['src.agents.elite_enemy'],
    'elite-v9': ['src.agents.elite_v9_enemy'],
    'elite-v8': ['src.agents.elite_v8_enemy'],
    'elite-v7': ['src.agents.elite_v7_enemy'],
    'elite-v6': ['src.agents.elite_v6_enemy'],
    'elite-v5': ['src.agents.elite_v5_enemy'],
    'elite-v4': ['src.agents.elite_v4_enemy'],
    'elite-v3': ['src.agents.elite_v3_enemy'],
    'elite-v2': ['src.agents.elite_v2_enemy'],
    'elite-v1': ['src.agents.elite_v1_enemy'],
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


def reset_evaluation_env(env, reset_mode='clean'):
    """Reset a match, optionally clearing legacy controller state as well."""
    if reset_mode not in ('clean', 'legacy'):
        raise ValueError(f'Unknown reset mode: {reset_mode}')
    return env.reset(evaluation=True, reset_controller_state=(reset_mode == 'clean'))


def evaluate(options):
    if options.record_dir:
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    from robomaster2D.envs.options import Parameters
    from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env
    from elegantrl_dq.agents.net import MultiAgentActorDiscretePPO

    reset_mode = getattr(options, 'reset_mode', 'legacy')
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
    env = RMUA_Multi_agent_Env(parameters)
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
    import inspect
    opponent_sources = {}
    for opponent in env.simulator.agents_allocator.eval_blue_team:
        source_path = Path(inspect.getfile(type(opponent)))
        opponent_sources[source_path.name] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    result = {
        'opponent_sources': opponent_sources,
        **metadata(), 'checkpoint': str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'device': str(device), 'opponent': options.opponent,
        'episode_step_limit': parameters.episode_step,
        'episode_time_seconds': parameters.episode_time,
        'policy': 'deterministic argmax', 'network_has_lstm': recurrent,
        'rnn_state': options.rnn_state if recurrent else 'not applicable (feedforward checkpoint)',
        'seed_start': options.seed, 'reset_mode': reset_mode, 'episodes': [],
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
                state, info = reset_evaluation_env(env, reset_mode)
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


def train(options):
    from scripts.demo import build_args
    from elegantrl_dq.train.run import train_and_evaluate

    torch.set_num_threads(options.threads)
    seed_all(options.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this GPU training verification')
    directory = ROOT / 'reproduction_runs' / options.run_name
    if directory.exists():
        raise FileExistsError(f'Choose a new --run-name; preserving existing run: {directory}')
    if options.target_step <= options.num_envs * 2 * 128:
        raise ValueError('--target-step must exceed num-envs * 2 robots * 128 steps')
    args = build_args(options.num_envs, options.eval_envs, options.seed, OPPONENTS[options.opponent])
    config = args.config
    config.cwd = str(directory)
    config.break_step = options.steps
    config.target_step = options.target_step
    config.batch_size = options.batch_size
    config.eval_times = options.eval_episodes
    config.eval_gap = 0
    config.num_threads = options.threads
    config.if_print_time = True
    try:
        write_json(directory / 'config.json', {**metadata(), 'algorithm': vars(config), 'environment': args.env.args.get_dict()})
        result = train_and_evaluate(args)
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
    evaluation.add_argument('--reset-mode', choices=['clean', 'legacy'], default='clean', help='Clean controller state per match; legacy reproduces historical sequential runs')
    evaluation.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    evaluation.add_argument('--episodes', type=int, default=100)
    evaluation.add_argument('--opponent', choices=tuple(OPPONENTS), default='handcrafted')
    evaluation.add_argument('--episode-steps', type=int, default=128, help='Original repository default: 128; 0: full 180-second match')
    evaluation.add_argument('--rnn-state', choices=['persistent', 'legacy-reset'], default='persistent')
    evaluation.add_argument('--device', default='cuda')
    evaluation.add_argument('--seed', type=int, default=1)
    evaluation.add_argument('--threads', type=int, default=1)
    evaluation.add_argument('--output', type=Path, default=ROOT / 'reproduction_runs/evaluation.json')
    evaluation.add_argument('--watch', action='store_true', help='Open the native simulator window at real-time speed')
    evaluation.add_argument('--record-dir', type=Path, help='Save the native simulator screenshot and GIF (one episode only)')
    training = modes.add_parser('train')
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
        if options.episodes < 1 or options.episode_steps < 0:
            parser.error('episodes must be positive and episode-steps nonnegative')
        if options.watch and options.record_dir:
            parser.error('--watch and --record-dir are separate viewing modes')
        if options.record_dir and options.episodes != 1:
            parser.error('--record-dir requires --episodes 1')
        evaluate(options)
    else:
        train(options)


if __name__ == '__main__':
    main()
