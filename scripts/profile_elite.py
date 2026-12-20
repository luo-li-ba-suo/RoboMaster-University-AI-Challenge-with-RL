"""Profile mirror matches or paired games between adjacent Elite versions."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_elite_matchup import Parameters, RMUA_Multi_agent_Env, reset_evaluation_env, seed_all
from scripts.reproduce import write_json


def match(seed, red, blue):
    p = Parameters()
    p.episode_step = 0
    p.red_agents_path = ['src.agents.' + red]
    p.eval_blue_agents_path = p.blue_agents_path = ['src.agents.' + blue]
    seed_all(seed)
    env = RMUA_Multi_agent_Env(p)
    try:
        seed_all(seed)
        reset_evaluation_env(env)
        sim = env.simulator
        robots = sim.state.robots
        stats = [dict(alive=0, crossfire=0, split=0, escape=0, far=0,
                      opening=0, shots=0, turning=0, turn_loss=0, exposed=0, opening_loss=0,
                      escape_open=0, escape_loss=0, long_shots=0, close=0, close_loss=0,
                      slow=0, slow_loss=0, stop=0, stop_loss=0,
                      slow_escape=0, slow_escape_loss=0, isolated=0, isolated_loss=0,
                      loss=0, far_loss=0, cross_loss=0) for _ in robots]
        teamwork = [dict(steps=0, split=0, volleys=0, focused_volleys=0) for _ in range(2)]
        first = []
        solo = None
        for t in range(int(p.episode_time * p.frame_num_one_second / p.frame_num_one_step) + 2):
            hp = [r.hp for r in robots]
            before = [(r.angle, r.bullet, r.center.copy()) for r in robots]
            _, _, done, info = env.step([None] * 4)
            if sum(h > 0 for h in hp) == 3:
                # In a standard 2v2 there is exactly one lone survivor.
                i = next(k for k in range(4) if hp[k] > 0 and hp[k ^ 1] <= 0)
                agent = sim.agents[i // 2]
                if solo is None:
                    solo = dict(robot=i, start=t, hp=list(map(int, hp)), steps=0, shots=0,
                                losses=[0, 0, 0], exposure=[0, 0, 0], switches=0, escape=0)
                    previous_target = None
                origin = before[i][2]
                lanes = sum(int((before[j][2] - origin) @ (before[j][2] - origin) <= 400 ** 2
                                and agent._clear_line(sim.state, origin, before[j][2]))
                            for j in agent.enemy_ids)
                decision = agent.last_decisions[i]
                solo['steps'] += 1
                solo['shots'] += int(before[i][1] - robots[i].bullet)
                solo['losses'][lanes] += int(hp[i] - robots[i].hp)
                solo['exposure'][lanes] += 1
                solo['escape'] += int(decision['mode'] == 'escape')
                solo['switches'] += int(previous_target is not None and decision['target'] != previous_target)
                previous_target = decision['target']
                if done or sum(r.hp > 0 for r in robots) != 3:
                    solo['end_hp'] = [int(r.hp) for r in robots]
            if all(h > 0 for h in hp):
                for side, agent in enumerate(sim.agents):
                    a, b = agent.robot_ids
                    team = teamwork[side]
                    same = agent.last_decisions[a]['target'] == agent.last_decisions[b]['target']
                    team['steps'] += 1
                    team['split'] += int(not same)
                    if before[a][1] > robots[a].bullet and before[b][1] > robots[b].bullet:
                        team['volleys'] += 1
                        team['focused_volleys'] += int(same)
            for i, robot in enumerate(robots):
                if hp[i] <= 0:
                    continue
                if robot.hp <= 0:
                    if not first:
                        first.append(t)
                    if first[0] == t:
                        first.append(i)
                decisions = sim.agents[i // 2].last_decisions
                action = decisions[i]
                row = stats[i]
                loss = int(hp[i] - robot.hp)
                if all(h > 0 for h in hp):
                    row['opening'] += 1
                    offset = robot.center - before[i][2]
                    if offset @ offset < 25:
                        row['slow'] += 1
                        row['slow_loss'] += loss
                        if action['mode'] == 'escape':
                            row['slow_escape'] += 1
                            row['slow_escape_loss'] += loss
                        if offset @ offset < 1e-6:
                            row['stop'] += 1
                            row['stop_loss'] += loss
                    if action['threats'] and not decisions[i ^ 1]['threats']:
                        row['isolated'] += 1
                        row['isolated_loss'] += loss
                    shots = int(before[i][1] - robot.bullet)
                    row['shots'] += shots
                    delta = before[action['target']][2] - before[i][2]
                    if delta @ delta > 400 ** 2:
                        row['long_shots'] += shots
                    if delta @ delta < 280 ** 2:
                        row['close'] += 1
                        row['close_loss'] += loss
                    if action['mode'] == 'escape':
                        row['escape_open'] += 1
                        row['escape_loss'] += loss
                    row['opening_loss'] += loss
                    row['exposed'] += int(action['threats'] == 2)
                    if abs((robot.angle - before[i][0] + 180) % 360 - 180) > 6:
                        row['turning'] += 1
                        row['turn_loss'] += loss
                row['alive'] += 1
                row['loss'] += loss
                if action['threats'] == 2:
                    row['crossfire'] += 1
                    row['cross_loss'] += loss
                if action['threats'] == 0:
                    row['far'] += 1
                    row['far_loss'] += loss
                if action['mode'] == 'escape':
                    row['escape'] += 1
                if hp[i ^ 1] > 0 and action['target'] != decisions[i ^ 1]['target']:
                    row['split'] += 1
            if done:
                return dict(seed=seed, red=red, blue=blue, steps=t + 1,
                            win=int(info['win']) - int(info['fail']), first=first, stats=stats,
                            teamwork=teamwork, solo=solo)
        raise RuntimeError(f'Game did not terminate for seed {seed}')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', choices=['v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9'], default='v2',
                        help='Mirror this version or compare it with its successor')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    versions = ['elite_v2_enemy', 'elite_v3_enemy', 'elite_v4_enemy', 'elite_v5_enemy', 'elite_v6_enemy', 'elite_v7_enemy', 'elite_v8_enemy', 'elite_v9_enemy', 'elite_enemy']
    index = versions.index('elite_' + args.baseline + '_enemy')
    old, new = versions[index:index + 2]
    sides = [(old, old)] if args.mirror else [(new, old), (old, new)]
    rows = [match(seed, red, blue) for seed in range(args.seed, args.seed + args.count)
            for red, blue in sides]
    write_json(args.output, rows)
