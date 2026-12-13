"""Summarize elite outcomes and replay representative losses with decision telemetry."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.reproduce import CHECKPOINT, evaluate, write_json
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env
from robomaster2D.envs.src.agents.elite_v1_enemy import My_Agent


def aggregate(rows):
    groups = {}
    for label, field in [('elite_loss', 'win'), ('elite_win', 'loss'), ('draw', 'draw')]:
        items = [r for r in rows if r[field]]
        groups[label] = {
            'count': len(items),
            'median_steps': statistics.median(r['steps'] for r in items) if items else None,
            'elite_eliminated': sum(max(r['blue_hp']) <= 0 and max(r['red_hp']) > 0 for r in items),
            'simultaneous_elimination': sum(max(r['blue_hp']) <= 0 and max(r['red_hp']) <= 0 for r in items),
            'both_teams_survived': sum(max(r['blue_hp']) > 0 and max(r['red_hp']) > 0 for r in items),
            'ai_two_survivors': sum(sum(h > 0 for h in r['red_hp']) == 2 for r in items),
            'seeds': [r['seed'] for r in items],
        }
    return groups


def select_cases(rows):
    losses = sorted([r for r in rows if r['win']], key=lambda r: r['steps'])
    eliminations = [r for r in losses if max(r['blue_hp']) <= 0 and r['steps'] < 3500]
    wins = sorted([r for r in rows if r['loss']], key=lambda r: r['steps'])
    selected = [losses[0], losses[len(losses)//2], eliminations[-1]]
    selected += [r for r in losses if min(max(r['red_hp']), max(r['blue_hp'])) > 0][:1]
    selected += [r for r in losses if max(r['red_hp']) <= 0][:1]
    selected += [wins[0], wins[len(wins)//2]]
    return list(dict.fromkeys(r['seed'] for r in selected))


def snapshot(state):
    return [{'xy': r.center.astype(float).tolist(), 'hp': float(r.hp), 'bullet': int(r.bullet),
             'aimed_enemy': int(r.aimed_enemy) if r.aimed_enemy is not None else None} for r in state.robots]


def summarize(seed, actual, records, final_robots):
    counters = {i: Counter() for i in (2,3)}
    distance_samples = {i: [] for i in (2,3)}
    last_target = {}
    stationary_run = {i:0 for i in (2,3)}
    max_stationary = {i:0 for i in (2,3)}
    deaths = []
    same_target = two_alive = 0
    for row in records:
        orders = row['orders']
        if len(orders) == 2:
            two_alive += 1
            same_target += orders[0]['target'] == orders[1]['target']
        for i in range(4):
            if row['before'][i]['hp'] > 0 >= row['after'][i]['hp']:
                deaths.append({'robot_id':i,'step':row['step'],'seconds':row['step']/20,
                               'positions':[r['xy'] for r in row['before']],
                               'hp_before':[r['hp'] for r in row['before']]})
        for order in orders:
            i = order['robot_id']
            counter = counters[i]
            counter['alive_decision_steps'] += 1
            combat = order['visible'] and order['target_distance'] < 310
            counter['combat_steps'] += int(combat)
            counter['two_visible_threat_steps'] += int(order['visible_threats'] == 2)
            counter['low_hp_steps'] += int(row['before'][i]['hp'] <= 80)
            counter['low_hp_combat_steps'] += int(combat and row['before'][i]['hp'] <= 80)
            counter['target_switches'] += int(i in last_target and last_target[i] != order['target'])
            counter['shoot_command_steps'] += order['shoot']
            counter['shots_fired'] += max(0, row['before'][i]['bullet']-row['after'][i]['bullet'])
            counter['navigation_without_path_steps'] += int(not combat and order['path_nodes'] == 0)
            movement = np.linalg.norm(np.subtract(row['after'][i]['xy'], row['before'][i]['xy']))
            stationary = movement < 0.5 and row['after'][i]['hp'] > 0
            counter['stationary_steps'] += int(stationary)
            counter['commanded_but_stationary_steps'] += int(stationary and any(order['move']))
            counter['combat_stationary_steps'] += int(stationary and combat)
            stationary_run[i] = stationary_run[i]+1 if stationary else 0
            max_stationary[i] = max(max_stationary[i], stationary_run[i])
            if combat:
                distance_samples[i].append(order['target_distance'])
            last_target[i] = order['target']
    robots = {}
    for i in (2,3):
        robots[str(i)] = {**dict(counters[i]), **final_robots[i],
                          'max_stationary_run': max_stationary[i],
                          'mean_combat_distance': statistics.mean(distance_samples[i]) if distance_samples[i] else None}
    summary = {'seed':seed,'matches_saved_baseline':True,'outcome':actual,'deaths':deaths,
               'two_blue_alive_steps':two_alive,'same_requested_target_steps':same_target,'robots':robots}
    return summary


def replay_sequence(rows, directory, trace_seeds):
    records = []
    last_orders = []
    summaries = []
    resets = []
    episode_index = -1
    original_decode = My_Agent.decode_actions
    original_step = RMUA_Multi_agent_Env.step
    original_reset = RMUA_Multi_agent_Env.reset

    def observe_reset(env, evaluation=False, reset_controller_state=None):
        nonlocal episode_index
        result = original_reset(env, evaluation=evaluation, reset_controller_state=reset_controller_state)
        episode_index += 1
        records.clear()
        last_orders.clear()
        resets.append([{'x_speed':float(a.x_speed),'y_speed':float(a.y_speed),
                        'rotate_speed':float(a.rotate_speed),'yaw_speed':float(a.yaw_speed)}
                       for a in env.simulator.module_engine.acts])
        return result

    def observe_decode(agent, state, actions=None):
        orders = original_decode(agent, state, actions)
        last_orders.clear()
        for index, robot_id in enumerate(agent.robot_ids):
            robot = state.robots[robot_id]
            if robot.hp <= 0:
                continue
            order = orders.set[index]
            target_id = agent.enemy_ids[order.shoot_target_enemy]
            distances = [float(np.linalg.norm(robot.center-state.robots[j].center)) for j in agent.enemy_ids]
            last_orders.append({
                'robot_id':robot_id,'target':target_id,'focus':agent.focus,
                'move':[int(order.x),int(order.y)],'shoot':int(order.shoot),
                'target_distance':distances[agent.enemy_ids.index(target_id)],
                'visible':bool(state.camera_vision[robot_id,target_id]),
                'visible_threats':int(sum(bool(state.camera_vision[robot_id,j]) and distances[k]<300 and state.robots[j].hp>0 for k,j in enumerate(agent.enemy_ids))),
                'path_nodes':len(agent.paths.get(robot_id,[])),
            })
        return orders

    def observe_step(env, actions):
        before = snapshot(env.simulator.state)
        result = original_step(env,actions)
        after = snapshot(env.simulator.state)
        records.append({'step':len(records)+1,'before':before,'after':after,
                        'orders':[dict(r) for r in last_orders]})
        if result[2]:
            expected=rows[episode_index]
            info=result[3]
            actual={'seed':expected['seed'],'steps':len(records),'win':int(info['win']),
                    'loss':int(info['fail']),'draw':int(not info['win'] and not info['fail']),
                    'red_hp':[r['hp'] for r in after[:2]],'blue_hp':[r['hp'] for r in after[2:]]}
            if any(actual[k]!=expected[k] for k in actual):
                raise RuntimeError(f'Sequential replay mismatch: {actual} != {expected}')
            final_robots=[]
            for robot in env.simulator.state.robots:
                final_robots.append({
                    'damage_dealt_recorded':float(robot.get_damage_to_enmey()),
                    'heat_hp_loss':float(robot.hp_loss_from_heat.one_episode),
                    'incoming_hits':{part:int(getattr(robot.armor_hit_enemy_record,part).one_episode) for part in ('front','behind','left','right')},
                    'collisions':{part:int(getattr(robot,f'wheel_hit_{part}_record').one_episode) for part in ('wall','obstacle','robot')},
                })
            item=summarize(expected['seed'],actual,records,final_robots)
            item['controller_state_after_reset']=resets[-1]
            summaries.append(item)
            if expected['seed'] in trace_seeds:
                write_json(directory/f"seed-{expected['seed']}-trace.json",{'summary':item,'steps':records})
            write_json(directory/'analysis.json',{'aggregate':aggregate(rows),'matches_saved_baseline':True,
                        'replay_mode':'continuous original seed order, preserving legacy controller state',
                        'completed_replays':len(summaries),'trace_seeds':list(trace_seeds),'cases':summaries})
        return result

    My_Agent.decode_actions=observe_decode
    RMUA_Multi_agent_Env.step=observe_step
    RMUA_Multi_agent_Env.reset=observe_reset
    try:
        evaluate(SimpleNamespace(checkpoint=CHECKPOINT,device='cuda',threads=1,seed=rows[0]['seed'],
                                 opponent='elite-v1',reset_mode='legacy',episode_steps=0,record_dir=None,watch=False,
                                 rnn_state='persistent',episodes=len(rows),output=directory/'sequence-outcomes.json'))
    finally:
        My_Agent.decode_actions=original_decode
        RMUA_Multi_agent_Env.step=original_step
        RMUA_Multi_agent_Env.reset=original_reset
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'docs/results/pretrained-elite-full-100.json')
    parser.add_argument('--output-dir',type=Path, default=ROOT/'reproduction_runs/elite-analysis')
    parser.add_argument('--seeds',type=int,nargs='+')
    args=parser.parse_args()
    data=json.loads(args.results.read_text())
    rows=data['episodes']
    seeds=args.seeds or select_cases(rows)
    print('Replaying original sequence; detailed traces:',seeds,flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    replay_sequence(rows,args.output_dir,set(seeds))
    print('Analysis:',args.output_dir/'analysis.json',flush=True)


if __name__ == '__main__':
    main()
