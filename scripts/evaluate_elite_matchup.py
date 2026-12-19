"""Compare Elite v1/v2 directly, swapping red/blue roles for each seed."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.reproduce import reset_evaluation_env, seed_all, write_json
from robomaster2D.envs.options import Parameters
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=3001)
    parser.add_argument('--episodes-per-side',type=int,default=10)
    parser.add_argument('--reset-mode',choices=['clean','legacy'],default='clean')
    parser.add_argument('--output',type=Path,default=ROOT/'reproduction_runs/elite-head-to-head.json')
    args=parser.parse_args()
    if args.episodes_per_side<1:
        parser.error('--episodes-per-side must be positive')
    result={'protocol':'full matches with swapped roles','reset_mode':args.reset_mode,
            'seed_start':args.seed,'episodes_per_side':args.episodes_per_side,'episodes':[]}
    for red_v2 in (False,True):
        parameters=Parameters()
        parameters.episode_step=0
        parameters.red_agents_path=['src.agents.elite_v2_enemy' if red_v2 else 'src.agents.elite_v1_enemy']
        parameters.blue_agents_path=['src.agents.elite_v1_enemy' if red_v2 else 'src.agents.elite_v2_enemy']
        parameters.eval_blue_agents_path=list(parameters.blue_agents_path)
        seed_all(args.seed)
        env=RMUA_Multi_agent_Env(parameters)
        try:
            for seed in range(args.seed,args.seed+args.episodes_per_side):
                seed_all(seed)
                reset_evaluation_env(env,args.reset_mode)
                steps=0
                while True:
                    _,_,done,info=env.step([None]*env.robot_num)
                    steps+=1
                    if done:
                        break
                    if steps>int(parameters.episode_time*parameters.frame_num_one_second/parameters.frame_num_one_step)+1:
                        raise RuntimeError('Match did not terminate')
                v2_win=int(info['win'] if red_v2 else info['fail'])
                v1_win=int(info['fail'] if red_v2 else info['win'])
                result['episodes'].append({'seed':seed,'v2_side':'red' if red_v2 else 'blue',
                                           'v2_win':v2_win,'v1_win':v1_win,
                                           'draw':int(not v1_win and not v2_win),'steps':steps})
                for key in ('v2_win','v1_win','draw'):
                    result[key+'s']=sum(row[key] for row in result['episodes'])
                write_json(args.output,result)
                print(f"{len(result['episodes'])} matches: v2={result['v2_wins']} v1={result['v1_wins']} draws={result['draws']}",flush=True)
        finally:
            env.close()


if __name__=='__main__':
    main()
