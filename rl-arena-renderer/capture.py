"""Run from the original WSL checkout with PYTHONPATH=$PWD, using its venv.
The training package is unchanged. Hooks run only in an isolated evaluation worker.
"""
import argparse
from pathlib import Path
import os, json, hashlib, tempfile
from scripts.compare_ppo_grpo import evaluate_checkpoint, BenchmarkConfig
from elegantrl_dq.train import benchmark
import torch

ROOT = Path(__file__).resolve().parent
vanilla_worker = benchmark._environment_worker


def recorded_worker(conn, horizon):
    from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env as Env
    from robomaster2D.envs.kernel_engine import Engine
    from robomaster2D.envs.kernel_referee import Referee
    from robomaster2D.envs.kernel_objects import Bullet
    from robomaster2D.envs.options import Parameters
    old_reset, old_step = Env.reset, Env.step
    old_disappear = Bullet.disappear
    old_move, old_robot, old_wall = Engine.move_check_bullet, Referee.check_bullet_hit_robot, Referee.line_barriers_check
    shots, frames, by_obj = [], [], {}
    active = None
    def position(xy):
        return [round(float(v), 5) for v in xy]
    def snapshot(env):
        frames.append([dict(x=position(r.center)[0], y=position(r.center)[1],
                        angle=float(r.angle), yaw=float(r.yaw), hp=float(r.hp),
                        target=None if r.aimed_enemy is None else int(r.aimed_enemy))
                       for r in env.simulator.state.robots])
    def reset(self, *a, **kw):
        result = old_reset(self, *a, **kw)
        frames.clear()
        shots.clear()
        by_obj.clear()
        snapshot(self)
        return result
    def step(self, actions):
        result = old_step(self, actions)
        snapshot(self)
        live = set(self.simulator.state.bullets)
        for obj in list(by_obj):
            if obj not in live:
                row = by_obj.pop(obj)
                row.setdefault('stop', 'unknown')
        if result[2]:
            field = self.simulator.map
            for shot in by_obj.values():
                shot['stop'] = 'cut'
            record = dict(hz=Parameters.frame_num_one_second, frames=frames, shots=shots,
                          teams=[int(r.owner) for r in self.simulator.state.robots],
                          arena=dict(w=field.map_length, h=field.map_width,
                            walls=field.barriers.tolist(), low=field.barriers_mode,
                            diamond=field.barriers_pose))
            Path(os.environ['ARENA_DEST']).write_text(json.dumps(record,allow_nan=False))
        return result
    def move(self, i):
        nonlocal active
        b = self.state.bullets[i]
        if b not in by_obj:
            row = dict(id=len(shots), owner=int(b.owner), start=len(frames)-1,
                       path=[position(b.center)])
            shots.append(row)
            by_obj[b] = row
        active = by_obj[b]
        try:
            stop = old_move(self,i)
            end = active.pop('segmentEnd',position(b.center))
            if stop and 'stop' not in active:
                field=self.state.map
                active['stop'] = 'boundary' if not (0<end[0]<field.map_length and 0<end[1]<field.map_width) else 'unknown'
            active['path'].append(end)
            return stop
        finally:
            active = None
    def disappear(self):
        expired = old_disappear(self)
        if expired and self in by_obj:
            by_obj[self]['stop'] = 'range'
        return expired
    def wall(self, l1, l2, if_bullet=False):
        blocked = old_wall(self,l1,l2,if_bullet)
        if active is not None and if_bullet and blocked:
            active.update(stop='wall',segmentEnd=position(l1))
        return blocked
    def hit(self, owner, cur, prev, feedback, *a, **kw):
        counts = {(i,k):len(v) for i in range(self.state.robot_num)
                  for k,v in feedback.hit_source[i].items()}
        result = old_robot(self,owner,cur,prev,feedback,*a,**kw)
        if active is not None and result:
            for (i,k),n in counts.items():
                if len(feedback.hit_source[i][k])>n:
                    active.update(stop='robot', victim=i, part=k, segmentEnd=position(cur))
        return result
    Env.reset, Env.step = reset, step
    Bullet.disappear = disappear
    Engine.move_check_bullet, Referee.check_bullet_hit_robot, Referee.line_barriers_check = move, hit, wall
    vanilla_worker(conn, horizon)


def run(args):
    torch.set_num_threads(1)
    out = ROOT / 'replays'
    out.mkdir(exist_ok=True)
    bench = args.bench
    reference = json.loads((bench/'comparison.json').read_text())
    checked = []
    for algo in ('ppo','grpo'):
        checkpoint = bench/algo/'actor.pth'
        config = BenchmarkConfig(**json.loads((bench/algo/'config.json').read_text())['config'])
        for seed in args.seeds:
            expected = next(r for r in reference[algo]['primary'][args.opponent]['episodes'] if r['seed']==seed)
            def evaluate():
                return evaluate_checkpoint(checkpoint,config,args.opponent,128,1,seed,'cpu')['episodes'][0]
            original = evaluate()
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)/'episode.json'
                os.environ['ARENA_DEST']=str(dest)
                benchmark._environment_worker = recorded_worker
                try:
                    recorded = evaluate()
                finally:
                    benchmark._environment_worker = vanilla_worker
                    del os.environ['ARENA_DEST']
                raw = json.loads(dest.read_text())
            if recorded != original or recorded != expected or len(raw['frames'])!=expected['steps']+1:
                raise ValueError((expected, original, recorded))
            raw.update(schema=1, algorithm=algo, opponent=args.opponent, result=recorded,
                       checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            name=f'{algo}-{args.opponent}-{seed}'
            (out/(name+'.json')).write_text(json.dumps(raw,separators=(',',':'),allow_nan=False))
            checks = dict(name=name, recorded_equals_clean_equals_original=True, **recorded,
                          shots=len(raw['shots']),same_tick_hits=sum(s['stop']=='robot' and len(s['path'])==2 for s in raw['shots']))
            print(checks,flush=True)
            checked.append(checks)
    (out/'checks.json').write_text(json.dumps(checked,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--bench',type=Path,default=ROOT.parent/'outputs'/'ppo-grpo-benchmark')
    ap.add_argument('--opponent',default='handcrafted')
    ap.add_argument('--seeds',type=int,nargs='+',default=[30008,30003])
    run(ap.parse_args())
