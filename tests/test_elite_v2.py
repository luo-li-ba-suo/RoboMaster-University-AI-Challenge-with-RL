import json
import unittest

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env
from robomaster2D.envs.src.agents.elite_v2_enemy import My_Agent
from scripts.reproduce import reset_evaluation_env, seed_all


class EliteV2Tests(unittest.TestCase):
    def make_env(self):
        parameters=Parameters()
        parameters.blue_agents_path=['src.agents.elite_v2_enemy']
        parameters.eval_blue_agents_path=['src.agents.elite_v2_enemy']
        return RMUA_Multi_agent_Env(parameters)

    def test_clean_reset_removes_previous_controller_motion_and_fire(self):
        env=self.make_env()
        try:
            reset_evaluation_env(env)
            engine=env.simulator.module_engine
            engine.acts[2].x_speed=7
            engine.acts[2].rotate_speed=-5
            engine.acts[2].shoot=1
            reset_evaluation_env(env,'legacy')
            self.assertEqual(engine.acts[2].x_speed,7)
            reset_evaluation_env(env,'clean')
            for action in engine.acts:
                self.assertEqual((action.x_speed,action.y_speed,action.rotate_speed,action.yaw_speed,action.shoot),(0,0,0,0,0))
        finally:
            env.close()

    def test_clean_initial_state_is_independent_of_previous_motion(self):
        env=self.make_env()
        try:
            seed_all(2002)
            reset_evaluation_env(env)
            first=[(r.center.tolist(),r.angle,r.hp) for r in env.simulator.state.robots]
            for action in env.simulator.module_engine.acts:
                action.x_speed=10
                action.y_speed=-10
                action.rotate_speed=8
            seed_all(2002)
            reset_evaluation_env(env)
            second=[(r.center.tolist(),r.angle,r.hp) for r in env.simulator.state.robots]
            self.assertEqual(first,second)
            self.assertTrue(all(a.x_speed==a.y_speed==a.rotate_speed==0 for a in env.simulator.module_engine.acts))
        finally:
            env.close()

    def test_stall_triggers_escape_and_invalidates_path(self):
        env=self.make_env()
        try:
            reset_evaluation_env(env)
            agent=env.simulator.agents[1]
            state=env.simulator.state
            robot_id=agent.robot_ids[0]
            agent.paths[robot_id]=[(1,1),(2,2)]
            for frame in range(20):
                agent.frame=frame
                result=agent._recover(state,robot_id,False)
            self.assertIsNotNone(result)
            self.assertEqual(agent.escape_attempt[robot_id],1)
            self.assertNotIn(robot_id,agent.paths)
            self.assertTrue(np.isfinite(result).all())
            agent.reset()
            self.assertEqual(agent.escape_attempt[robot_id],0)
            self.assertEqual(len(agent.history[robot_id]),0)
        finally:
            env.close()

    def test_friendly_fire_lane_and_static_cover_are_checked(self):
        env=self.make_env()
        try:
            reset_evaluation_env(env)
            agent=env.simulator.agents[1]
            state=env.simulator.state
            for robot,point in zip(state.robots,[[500,170],[700,398],[100,170],[300,170]]):
                robot.center=np.array(point,dtype=float)
            self.assertFalse(agent._friendly_lane_clear(state,2,0))
            state.robots[3].center=np.array([300.,300.])
            self.assertTrue(agent._friendly_lane_clear(state,2,0))
            self.assertFalse(agent._clear_line(state,np.array([50.,80.]),np.array([50.,150.])))
            self.assertTrue(agent._clear_line(state,np.array([250.,170.]),np.array([550.,170.])))
        finally:
            env.close()


    def test_reachable_fire_target_overrides_hidden_low_hp_target(self):
        env=self.make_env()
        try:
            reset_evaluation_env(env)
            agent=env.simulator.agents[1]
            self.assertEqual(agent.name,'elite_v2_enemy')
            state=env.simulator.state
            for robot,point in zip(state.robots,[[50,150],[250,50],[50,50],[100,50]]):
                robot.center=np.array(point,dtype=float)
            state.robots[0].hp=20
            state.robots[1].hp=200
            self.assertEqual(agent._focus(state,[2,3],[0,1]),1)
            agent.focus=0
            self.assertEqual(agent._target(state,2,[0,1]),1)
        finally:
            env.close()


    def test_environment_cleanup_flag_is_opt_in_and_can_be_overridden(self):
        env=self.make_env()
        try:
            reset_evaluation_env(env,'legacy')
            engine=env.simulator.module_engine
            engine.acts[2].x_speed=7
            env.reset(evaluation=True)
            self.assertEqual(engine.acts[2].x_speed,7)
            env.args.reset_controller_state=True
            env.reset(evaluation=True)
            self.assertEqual(engine.acts[2].x_speed,0)
            engine.acts[2].x_speed=7
            reset_evaluation_env(env,'legacy')
            self.assertEqual(engine.acts[2].x_speed,7)
        finally:
            env.close()


if __name__=='__main__':
    unittest.main()
