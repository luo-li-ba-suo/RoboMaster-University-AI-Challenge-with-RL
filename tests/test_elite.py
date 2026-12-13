import unittest
from types import SimpleNamespace

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env
from robomaster2D.envs.src.agents.elite_enemy import My_Agent


class EliteTests(unittest.TestCase):
    def test_focus_fire_prefers_reachable_low_hp_and_ignores_dead_previous_target(self):
        state = SimpleNamespace(
            robots=[SimpleNamespace(center=np.array([100., 100.]), hp=200),
                    SimpleNamespace(center=np.array([120., 100.]), hp=200),
                    SimpleNamespace(center=np.array([250., 100.]), hp=200),
                    SimpleNamespace(center=np.array([260., 120.]), hp=20)],
            camera_vision=np.ones((4, 4)),
        )
        self.assertEqual(My_Agent.choose_focus(state, [0, 1], [2, 3]), 3)
        state.robots[3].hp = 0
        self.assertEqual(My_Agent.choose_focus(state, [0, 1], [2], previous=3), 2)

    def test_real_orders_are_legal_and_do_not_change_robot_state(self):
        parameters = Parameters()
        parameters.blue_agents_path = ['src.agents.elite_enemy']
        parameters.eval_blue_agents_path = ['src.agents.elite_enemy']
        env = RMUA_Multi_agent_Env(parameters)
        try:
            env.reset(evaluation=True)
            agent = env.simulator.agents[1]
            state = env.simulator.state
            before = [(r.center.copy(), r.hp) for r in state.robots]
            for _ in range(3):
                orders = agent.decode_actions(state)
                for order in orders.set:
                    self.assertIn(order.x, (-1, 0, 1))
                    self.assertIn(order.y, (-1, 0, 1))
                    self.assertTrue(-180 <= order.rotate <= 180)
                    self.assertIn(order.shoot_target_enemy, (0, 1))
            for (position, hp), robot in zip(before, state.robots):
                np.testing.assert_array_equal(position, robot.center)
                self.assertEqual(hp, robot.hp)
            for enemy in agent.enemy_ids:
                state.robots[enemy].hp = 0
            orders = agent.decode_actions(state)
            self.assertTrue(all(o.x == o.y == o.shoot == 0 for o in orders.set))
            agent.reset()
            self.assertIsNone(agent.focus)
            self.assertEqual(agent.paths, {})
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
