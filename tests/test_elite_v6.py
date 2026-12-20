"""Regression cases for v6 movement history and target selection."""
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.src.agents.elite_v6_enemy import My_Agent, EliteV5


class EliteV6Tests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent(0, Parameters())
        self.agent.frame = 30
        self.state = SimpleNamespace(
            robots=[SimpleNamespace(center=np.array(xy, dtype=float), hp=200)
                    for xy in [(0, 0), (150, 0), (300, 0), (0, 360)]],
            map=SimpleNamespace(barriers=[], barriers_mode=[]))

    def test_orbit_is_not_a_stall_but_stationary_robot_still_escapes(self):
        agent = self.agent
        trail = [np.array([min(t, 19 - t) * 6., 0.]) for t in range(19)]
        agent.history[0] = deque(trail, maxlen=20)
        self.assertIsNone(agent._recover(self.state, 0, False))
        self.assertEqual(agent.escape_attempt[0], 0)
        for _ in range(19):
            agent.frame += 1
            move = agent._recover(self.state, 0, False)
        self.assertIsNotNone(move)
        self.assertEqual(agent.escape_attempt[0], 1)

    def test_switch_only_when_alternative_has_a_clear_lane(self):
        self.agent.focus = 2
        self.assertEqual(self.agent._target(self.state, 0, [2, 3]), 3)
        self.state.robots[3].center[1] = 420
        self.assertEqual(self.agent._target(self.state, 0, [2, 3]), 2)
        self.state.robots[1].center[1] = 80
        self.state.robots[3].center[1] = 360
        self.assertEqual(self.agent._target(self.state, 0, [2, 3]), 2)

    def test_long_shot_gate_does_not_force_fire(self):
        self.agent.last_decisions[0] = {'target': 2}
        order = SimpleNamespace(shoot=1, rotate=5)
        with patch.object(EliteV5, 'decode_actions', return_value=SimpleNamespace(set=[order])):
            self.state.robots[2].center[0] = 401
            self.agent.decode_actions(self.state)
            self.assertEqual(order.shoot, 0)
            self.state.robots[2].center[0] = 400
            self.agent.decode_actions(self.state)
            self.assertEqual(order.shoot, 0)
            order.shoot = 1
            self.agent.decode_actions(self.state)
            self.assertEqual(order.shoot, 1)
