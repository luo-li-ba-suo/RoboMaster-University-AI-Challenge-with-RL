"""Verify post-aim corrections independently of the simulator's route choice."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.src.agents.elite_v4_enemy import My_Agent, EliteV2


class ShotTests(unittest.TestCase):
    def command(self, *, hot=False, angle=0, lateral=1):
        agent = My_Agent.__new__(My_Agent)
        agent.robot_ids, agent.enemy_ids = [0], [1]
        agent.previous, agent.enemy_positions = {}, {}
        agent.last_decisions = {0: {'target': 1}}
        robot = SimpleNamespace(center=np.zeros(2), hp=200, angle=angle, aimed_enemy=1,
                                cannot_shoot_overheating=hot, speed_acceleration=5,
                                drag_acceleration=1, speed_max=10, bullet_speed=125)
        state = SimpleNamespace(robots=[robot, SimpleNamespace(center=np.array([250., 0.]))])
        order = SimpleNamespace(shoot=1, rotate=0., x=0, y=lateral)
        with patch.object(EliteV2, 'decode_actions', return_value=SimpleNamespace(set=[order])):
            agent.decode_actions(state)
        return order

    def test_shooter_translation_is_compensated_in_opposite_direction(self):
        self.assertLess(self.command().rotate, 0)
        self.assertGreater(self.command(lateral=-1).rotate, 0)
        self.assertEqual(self.command(lateral=0).rotate, 0)

    def test_cooling_keeps_original_facing_and_large_error_holds_fire(self):
        self.assertEqual(self.command(hot=True, angle=10).rotate, 0)
        self.assertEqual(self.command(angle=45).shoot, 0)
        self.assertEqual(self.command(angle=5).shoot, 1)
