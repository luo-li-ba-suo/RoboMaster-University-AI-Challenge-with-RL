"""Solo targeting and lead compensation after losing a teammate."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.src.agents.elite_v8_enemy import EliteV7, My_Agent


class EliteV8Tests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent(0, Parameters())
        self.robots = [SimpleNamespace(center=np.array(xy, dtype=float), hp=200,
                                       friend=i ^ 1, aimed_enemy=None)
                       for i, xy in enumerate([(100, 100), (100, 400), (450, 100), (400, 200)])]
        self.robots[1].hp = 0
        self.state = SimpleNamespace(robots=self.robots,
                                     map=SimpleNamespace(barriers=[], barriers_mode=[]))

    def target(self):
        enemies = [j for j in (2, 3) if self.robots[j].hp > 0]
        return self.agent._target(self.state, 0, enemies)

    def test_lock_bonus_and_lane_limit(self):
        self.robots[0].aimed_enemy = 2
        self.robots[3].hp = 180
        self.assertEqual(self.target(), 2)
        self.robots[3].hp = 140
        self.assertEqual(self.target(), 3)
        self.robots[3].center[0] = 510
        self.assertEqual(self.target(), 2)
        self.robots[2].center[0] = 510
        with patch.object(EliteV7, '_target', return_value=3):
            self.assertEqual(self.target(), 3)

    def test_no_change_before_disadvantage_or_in_direct_duel(self):
        with patch.object(EliteV7, '_target', return_value=2):
            for ally, enemy in [(200, 200), (200, 0), (0, 0)]:
                self.robots[1].hp, self.robots[3].hp = ally, enemy
                self.assertEqual(self.target(), 2)
        self.assertFalse(self.agent.solo_tracks)

    def test_three_samples_then_duel_and_reset(self):
        velocity = np.array([10., 5.])
        self.target()
        self.robots[2].center += [5, 0]
        self.target()
        np.testing.assert_equal(self.agent._lead_velocity(2, velocity), velocity)
        self.robots[3].hp = 0
        self.robots[2].center += velocity
        self.agent.focus = 2
        self.target()
        np.testing.assert_allclose(self.agent._lead_velocity(2, velocity), [0, 14])
        self.agent.reset()
        self.assertFalse(self.agent.solo_tracks)
        np.testing.assert_equal(self.agent._lead_velocity(2, velocity), velocity)
