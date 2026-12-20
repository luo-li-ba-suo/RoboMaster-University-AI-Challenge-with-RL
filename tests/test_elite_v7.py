"""Boundaries for Elite v7 support and focus decisions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.src.agents.elite_v7_enemy import EliteV2, EliteV6, My_Agent


class EliteV7Tests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent(0, Parameters())
        self.robots = [SimpleNamespace(center=np.array(xy, dtype=float), hp=200,
                                       friend=i ^ 1, aimed_enemy=None)
                       for i, xy in enumerate([(200, 200), (200, 300), (550, 200), (500, 300)])]
        self.state = SimpleNamespace(robots=self.robots,
                                     map=SimpleNamespace(barriers=[], barriers_mode=[]))
        self.robots[1].aimed_enemy = 3
        self.robots[3].hp = 140

    def target(self):
        with patch.object(EliteV6, '_target', return_value=2):
            return self.agent._target(self.state, 0, [2, 3])

    def test_join_ally_without_breaking_an_existing_lock(self):
        self.assertEqual(self.target(), 3)
        self.robots[3].hp = 141
        self.assertEqual(self.target(), 2)
        self.robots[3].hp = 140
        self.robots[0].aimed_enemy = 2
        self.assertEqual(self.target(), 2)
        self.robots[2].center[0] = 600
        self.assertEqual(self.target(), 3)

    def test_support_requires_two_clear_lanes_and_a_live_partner(self):
        self.robots[1].center[:] = (350, 250)  # directly in our firing lane
        self.assertEqual(self.target(), 2)
        self.robots[1].center[:] = (100, 300)
        self.assertEqual(self.target(), 2)
        self.robots[1].center[:] = (200, 300)
        self.robots[1].hp = 0
        self.assertEqual(self.target(), 2)

    def motion(self, mode='combat', robot_id=0):
        return self.agent._choose_motion(self.state, robot_id, 2, np.zeros(2), np.zeros(2), mode, [])

    def desired_velocity(self, robot_id=0):
        with patch.object(EliteV2, '_choose_motion', autospec=True) as planner:
            self.motion(robot_id=robot_id)
            return planner.call_args.args[5]

    def test_wounded_robot_backs_off_while_healthier_partner_closes(self):
        self.robots[0].hp = 100
        self.assertLess(self.desired_velocity()[0], 0)
        self.robots[1].hp = 80
        self.assertGreater(self.desired_velocity()[0], 0)

    def test_without_cover_hold_default_range(self):
        self.robots[1].center[0] = 100
        self.assertAlmostEqual(self.desired_velocity()[0], 0)
        self.robots[1].center[0] = 200
        self.robots[1].hp = 0
        self.assertAlmostEqual(self.desired_velocity()[0], 0)

    def test_pair_reverses_at_different_times(self):
        self.robots[1].center[:] = (200, 260)
        self.agent.frame = 2
        self.assertGreater(self.desired_velocity(0)[1], 0)
        self.assertLess(self.desired_velocity(1)[1], 0)
        self.agent.frame = 6
        self.assertLess(self.desired_velocity(0)[1], 0)
        self.assertGreater(self.desired_velocity(1)[1], 0)

    def test_escape_and_distant_target_stay_with_v6(self):
        with patch.object(EliteV6, '_choose_motion', return_value=(0, 1)):
            self.assertEqual(self.motion('escape'), (0, 1))
            self.robots[2].center[0] = 596
            self.assertEqual(self.motion(), (0, 1))
