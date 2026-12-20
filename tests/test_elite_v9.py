"""Check per-team sampling, axis selection and the legacy comeback path."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.src.agents.elite_v9_enemy import EliteV8, My_Agent


class EliteV9Tests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent(0, Parameters())
        self.state = SimpleNamespace(robots=[SimpleNamespace(center=np.zeros(2)) for _ in range(4)])

    def observe(self, *points):
        with patch.object(EliteV8, 'decode_actions') as decode:
            for point in points:
                self.state.robots[2].center[:] = point
                self.agent.decode_actions(self.state)
            self.assertEqual(decode.call_count, len(points))

    def test_one_snapshot_per_step_and_no_cross_game_history(self):
        self.observe((90, 0), (100, 5))
        self.assertEqual(len(self.agent.tracks[2]), 2)
        np.testing.assert_equal(self.agent.tracks[2][0], [90, 0])
        np.testing.assert_equal(self.agent.tracks[3][0], [0, 0])
        v = np.array([10., 5.])
        np.testing.assert_equal(self.agent._lead_velocity(2, v), v)
        self.agent.reset()
        self.assertFalse(self.agent.tracks[2])

    def test_strafing_on_one_axis_and_straight_motion_on_the_other(self):
        dx = [-10, -5, 0, 5, 10, 5, 0, -5, -10, -5, 0, 5]
        x = 100 + np.cumsum([0] + dx)
        self.observe(*zip(x, range(100, 221, 10)))
        # Six completed forecasts favor the turn model on X, two favor linear.
        v = np.array([5., 10.])
        np.testing.assert_allclose(self.agent._lead_velocity(2, v), [14., 10.])
        self.observe((100, 230))
        np.testing.assert_equal(self.agent._lead_velocity(2, np.array([10., 10.])), [0., 10.])
        self.observe(*[(100 + i * 10, 230 + i * 10) for i in range(1, 14)])
        np.testing.assert_equal(self.agent._lead_velocity(2, np.array([10., 10.])), [10., 10.])

    def test_solo_uses_v8_even_if_linear_would_win(self):
        self.observe(*[(10 * i, 10 * i) for i in range(13)])
        self.agent.solo_tracks[2] = [np.array([10. * i, 10. * i]) for i in range(3)]
        np.testing.assert_equal(self.agent._lead_velocity(2, np.array([10., 10.])), [0., 0.])
