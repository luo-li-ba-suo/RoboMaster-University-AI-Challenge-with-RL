"""Exercise the forecasting gate, evasion timing and stationary fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.src.agents.elite_enemy import EliteV9, My_Agent


class EliteV10Tests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent(0, Parameters())
        self.state = SimpleNamespace(robots=[
            SimpleNamespace(center=np.array(xy, dtype=float), speed_acceleration=5.)
            for xy in [(100, 100), (150, 270), (450, 100), (440, 270)]])
        n = self.agent.windows[2].maxlen
        dx = np.resize([0., 5., 10., 5., 0., -5., -10., -5.], n - 1)
        self.path = np.column_stack((200 + np.cumsum(np.r_[0., dx]), 50 + 5 * np.arange(n)))

    def test_only_weaving_axis_predicts_a_reversal(self):
        self.assertIsNone(self.agent._project(self.path[:-1]))
        reliable, estimate = self.agent._project(self.path)
        np.testing.assert_equal(reliable, [True, False])
        self.agent.windows[2].extend(self.path)
        velocity = self.path[-1] - self.path[-2]
        lead = self.agent._lead_velocity(2, velocity)
        self.assertAlmostEqual(lead[0], estimate[0])
        self.assertAlmostEqual(lead[1], 5.)
        self.assertIsNone(self.agent._project(np.zeros_like(self.path)))
        broken = self.path.copy()
        broken[-1, 0] += 12
        self.assertIsNone(self.agent._project(broken))

    def test_team_samples_once_and_rechecks_on_next_step(self):
        with patch.object(EliteV9, 'decode_actions'):
            for point in self.path:
                self.state.robots[2].center[:] = point
                self.agent.decode_actions(self.state)
            with patch.object(self.agent, '_project', wraps=self.agent._project) as project:
                self.agent._strafe_sign(0, 2)
                self.agent._strafe_sign(1, 2)
                self.assertEqual(project.call_count, 1)
                self.agent.decode_actions(self.state)
                self.assertFalse(self.agent.forecasts)
        self.agent.reset()
        self.assertFalse(self.agent.windows[2])
        self.assertFalse(self.agent.duel_until)

    def test_weave_expires_and_uses_the_original_rhythm(self):
        self.agent.windows[2].extend(self.path)
        self.agent._strafe_sign(0, 2)
        self.agent.forecasts.clear()
        self.agent.windows[2].clear()
        signs = []
        for t in range(14):
            self.agent.frame = t
            signs.append(self.agent._strafe_sign(0, 2))
        self.assertEqual(sum(signs), 0)
        self.agent.frame = 14
        self.assertEqual(self.agent._strafe_sign(0, 2), EliteV9._strafe_sign(self.agent, 0, 2))

    def test_nudge_only_when_stopped_and_both_substeps_have_room(self):
        def move(mode='combat'):
            return self.agent._choose_motion(self.state, 0, 2, np.zeros(2), np.zeros(2), mode, [])

        with patch.object(EliteV9, '_choose_motion', return_value=(0, 0)):
            self.assertEqual(move(), (0, 0))
            self.agent.duel_until[0] = 14
            self.assertEqual(move('escape'), (0, 0))
            with patch.object(self.agent, '_clearance', return_value=12):
                self.assertEqual(abs(move()[1]), 1)
            with patch.object(self.agent, '_clearance', side_effect=lambda s, i, p: -1 if p[1] == 100 else 10):
                self.assertEqual(move(), (0, 0))

    def test_solo_play_cancels_weave_and_keeps_endgame_lead(self):
        self.agent.windows[2].extend(self.path)
        self.agent._strafe_sign(0, 2)
        self.assertIn(0, self.agent.duel_until)
        self.agent.solo_tracks[2] = list(self.path[-3:])
        velocity = self.path[-1] - self.path[-2]
        expected = EliteV9._lead_velocity(self.agent, 2, velocity)
        np.testing.assert_equal(self.agent._lead_velocity(2, velocity), expected)
        with patch.object(EliteV9, '_choose_motion', return_value=(0, 0)):
            move = self.agent._choose_motion(self.state, 0, 2, np.zeros(2), np.zeros(2), 'combat', [])
        self.assertEqual(move, (0, 0))
        self.assertFalse(self.agent.duel_until)
        self.assertEqual(self.agent._strafe_sign(0, 2), EliteV9._strafe_sign(self.agent, 0, 2))
