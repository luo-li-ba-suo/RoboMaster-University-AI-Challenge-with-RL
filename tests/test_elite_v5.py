"""Elite v5 keeps the old escape and blocked-path planner."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robomaster2D.envs.src.agents.elite_v5_enemy import My_Agent, EliteV2, EliteV4


class SpacingTests(unittest.TestCase):
    def setUp(self):
        self.agent = My_Agent.__new__(My_Agent)
        self.agent.orbit = {0: 1}
        self.target = np.array([310., 0.])
        self.state = SimpleNamespace(robots=[SimpleNamespace(center=np.zeros(2)),
                                             SimpleNamespace(center=self.target)])

    def move(self, mode='combat'):
        return self.agent._choose_motion(self.state, 0, 1, np.zeros(2), np.zeros(2), mode, [1])

    def test_range_control_and_orbit_reversal(self):
        with patch.object(self.agent, '_clear_line', return_value=True), \
             patch.object(self.agent, '_clearance', side_effect=[10, -1]), \
             patch.object(EliteV2, '_choose_motion') as planner:
            self.move()
            x, y = planner.call_args.args[5]
            self.assertLess(x, 0)
            self.assertGreater(y, 0)
            self.target[0] = 390
            self.move('approach')
            x, y = planner.call_args.args[5]
            self.assertGreater(x, 0)
            self.assertLess(y, 0)

    def test_fallback(self):
        with patch.object(EliteV4, '_choose_motion', return_value=(1, 0)), \
             patch.object(self.agent, '_clear_line', return_value=False):
            self.assertEqual(self.move(), (1, 0))
            self.assertEqual(self.move('escape'), (1, 0))
