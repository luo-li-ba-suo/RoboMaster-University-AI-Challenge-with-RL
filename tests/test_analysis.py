import json
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.analyze_elite import aggregate, snapshot


class AnalysisTests(unittest.TestCase):
    def test_simultaneous_elimination_is_separate_from_one_sided_elimination(self):
        rows = [
            dict(seed=1, win=1, loss=0, draw=0, steps=40, red_hp=[20, 0], blue_hp=[0, 0]),
            dict(seed=2, win=1, loss=0, draw=0, steps=50, red_hp=[0, 0], blue_hp=[0, 0]),
            dict(seed=3, win=1, loss=0, draw=0, steps=3581, red_hp=[60, 0], blue_hp=[40, 0]),
        ]
        group = aggregate(rows)['elite_loss']
        self.assertEqual(group['count'], 3)
        self.assertEqual(group['elite_eliminated'], 1)
        self.assertEqual(group['simultaneous_elimination'], 1)
        self.assertEqual(group['both_teams_survived'], 1)
        self.assertIsNone(aggregate(rows)['elite_win']['median_steps'])

    def test_snapshot_is_json_serializable_and_does_not_alias_positions(self):
        robot = SimpleNamespace(center=np.array([10, 20]), hp=200, bullet=500, aimed_enemy=np.int64(1))
        data = snapshot(SimpleNamespace(robots=[robot]))
        self.assertEqual(json.loads(json.dumps(data))[0]['aimed_enemy'], 1)
        data[0]['xy'][0] = 999
        np.testing.assert_array_equal(robot.center, [10, 20])


if __name__ == '__main__':
    unittest.main()
