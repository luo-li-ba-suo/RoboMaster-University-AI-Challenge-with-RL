import unittest

from scripts.profile_elite import match


class EliteMatchTests(unittest.TestCase):
    def test_paired_replay(self):
        for red, blue in (('elite_enemy', 'elite_v2_enemy'), ('elite_v2_enemy', 'elite_enemy')):
            with self.subTest(red=red):
                result = match(5101, red, blue)
                self.assertEqual(result, match(5101, red, blue))
                self.assertEqual(len(result['stats']), 4)
                for robot in result['stats']:
                    self.assertLessEqual(robot['crossfire'] + robot['far'], robot['alive'])
                    self.assertLessEqual(robot['cross_loss'] + robot['far_loss'], robot['loss'])
