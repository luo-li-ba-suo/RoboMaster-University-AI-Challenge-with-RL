import unittest

from scripts.profile_elite import match


class EliteMatchTests(unittest.TestCase):
    def test_paired_replay(self):
        for red, blue in (('elite_enemy', 'elite_v4_enemy'), ('elite_v4_enemy', 'elite_enemy')):
            with self.subTest(red=red):
                result = match(11101, red, blue)
                self.assertEqual(result, match(11101, red, blue))
                self.assertEqual(len(result['stats']), 4)
                for robot in result['stats']:
                    self.assertEqual(robot['opening'], result['first'][0] + 1)
                    self.assertLessEqual(robot['isolated_loss'], robot['opening_loss'])
                    self.assertLessEqual(robot['slow'], robot['opening'])
                    self.assertLessEqual(robot['turn_loss'], robot['opening_loss'])
                    self.assertLessEqual(robot['opening_loss'], robot['loss'])
                    self.assertLessEqual(robot['crossfire'] + robot['far'], robot['alive'])
                    self.assertLessEqual(robot['cross_loss'] + robot['far_loss'], robot['loss'])
