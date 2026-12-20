import unittest

from scripts.profile_elite import match


class EliteMatchTests(unittest.TestCase):
    def test_paired_replay(self):
        for red, blue in (('elite_enemy', 'elite_v6_enemy'), ('elite_v6_enemy', 'elite_enemy')):
            with self.subTest(red=red):
                result = match(16101, red, blue)
                self.assertEqual(result, match(16101, red, blue))
                self.assertEqual(len(result['stats']), 4)
                self.assertEqual(len(result['teamwork']), 2)
                for team in result['teamwork']:
                    self.assertEqual(team['steps'], result['first'][0] + 1)
                    self.assertLessEqual(team['focused_volleys'], team['volleys'])
                    self.assertLessEqual(team['focused_volleys'], team['steps'] - team['split'])
                    self.assertLessEqual(team['volleys'] - team['focused_volleys'], team['split'])
                for robot in result['stats']:
                    self.assertEqual(robot['opening'], result['first'][0] + 1)
                    self.assertLessEqual(robot['isolated_loss'], robot['opening_loss'])
                    self.assertLessEqual(robot['slow'], robot['opening'])
                    self.assertLessEqual(robot['turn_loss'], robot['opening_loss'])
                    self.assertLessEqual(robot['opening_loss'], robot['loss'])
                    self.assertLessEqual(robot['crossfire'] + robot['far'], robot['alive'])
                    self.assertLessEqual(robot['cross_loss'] + robot['far_loss'], robot['loss'])
