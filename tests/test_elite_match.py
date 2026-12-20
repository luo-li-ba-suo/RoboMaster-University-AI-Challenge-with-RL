import unittest

from scripts.profile_elite import match
from scripts.summarize_solo import summarize


class EliteMatchTests(unittest.TestCase):
    def test_paired_replay(self):
        entries = []
        games = []
        for red, blue in (('elite_v8_enemy', 'elite_v7_enemy'), ('elite_v7_enemy', 'elite_v8_enemy')):
            with self.subTest(red=red):
                result = match(18101, red, blue)
                self.assertEqual(result, match(18101, red, blue))
                games.append(result)
                solo = result['solo']
                self.assertEqual(solo['start'], result['first'][0] + 1)
                self.assertEqual(sum(solo['exposure']), solo['steps'])
                i = solo['robot']
                self.assertEqual(sum(solo['losses']), solo['hp'][i] - solo['end_hp'][i])
                entries.append((i, solo['start'], solo['hp'], result['teamwork']))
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
        self.assertEqual(entries[0], entries[1])
        totals = summarize(games)['teams']
        self.assertEqual(set(totals), {'elite_v8_enemy', 'elite_v7_enemy'})
        self.assertTrue(all(stats['games'] == 1 for stats in totals.values()))
        games[0]['solo']['hp'][0] += 20
        with self.assertRaisesRegex(ValueError, 'Different 1v2 entries'):
            summarize(games)

    def test_v9_replay(self):
        for red, blue in (('elite_v9_enemy', 'elite_v8_enemy'), ('elite_v8_enemy', 'elite_v9_enemy')):
            with self.subTest(red=red):
                result = match(20101, red, blue)
                self.assertEqual(result, match(20101, red, blue))

    def test_v10_replay(self):
        for red, blue in (('elite_enemy', 'elite_v9_enemy'), ('elite_v9_enemy', 'elite_enemy')):
            with self.subTest(red=red):
                result = match(22101, red, blue)
                self.assertEqual(result, match(22101, red, blue))
                for robot in result['stats']:
                    self.assertLessEqual(robot['stop'], robot['slow'])
                    self.assertLessEqual(robot['stop_loss'], robot['slow_loss'])
                    self.assertLessEqual(robot['slow_escape'], robot['escape_open'])
                    self.assertLessEqual(robot['slow_escape_loss'], robot['slow_loss'])
