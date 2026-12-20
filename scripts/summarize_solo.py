"""Compare both controllers when the same side enters a 1v2 after swapping teams."""
import argparse
import json
from pathlib import Path


def summarize(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault(row['seed'], []).append(row)
    totals = {}
    skipped = []
    for seed, games in sorted(pairs.items()):
        if len(games) != 2 or (games[0]['red'], games[0]['blue']) != (games[1]['blue'], games[1]['red']):
            raise ValueError(f'Expected a swapped pair for seed {seed}')
        a, b = games
        if a['first'] != b['first'] or a['teamwork'] != b['teamwork']:
            raise ValueError(f'Different openings for seed {seed}')
        if a['solo'] is None and b['solo'] is None:
            skipped.append(seed)
            continue
        if not all(g['solo'] for g in games) or any(
                a['solo'][key] != b['solo'][key] for key in ('robot', 'start', 'hp')):
            raise ValueError(f'Different 1v2 entries for seed {seed}')
        for game in games:
            solo = game['solo']
            i = solo['robot']
            team = 'red' if i < 2 else 'blue'
            result = game['win'] if team == 'red' else -game['win']
            stats = totals.setdefault(game[team], dict(games=0, wins=0, draws=0, duels=0,
                                                        duel_hp=0, switches=0, steps=0))
            stats['games'] += 1
            stats['wins'] += int(result > 0)
            stats['draws'] += int(result == 0)
            stats['switches'] += solo['switches']
            stats['steps'] += solo['steps']
            hp = solo['end_hp']
            if hp[i] > 0 and sum(h > 0 for h in hp) == 2:
                stats['duels'] += 1
                stats['duel_hp'] += hp[i]
    return dict(teams=totals, no_solo_seeds=skipped)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Swapped match JSON from profile_elite.py')
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.results.read_text(encoding='utf-8'))), indent=2))
