"""Recompute the reported follow-up counts and reward gaps from frozen records."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[2] / 'rebuttal_results'


def read(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def select(rows, **criteria):
    return [row for row in rows if all(row[k] == str(v) for k, v in criteria.items())]


def count(rows, field):
    return sum(int(row[field]) for row in rows)


def average(rows, field):
    return mean(float(row[field]) for row in rows)


def check():
    # Number of settings, repeats per setting, and keys identifying a setting.
    designs = {
        'driving': (11, 200, ['n', 'noise']),
        'ci_point': (9, 200, ['case', 'n']),
        'calibration': (12, 200, ['case', 'separation', 'n_per_law']),
        'categorical': (90, 20, ['domain', 'model', 'n']),
        'misspecification': (18, 200, ['graph', 'n']),
        'continuous': (9, 200, ['bins', 'n']),
        'scalability_local': (240, 10, ['candidate_scope', 'nodes', 'model', 'n']),
    }
    trials = {}
    for name, (settings, repeats, keys) in designs.items():
        rows = read(RESULTS / 'followup' / (name + '_trials.csv'))
        trials[name] = rows
        identities = [tuple(row[key] for key in keys) for row in rows]
        assert set(Counter(identities).values()) == {repeats}
        assert len(set(identities)) == settings
        assert len(set(zip(identities, (int(row['trial']) for row in rows)))) == len(rows)
        assert {int(row['trial']) for row in rows} == set(range(repeats))
    assert sum(map(len, trials.values())) == 16000

    clean = select(trials['driving'], noise='0.0', n=20000)
    deployed = select(clean, deploy=1)
    small = select(trials['driving'], noise='0.0', n=1000)
    noisy = select(trials['driving'], noise=0.2, n=20000, deploy=1)
    assert len(deployed) == 197 and len(noisy) == 194
    assert count(clean, 'type_i') == 3 and count(small, 'type_ii') == 165
    assert count(clean + small, 'untestable') == 0
    assert round(average(deployed, 'replay_gap'), 6) == .000123
    assert round(average(deployed, 'direct_gap'), 6) == .057591
    assert round(average(clean, 'direct_fallback_gap'), 6) == .000988
    assert round(average(noisy, 'sensed_replay_gap'), 6) == .003010

    for n, successes, gap in [(20, 190, .03162), (100, 200, .01301), (1000, 200, .00413)]:
        rows = select(trials['calibration'], case='submitted_teleop', n_per_law=n)
        assert len(rows) == 200 and count(rows, 'effect_correct') == successes
        assert round(average(rows, 'policy_gap'), 5) == gap
    for graph, gap in [('correct_graph', .000946), ('reverse_ZX', .076008)]:
        rows = select(trials['misspecification'], graph=graph, n=20000)
        assert count(rows, 'c1_correct') == 199
        assert round(average(rows, 'assumed_graph_c3_gap_given_target'), 6) == gap
    cases = [(select(trials['categorical'], domain=8, n=10000), 0)]
    for bins, successes in [(3, 11), (5, 1), (9, 0)]:
        cases.append((select(trials['continuous'], bins=bins, n=10000), successes))
    for rows, successes in cases:
        assert len(rows) == 200 and count(rows, 'c1_correct') == successes
        assert count(rows, 'c2_correct_given_target') == 200

    timing = read(RESULTS / 'followup' / 'scalability_original.csv')
    assert len(timing) == 24
    done = select(timing, nodes=12, status='completed')
    assert len(done) == 3 and round(average(done, 'seconds'), 2) == 13.64
    assert len(select(timing, nodes=15, status='timeout')) == 3
    assert all(float(row['time_limit']) == 15 for row in timing)
    local = select(trials['scalability_local'], nodes=50, n=20000, candidate_scope='all')
    assert len(local) == 100 and count(local, 'correct') == 96 and average(local, 'ci_tests') == 71.1

    point = read(RESULTS / 'point_task_aggregate.csv')
    assert len(point) == 9 and sum(int(row['trials']) for row in point) == 900
    assert {row['case']: float(row['end_to_end_accuracy']) for row in select(point, n=10000)} == {
        'Tele-op single': .99, 'Tele-op multi': .98, 'NDE no bow': .96}
    print('Verified 16,000 follow-up trials, 24 timing records, and nine point-task aggregates.')


if __name__ == '__main__':
    check()
