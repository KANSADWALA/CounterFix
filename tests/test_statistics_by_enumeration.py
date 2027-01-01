"""Independent offline checks for CounterFix's Fisher test and early stopping."""

from collections import Counter
from itertools import combinations

from counterfix.fixes.verify import p_value, settled, wins


def test_fisher_by_direct_enumeration():
    cases = 0
    for base in range(1, 9):
        for changed in range(1, 9):
            for total in range(base + changed + 1):
                # Assign every possible subset of passes to the two groups.
                counts = Counter(
                    sum(i >= base for i in subset)
                    for subset in combinations(range(base + changed), total)
                )
                for x in counts:
                    tail = sum(v for k, v in counts.items() if k >= x)
                    expected = tail / sum(counts.values())
                    assert abs(expected - p_value(total - x, base, x, changed)) < 1e-12
                    cases += 1
    assert cases == 1936


def test_stopping_by_all_possible_completions():
    cases = 0
    for n in range(1, 13):
        for baseline in range(n + 1):
            for done in range(n + 1):
                for passed in range(done + 1):
                    for level in [0.05, 0.05 / 3, 0.01]:
                        outcomes = {
                            wins(baseline, n, passed + i, n, level) for i in range(n - done + 1)
                        }
                        assert settled(baseline, n, passed, done, n, level) == (len(outcomes) == 1)
                        cases += 1
    assert cases == 13647
