"""Summarize matched (seed, patient, stem) observations, without per-patient data."""
from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class Transitions:
    cells: tuple

    @classmethod
    def parse(cls, rows):
        table = {}
        for row in rows:
            i = int(row['before'])
            values = tuple(int(row[f'after{j}']) for j in range(5))
            if i in table or min(values) < 0:
                raise ValueError('Duplicate row or negative count')
            table[i] = values
        if sorted(table) != list(range(5)):
            raise ValueError('Expected rows for zero through four correct responses')
        return cls(tuple(table[i] for i in range(5)))

    @property
    def counts(self):
        return tuple(map(sum, self.cells))

    @property
    def n(self):
        return sum(self.counts)

    @property
    def gained(self):
        return sum(row[4] for row in self.cells[:4])

    @property
    def lost(self):
        return sum(self.cells[4][:4])

    @property
    def net(self):
        return self.gained - self.lost

    @property
    def near_share(self):
        return 100 * self.cells[3][4] / self.gained

    @property
    def partial(self):
        return sum(self.counts[1:4])

    def verify(self, contrast, perf):
        """Reconcile both axes against independently exported strict and individual metrics."""
        if self.n != int(contrast['n']) or self.n == 0:
            raise ValueError('Transition total disagrees with F-C')
        for arm, counts, hits in [('C', self.counts, 'right_hits'),
                                  ('F', tuple(map(sum, zip(*self.cells))), 'left_hits')]:
            if counts[4] != int(contrast[hits]):
                raise ValueError(f'{arm} strict totals disagree')
            correct = sum(i * count for i, count in enumerate(counts))
            if not isclose(100 * correct / (4 * self.n), float(perf[arm]['single'])):
                raise ValueError(f'{arm} individual accuracy disagrees')
        if not isclose(100 * self.net / self.n, float(contrast['pp'])):
            raise ValueError('Net change disagrees with F-C')
        print(f"Newly strict {self.gained}, from three {self.cells[3][4]} ({self.near_share:.2f}%), "
              f"from zero {self.cells[0][4]}/{self.counts[0]}, lost {self.lost}, net {self.net:+d}.")
