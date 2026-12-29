"""Recompute aggregate statistics from an authorized, aligned prediction tensor."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np


def exact_signed(counts):
    """Two-sided paired sign flips via integer convolution, ignoring zero shifts."""
    freq = Counter({0: 1})
    for delta in counts.tolist():
        if not delta:
            continue
        fresh = Counter()
        for total, multiplicity in freq.items():
            fresh[total - delta] += multiplicity
            fresh[total + delta] += multiplicity
        freq = fresh
    return sum(n for m, n in freq.items() if abs(m) >= abs(counts.sum())) / sum(freq.values())


def holm(rows):
    high = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x['p_exact'])):
        high = max(high, min(1., row['p_exact'] * (len(rows) - i)))
        row['holm_exact'] = high


def stats(family, name, x, y):
    # A patient keeps all five seeds, question stems and formats in each draw.
    z = (x.astype(int) - y.astype(int)).reshape(5, 72, -1)
    counts = z.sum(axis=(0, 2))
    pp = 100. * counts / (5 * z.shape[-1])
    rng = np.random.default_rng(431)
    ids = rng.integers(72, size=(20000, 72))
    lo, hi = np.percentile(pp[ids].mean(1), [2.5, 97.5])
    return dict(family=family, test=name, n=x.size, left_hits=int(x.sum()),
                right_hits=int(y.sum()), pp=float(pp.mean()), lo=float(lo),
                hi=float(hi), p_exact=exact_signed(counts))


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyse(source, folder):
    with np.load(source, allow_pickle=False) as z:
        pred, labels, names, seeds = (z[k] for k in ("pred", "labels", "arms", "seeds"))
    arms = set("CFJV") | {f"{m}{n}" for m in "MU" for n in (6, 12, 24, 48)}
    if (pred.shape != (12, 5, 72, 8, 4) or labels.shape != (72,) or
            names.shape != (12,) or set(names) != arms or
            list(seeds) != [63, 107, 211, 337, 461] or
            not np.isin(pred, [0, 1, 2, 3]).all() or
            not np.array_equal(np.sort(labels), np.repeat([1, 2, 3], 24))):
        raise ValueError("Expected complete study tensors, see docs/REPRODUCE.md")
    correct = {str(name): row == labels[None, :, None, None] for name, row in zip(names, pred)}
    folder.mkdir(exist_ok=True, parents=True)
    summary = []
    for name, row in zip(names, pred):
        hits = correct[name]
        for i, seed in enumerate(seeds):
            h, r = hits[i], row[i]
            wrong = (r == r[..., :1]).all(-1) & (r[..., 0] != 0) & ~h[..., 0]
            summary.append(dict(arm=name, seed=seed, strict=h.all(-1).mean()*100,
                                individual=h.mean()*100, unseen=h[..., 2:].mean()*100,
                                both=h[..., 2:].all(-1).mean()*100, repeated_wrong=wrong.mean()*100))
    dump(folder / "seed_metrics.csv", summary)
    comparisons = []
    for family, pairs in [
        ("main", [("F", "C")]),
        ("direction", [("F", "V"), ("F", "J")]),
        ("budget", [(f"U{n}", f"M{n}") for n in (6, 12, 24, 48)]),
    ]:
        rows = [stats(family, a+"-"+b, correct[a].all(-1), correct[b].all(-1))
                for a, b in pairs]
        holm(rows)
        comparisons.extend(rows)
    x, y = correct["F"], correct["C"]
    rows = [stats("expression", f"Q{j+1}", x[:, :, j].all(-1), y[:, :, j].all(-1))
            for j in range(8)]
    for key, fn in [("suffix", lambda h: h[..., 2]), ("prefix", lambda h: h[..., 3]),
                    ("mean", lambda h: h[..., 2:]), ("both", lambda h: h[..., 2:].all(-1))]:
        rows.append(stats("expression", key, fn(x), fn(y)))
    holm(rows)
    dump(folder / "exact_paired.csv", comparisons + rows)
    # Preserve the four marginal hit rates within each patient and run.
    null = [dict(arm=k, strict=100*h.all(-1).mean(),
                 expected=100*h.mean(axis=2).prod(axis=-1).mean())
            for k,h in (("C", y), ("F", x))]
    dump(folder / "regrouping.csv", null)
    table = np.zeros((5, 5), dtype=int)
    np.add.at(table, (y.sum(-1), x.sum(-1)), 1)
    dump(folder / "transitions.csv", [
        dict(before=i, **{f"after{j}": v for j, v in enumerate(row)}) for i, row in enumerate(table)
    ])
    print("Wrote aggregate tables only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyse(args.source, args.out)
