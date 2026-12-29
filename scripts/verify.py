"""Check public aggregates and confidence contrasts with the Python standard library."""
from pathlib import Path
from statistics import mean, stdev
import csv
from transitions import Transitions
from math import isclose

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-8):
        raise ValueError(f"{x} != {y}")


def holm(rows, p, adj):
    high = 0.
    for i, r in enumerate(sorted(rows, key=lambda t: float(t[p]))):
        high = max(high, min(1., (len(rows) - i) * float(r[p])))
        close(high, r[adj])


def verify():
    perf = {r["arm"]: r for r in read("performance")}
    seed = read("seed_metrics")
    expected = {(m, str(s)) for m in perf for s in [63, 107, 211, 337, 461]}
    legacy = {(r['arm'], r['seed']): r['all4'] for r in read("by_seed")}
    if {(r["arm"], r["seed"]) for r in seed} != expected or len(seed) != len(expected):
        raise ValueError("Missing or duplicate seeds")
    for r in seed:
        close(legacy[r["arm"], r["seed"]], r["strict"])
    for arm, row in perf.items():
        for col, dest in [("strict", "all4"), ("individual", "single"),
                          ("unseen", "new"), ("repeated_wrong", "wrong"), ("both", "both")]:
            values = [float(r[col]) for r in seed if r["arm"] == arm]
            if dest == "both":
                row[dest] = mean(values)
            else:
                close(mean(values), row[dest])
            if dest == "all4":
                close(stdev(values), row["sd"])
        print(f"{arm:4s} strict {float(row['all4']):.2f} ± {float(row['sd']):.2f}%"
              f"   both unseen {row['both']:.2f}%")
    exact = read('exact_paired')
    for family, count in [('main', 1), ('direction', 2), ('budget', 4), ('expression', 12)]:
        group = [r for r in exact if r["family"] == family]
        close(len(group), count)
        holm(group, 'p_exact', 'holm_exact')
    for r in exact:
        close(100*(int(r['left_hits']) - int(r['right_hits']))/int(r['n']), r['pp'])
    for r in read('comparisons'):
        left, right = r['contrast'].split('-')
        close(float(perf[left]['all4']) - float(perf[right]['all4']), r['delta'])
        new = next(t for t in exact if t['test'] == r['contrast'])
        for src, dst in [('delta', 'pp'), ('lo', 'lo'), ('hi', 'hi')]:
            close(r[src], new[dst])
    for name, metric in [('both', 'both'), ('mean', 'new')]:
        r = next(t for t in exact if t['test'] == name)
        for m, h in [('F', 'left_hits'), ('C', 'right_hits')]:
            close(perf[m][metric], 100*int(r[h])/int(r['n']))
    trans = Transitions.parse(read('transitions'))
    trans.verify(next(r for r in exact if r['test'] == 'F-C'), perf)
    runs = read("full_by_seed")
    full = {r['arm']: r for r in read('full_metrics')}
    for arm, row in full.items():
        for metric in row.keys() - {'arm'}:
            values = [float(r['value']) for r in runs if r['arm'] == arm and r['metric'] == metric]
            close(len(values), 5)
            close(mean(values), row[metric])
    paired = read("full_paired")
    for r in paired:
        a, b = r["compare"].split("-")
        close(float(full[a][r['metric']]) - float(full[b][r['metric']]), r["pp"])
    ext = [r for r in paired if r['p'] and r['metric'] != "all4"]
    # Keep study-wide adjusted values. The four published rows are a subset.
    close(len(ext), 4)
    high = 0.
    for i, item in enumerate(sorted(ext, key=lambda r: float(r['p']))):
        p, adj = float(item['p']), float(item['holm'])
        high = max(high, min(1., (4-i)*p))
        if not high <= adj <= min(1., 8*p):
            raise ValueError("Invalid archived Holm bound")
    reg = {r["arm"]:r for r in read("regrouping")}
    for a in ("C","F"):
        close(reg[a]["strict"], perf[a]["all4"])
    excess = next(r for r in read("focus_paired") if r["name"]=="excess")
    close(float(reg["F"]["strict"])-float(reg["C"]["strict"]) -
          (float(reg["F"]["expected"])-float(reg["C"]["expected"])),excess["delta"])
    print("PASS | Seed means, SDs, paired contrasts, Holm families and transition counts.")


if __name__ == "__main__":
    verify()
