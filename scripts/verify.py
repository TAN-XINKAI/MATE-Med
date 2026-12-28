"""Recompute aggregate outcomes without patient-level data."""
import csv
from pathlib import Path
from statistics import mean
data=Path(__file__).resolve().parents[1]/"results"
def read(name):
    with (data/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
runs=read("by_seed.csv")
summary={r["arm"]:float(r["all4"]) for r in read("performance.csv")}
for m,v in summary.items():
    x=[float(r["all4"]) for r in runs if r["arm"]==m]
    assert len(x)==5 and abs(mean(x)-v)<1e-6
for row in read("comparisons.csv"):
    m,n=row["contrast"].split("-")
    diff=summary[m]-summary[n]
    assert abs(diff-float(row["delta"]))<1e-6
    print(f"{m} vs {n}  {diff:+.2f} pp")
assert round(summary["F"]-summary["C"],2)==3.26
