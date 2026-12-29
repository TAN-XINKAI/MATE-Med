"""Offline validation of links, SVGs, bilingual parity and displayed numerical claims."""
import csv
import argparse
import json
import subprocess
if __package__:
    from .transitions import Transitions
else:
    from transitions import Transitions
from pathlib import Path
import re
from statistics import mean
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def require(how, msg):
    if not how:
        raise ValueError(msg)


def rows(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def links(source):
    for cell in re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', source):
        yield "".join(cell)


def expressions(source, name):
    """Extract GitHub math fences, display blocks and simple inline expressions."""
    pending, buffer, found = None, [], []
    for n, line in enumerate(source.splitlines(), 1):
        where = f"{name}:{n}"
        s = line.strip()
        if pending:
            if s == pending:
                if math_block:
                    found.append([start, "\n".join(buffer), True])
                pending = None
            elif math_block:
                buffer.append(line)
        elif s.startswith("```") or s == "$$":
            pending = "$$" if s == "$$" else "```"
            math_block = s in ("```math", "$$")
            start, buffer = where, []
        else:
            s = re.sub(r"`[^`]*`", "", line)
            parts = s.split("$")
            require(len(parts) % 2, where + " unmatched dollar sign")
            found.extend([where, math, False] for math in parts[1::2])
    require(pending is None, f"{name} unclosed block")
    for where, expr, _ in found:
        require(expr.strip() and "<" not in expr and
                not re.search(r"\\(?:operatorname|def|newcommand|require|href)\b", expr),
                where + " unsafe macro, raw '<' or empty math")
        depth = 0
        for char in re.sub(r"\\[{}]", "", expr):
            depth += (char == "{") - (char == "}")
            require(depth >= 0, where + " extra closing brace")
        require(depth == 0, where + " unclosed brace")
        require(expr.count(r"\left") == expr.count(r"\right"), where + " unpaired delimiters")
    return found


def check_claims(en, zh):
    m = Transitions.parse(rows("transitions.csv"))
    perf = {r['arm']: r for r in rows("performance.csv")}
    c, f = (float(perf[a]["all4"]) for a in "CF")
    v = float(perf["V"]["all4"])
    any_correct = 100 * (m.n - m.counts[0]) / m.n
    claims = [f"{any_correct:.2f}", f"{round(any_correct, 2)-round(c, 2):.2f}",
              f"{100*m.partial/m.n:.2f}", f"{f-v:.2f}", f"{f-c:.2f}",
              f"{m.near_share:.2f}%", str(m.gained), str(m.lost), str(m.net),
              str(m.cells[3][4]), str(m.cells[0][4]), str(m.counts[0]), f"{m.n:,}"]
    require(m.n == 72 * 8 * len([r for r in rows("seed_metrics.csv") if r["arm"] == "C"]),
            "Wrong group denominator")
    for arm in "CF":
        claims.append(str(round(float(perf[arm]["wrong"]) * m.n / 100)))
    for page in (en, zh, (ROOT / "docs/RESULTS.md").read_text(encoding="utf8")):
        for claim in claims:
            require(re.search(r"(?<![\d.])" + re.escape(claim) + r"(?!\d)", page),
                    "Missing transition or accuracy claim " + claim)
    guide = (ROOT / "docs/RESULTS.md").read_text(encoding="utf8")
    for claim in (f"{m.n-m.counts[0]:,}", f"{m.counts[4]:,}", f"{m.partial:,}",
                  str(m.counts[3]), f"{100*m.cells[3][4]/m.counts[3]:.2f}%"):
        require(claim in guide, "Missing conditional count " + claim)
    for arm, zero in zip("CF", (m.counts[0], sum(row[0] for row in m.cells))):
        summary = next(r for r in rows("focus_summary.csv") if r["arm"] == arm)
        require(abs(float(summary["never"]) - 100 * zero / m.n) < 1e-8,
                "All-wrong count disagrees with focus summary")
    version = re.search(r'^version = "([^"]+)"', (ROOT / 'pyproject.toml').read_text(),
                        re.MULTILINE)[1]
    require(all('version = {' + version + '}' in page for page in [en, zh]) and
            f"version: {version}" in (ROOT / "CITATION.cff").read_text(encoding="utf8") and
            f"## {version}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf8"),
            "Version mismatch")


def validate(file):
    s = file.read_text(encoding="utf-8")
    for href in links(s):
        if href.startswith("https://"):
            continue
        dest, _, anchor = href.partition("#")
        path = (file.parent / dest).resolve() if dest else file
        require(path.is_relative_to(ROOT) and path.exists(), href)
        if not anchor:
            continue
        code = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            m = re.fullmatch(r"L(\d+)-L(\d+)", anchor)
            require(m and 0 < int(m[1]) <= int(m[2]) <= len(code.splitlines()), href)
        else:
            headings = re.findall(r"^#{1,6} (.+)$", code, re.MULTILINE)
            require(anchor in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                               for h in headings}, href)
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-math", action="store_true")
    opts = parser.parse_args()
    pages = [ROOT / "README.md", ROOT / "README.zh-CN.md", ROOT / "CHANGELOG.md",
             *sorted((ROOT / "docs").rglob("*.md"))]
    texts = [validate(p) for p in pages]
    parsed = [expressions(s, p.relative_to(ROOT)) for s, p in zip(texts, pages)]
    require(parsed[0] and [x[1:] for x in parsed[0]] == [x[1:] for x in parsed[1]],
            "Bilingual formula drift")
    if opts.render_math:
        subprocess.run(["node", str(ROOT / "scripts/render_math.cjs")], check=True,
                       input=json.dumps(sum(parsed, [])), text=True)
    en, zh = texts[:2]
    check_claims(en, zh)
    for pattern in [r"\d+\.\d+", r"assets/[\w-]+\.svg"]:
        require(re.findall(pattern, en) == re.findall(pattern, zh), "Bilingual drift")
    require(sorted(x for x in links(en) if not x.startswith("#")) ==
            sorted(x for x in links(zh) if not x.startswith("#")), "Link parity")
    numbers = r"\d+(?:[.,]\d+)*"
    require(sorted(re.findall(numbers, en)) == sorted(re.findall(numbers, zh)),
            "Bilingual number mismatch")
    data = rows("seed_metrics.csv")
    for page in (en, zh):
        for label in ["C", "J", "V", "F"]:
            row = next(r for r in rows("performance.csv") if r["arm"] == label)
            both = mean(float(r["both"]) for r in data if r["arm"] == label)
            values = [float(row[c]) for c in ("single", "all4", "sd")] + [both, float(row["wrong"])]
            pattern = " | ".join([f"{values[0]:.2f}", f"{values[1]:.2f} ± {values[2]:.2f}",
                                  f"{values[3]:.2f}", f"{values[4]:.2f}"])
            require(pattern in page.replace("**", ""), f"Table mismatch {label}")
    assets = sorted((ROOT / "assets").glob("*.svg"))
    require(len(assets) == 7, "Expected seven figures")
    for svg in assets:
        tree = ET.parse(svg)
        require(tree.find(".//{*}title") is not None, svg)
        require(tree.find(".//{*}script") is None and tree.find(".//{*}image") is None, svg)
        bg = tree.find(".//{*}rect")
        require(bg.get("fill") == "#ffffff" and bg.get("width") == tree.getroot().get("width")
                and bg.get("height") == tree.getroot().get("height"), "Opaque figure background")
    print("PASS | Documentation links, math, bilingual results, metadata and seven standalone SVGs.")


if __name__ == "__main__":
    main()
