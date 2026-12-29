"""Offline validation of links, SVGs, bilingual parity and displayed numerical claims."""
import csv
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
    require(s.count("$$") % 2 == 0 and s.count("$") % 2 == 0, "Math delimiters")
    return s


def main():
    en, zh = [validate(ROOT / name) for name in ["README.md", "README.zh-CN.md"]]
    for doc in (ROOT / "docs").glob("*.md"):
        validate(doc)
    for pattern in [r"\d+\.\d+", r"assets/[\w-]+\.svg", r"\$\$[\s\S]+?\$\$"]:
        require(re.findall(pattern, en) == re.findall(pattern, zh), "Bilingual drift")
    require(sorted(x for x in links(en) if not x.startswith("#")) ==
            sorted(x for x in links(zh) if not x.startswith("#")), "Link parity")
    data = rows("seed_metrics.csv")
    for page in (en, zh):
        for label in ["C", "J", "V", "D", "F"]:
            row = next(r for r in rows("performance.csv") if r["arm"] == label)
            both = mean(float(r["both"]) for r in data if r["arm"] == label)
            values = [float(row[c]) for c in ("single", "all4", "sd")] + [both, float(row["wrong"])]
            pattern = " | ".join([f"{values[0]:.2f}", f"{values[1]:.2f} ± {values[2]:.2f}",
                                  f"{values[3]:.2f}", f"{values[4]:.2f}"])
            require(pattern in page.replace("**", ""), f"Table mismatch {label}")
    assets = sorted((ROOT / "assets").glob("*.svg"))
    require(len(assets) == 6, "Expected six figures")
    for svg in assets:
        tree = ET.parse(svg)
        require(tree.find(".//{*}title") is not None, svg)
        require(tree.find(".//{*}script") is None and tree.find(".//{*}image") is None, svg)
        bg = tree.find(".//{*}rect")
        require(bg.get("fill") == "#ffffff" and bg.get("width") == tree.getroot().get("width")
                and bg.get("height") == tree.getroot().get("height"), "Opaque figure background")
    print("PASS | Documentation links, bilingual results and six standalone SVGs.")


if __name__ == "__main__":
    main()
