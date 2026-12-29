"""Draw seven self-contained SVGs. The MRI diagram is geometric and entirely synthetic."""
import argparse
import hashlib
import struct
import zlib
from math import log1p
from transitions import Transitions
import csv
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "assets")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
N, G, B, O = "#102d46", "#00796d", "#2c5d9d", "#b74d18"
S, L, W, A = "#50697e", "#d8e3ec", "#ffffff", "#eff8f6"
P, T = "#eef4fb", "#fff2e9"


def read(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


perf = {r["arm"]: r for r in read("performance")}
pairs = {r["test"]: r for r in read("exact_paired")}
external = {r["metric"]: r for r in read("full_paired") if r["compare"] == "F-C"}
seed = read("seed_metrics")


class Figure:
    def __init__(self, name, title, h, subtitle):
        self.name = name
        self.body = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.rect(0, 0, 1200, h, W)
        self.text(32, 43, title, 29, N, 700)
        self.text(32, 77, subtitle, 20, S)
        self.line(32, 97, 1168, 97, L, 2)

    def rect(self, x, y, w, h, color, radius=0):
        self.body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self, x, y, s, z=21, c=N, wt=400, anchor="start"):
        self.body.append(f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{wt}" fill="{c}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def mid(self, x, y, s, z=21, c=N, wt=400):
        self.text(x, y, s, z, c, wt, "middle")

    def line(self, x, y, u, v, c=L, w=2):
        self.body.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}" fill="none"/>')

    def arrow(self, x, y, u, v, c=G):
        import math
        a = math.atan2(v-y, u-x)
        self.line(x, y, u-8*math.cos(a), v-8*math.sin(a), c, 3)
        self.body.append(f'<path d="M0 0 L-13 -6 L-13 6 Z" transform="translate({u} {v}) rotate({math.degrees(a)})" fill="{c}"/>')

    def dot(self, x, y, c, r=7):
        self.body.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def brain(self, x, y, scale):
        self.body.append(f'<g transform="translate({x} {y}) scale({scale})">')
        self.rect(0, 0, 188, 184, N, 5)
        self.body.append('<ellipse cx="94" cy="92" rx="75" ry="82" stroke="#92a8b9" stroke-width="5" fill="#26425a"/>')
        for t in ["", 'translate(188 0) scale(-1 1)']:
            self.body.append(f'<g transform="{t}"><path d="M92 37 C85 8 42 39 41 58 Q18 80 35 111 C29 139 72 177 90 146Z" fill="#c5d0da"/>'
                             '<path d="M46 57 Q79 56 65 39 M36 90 Q60 89 58 78 T75 61 M37 112 Q72 120 53 136 M86 89 Q63 75 72 100 L84 110 M85 134 Q66 122 75 117" stroke="#74899c" stroke-width="5" stroke-linecap="round" fill="none"/></g>')
        self.dot(94, 111, W, 14)
        self.dot(94, 111, G, 9)
        self.body.append('</g>')

    def save(self):
        dest = args.out / (self.name + ".svg")
        data = "\n".join(self.body + ["</g></svg>", ""])
        if args.check:
            if data != dest.read_text(encoding="utf-8"):
                raise ValueError(f"Regenerate {dest.name}")
        else:
            dest.write_text(data, encoding="utf-8", newline="\n")


def motivation():
    f = Figure("01-motivation", "One image, two different diagnoses", 393,
               "Illustration only. The scan is a schematic and the responses are illustrative. Each prompt starts a fresh exchange.")
    f.brain(40, 118, 1.04)
    f.mid(138, 346, "Pituitary tumor", 22, G, 700)
    f.mid(138, 374, "Known label", 18, S)
    f.text(280, 139, "Question", 19, S, 700)
    f.text(895, 139, "Generated name", 19, S, 700)
    f.text(280, 196, "What type of lesion is this tumor?", 24, N, 700)
    f.arrow(742, 188, 860, 188, S)
    f.text(895, 196, "Pituitary tumor", 25, G, 700)
    f.line(280, 231, 1162, 231)
    f.text(280, 269, "Keep your answer short.", 23, B, 700)
    f.text(280, 303, "What type of lesion is this tumor?", 24, N, 700)
    f.arrow(742, 295, 860, 295, S)
    f.text(895, 303, "Meningioma", 25, O, 700)
    f.text(280, 365, "Only the response format changed. The clinical target stayed the same.", 21, S)
    f.save()


def framework():
    f = Figure("02-framework", "How paired expressions supervise one model", 508,
               "Training uses the verified name to choose a reference. The model generates a free answer at inference.")
    for x, text in [(32,"1   Expression pair"), (366,"2   Shared VLM"), (604,"3   Candidate scoring"), (921,"4   Margin transfer")]:
        f.text(x, 139, text, 22, N, 700)
    f.brain(32, 185, .46)
    for y, a, b, c in [(192,"A   Original","Name the tumor.",B),(270,"B   Paraphrase","Give a brief name.",G)]:
        f.text(138, y, a, 19, c, 700)
        f.text(138, y+29, b, 19)
    f.arrow(308, 209, 364, 231, B)
    f.arrow(308, 277, 364, 255, G)
    f.rect(368, 182, 177, 125, P, 6)
    f.mid(456, 224, "Janus-Pro-1B", 21, B, 700)
    f.mid(456, 259, "Shared LoRA", 20, N)
    f.mid(456, 287, "rank 48", 18, S)
    for y, c, label, a, b in [(198, B, "A", 145, 71), (274, G, "B", 85, 97)]:
        f.arrow(546, y+12, 593, y+12, c)
        f.text(606, y+17, label, 20, c, 700)
        f.rect(642, y-6, a, 13, G)
        f.rect(642, y+15, b, 13, O)
        f.arrow(822, y+11, 883, y+11, S)
    f.text(909, 214, "+1.40", 24, G, 700)
    f.text(910, 291, "−0.20", 24, O, 700)
    f.arrow(1007, 202, 1007, 281)
    f.text(1031, 230, "Detach A", 20, G, 700)
    f.text(1031, 260, "Guide B", 20, G, 700)
    f.dot(622, 332, G, 6)
    f.text(637, 339, "Gold", 18, S)
    f.dot(701, 332, O, 6)
    f.text(716, 339, "Best rival", 18, S)
    f.text(907, 339, "Illustrative margins", 18, S)
    f.rect(32, 361, 1136, 60, A, 4)
    f.text(47, 399, "Supervised loss on both answers", 21, N, 700)
    f.text(428, 399, "+", 24, G, 700)
    f.text(483, 399, "Asymmetric shortfall loss", 21, G, 700)
    f.arrow(791, 391, 884, 391)
    f.text(912, 399, "LoRA optimization", 21, N, 700)
    f.text(32, 471, "Inference", 22, N, 700)
    f.text(218, 471, "One image + one question", 22)
    f.arrow(538, 463, 592, 463)
    f.text(613, 471, "Updated VLM", 22)
    f.arrow(790, 463, 851, 463)
    f.text(874, 471, "Free text, no candidates", 22, G, 700)
    f.save()


def mechanism():
    f = Figure("03-gradient", "Equal margin losses can send different gradients", 498,
               "Illustrative scores are mean log probabilities over complete names. Arrows show the direction of gradient descent.")
    f.text(32, 140, "Candidate", 20, S, 700)
    f.text(32, 184, "Gold", 21, G, 700)
    f.text(32, 219, "Best rival", 21, O, 700)
    f.text(32, 259, "Margin × 3.686", 20, N, 700)
    for x, a, g, r, d in [(245,"A","−0.220","−0.600","+1.40"),(367,"B","−0.480","−0.426","−0.20")]:
        for y, v, c in [(140,a,S),(184,g,G),(219,r,O),(259,d,N)]:
            f.mid(x, y, v, 21, c, 700)
    f.line(32, 232, 423, 232)
    f.text(32, 315, "Gate open", 21, N, 700)
    f.text(32, 348, "1.40 > 0.25", 21, G)
    f.text(32, 389, "Shortfall = 1.40 − (−0.20) = 1.60", 20)
    f.text(32, 428, "Smooth L1 = 1.60 − 0.50 = 1.10", 20)
    f.text(32, 467, "Pair loss = (0 + 1.10) / 2 = 0.55", 21, G, 700)
    f.line(463, 121, 463, 465)
    for i, (m, label) in enumerate([
        ("Symmetric KL", "Both distributions move toward agreement."),
        ("Bidirectional margin", "Loss 0.55     ∂L/∂A = +0.50     ∂L/∂B = −0.50"),
        ("Asymmetric margin", "Loss 0.55     ∂L/∂A = 0             ∂L/∂B = −0.50")
    ]):
        y = 142 + i * 122
        f.text(500, y, m, 22, G if i==2 else N, 700)
        f.text(500, y+78, label, 20, S)
        f.text(500, y+43, "B   distribution" if not i else "B   −0.20", 20, O, 700)
        f.text(1155, y+43, "distribution   A" if not i else "+1.40   A", 20, B, 700, "end")
        f.arrow(655,y+35,809 if i<2 else 892,y+35,G)
        if i<2:
            f.arrow(991,y+35,843,y+35,B)
            f.line(500,y+99,1168,y+99)
        else:
            f.line(908, y+20, 908, y+50, B, 5)
            f.text(922,y+43,"stop-grad",20,B,700)
    f.save()

def main_results():
    f = Figure("04-results", "Changing the instruction without changing the diagnosis", 424,
               "Cheng development accuracy (%) after 2,016 mixed updates. Each of five runs contributes 576 four-answer groups.")
    for x, m, c in [(760,"Paired SFT",B),(955,"MATE-Med",G)]:
        f.dot(x, 129, c)
        f.text(x+16,136,m,19,c,700)
    for x in (0,20,40,60,80):
        u=290+8.6*x
        f.line(u,156,u,365)
        f.mid(u,394,str(x),18,S)
    f.mid(1093,169,"Change (pp)",19,S,700)
    for i,(key,label) in enumerate([("single","Individual"),("all4","Strict (all four)"),("new","Unseen, individual"),("both","Both unseen")]):
        y=186+55*i
        def score(arm):
            if key=="both":
                return mean(float(r[key]) for r in seed if r["arm"]==arm)
            return float(perf[arm][key])
        c, t = score("C"), score("F")
        x, z=290+8.6*c,290+8.6*t
        f.text(32,y+7,label,21,N,700)
        f.line(x,y,z,y,S,4)
        f.dot(x,y,B,6)
        f.dot(z,y,G,6)
        f.text(x-16,y+7,f"{c:.2f}",20,B,700,"end")
        f.text(z+16,y+7,f"{t:.2f}",20,G,700)
        f.mid(1093,y+13,f"+{t-c:.2f}",21,G,700)
    f.save()


def ablation():
    f = Figure("05-ablation", "Which part of the transfer rule matters?", 465,
               "Four objectives, five matched runs each. The two margin objectives differ only in the reference gradient.")
    for x, label in [(32,"Training objective"),(423,"Strict accuracy (%)"),(766,"Mean ± SD"),(972,"MATE-Med minus row")]:
        f.text(x,138,label,19,S,700)
    for a in (20,25,30,35,40,45,50):
        x=333+(a-20)*13
        f.mid(x,399,a,17,S)
        f.line(x,159,x,373)
    for i, (arm,name) in enumerate([("C","Paired SFT"),("J","Symmetric KL"),("V","Bidirectional margin"),("F","MATE-Med")]):
        y=183+i*56
        c = G if arm=="F" else B if arm=="C" else O if arm=="V" else S
        f.text(32,y+6,name,21,c,700)
        values=[float(r["strict"]) for r in seed if r["arm"]==arm]
        for j,v in enumerate(sorted(values)):
            f.dot(333+(v-20)*13, y+[-5,4,0,-5,5][j], c, 4.5)
        mu,sd=float(perf[arm]["all4"]),float(perf[arm]["sd"])
        x=333+(mu-20)*13
        f.line(x,y-14,x,y+14,N,3)
        f.mid(824,y+7,f"{mu:.2f} ± {sd:.2f}",20,c,700)
        delta=float(perf["F"]["all4"])-mu
        f.mid(1060,y+7,f"{delta:+.2f} pp" if arm!="F" else "Reference",20,c,700)
    f.text(32,440,"Dots are individual seeds. Vertical ticks are means. Patient-paired intervals and adjusted tests are in the results guide.",19,S)
    f.save()


def generalization():
    f=Figure("06-generalization","Where the gains transfer",532,
             "Left: paired comparisons with a short training budget. Right: external QA after the full schedule. Read the panels separately.")
    f.text(32,140,"A    Limited labels",23,N,700)
    f.text(32,174,"288 updates · strict accuracy (%)",20,S)
    f.text(641,140,"B    General medical QA",23,N,700)
    f.text(641,174,"2,016 updates · change from paired SFT (pp)",20,S)
    f.line(602,116,602,500)
    for x,t in [(193,"Paired SFT"),(370,"MATE-Med")]:
        c=B if t=="Paired SFT" else G
        f.dot(x,207,c)
        f.text(x+15,214,t,18,c,700)
    for i in [8,10,12,14,16]:
        x=162+(i-8)*48
        f.mid(x,426,i,16,S)
        f.line(x,234,x,404)
    for i,n in enumerate([6,12,24,48]):
        y=251+i*47
        f.text(32,y+7,f"{n} patients",19,N,700)
        a,b=[float(perf[m+str(n)]["all4"]) for m in "MU"]
        x,z=162+(a-8)*48,162+(b-8)*48
        f.line(x,y,z,y,S,3)
        f.dot(x,y,B)
        f.dot(z,y,G)
        f.text(x-15,y+6,f"{a:.2f}",18,B,700,"end")
        f.text(z+15,y+6,f"{b:.2f}",18,G,700)
    for v in (-1.5,-1,-.5,0,.5):
        x=1007+v*119
        f.line(x,224,x,406,S if v==0 else L,2)
        f.mid(x,426,f"{v:g}",16,S)
    for i,(k,label) in enumerate([("slake_OPEN","SLAKE Open"),("slake_CLOSED","SLAKE Closed"),("rad_OPEN","RAD Open"),("rad_CLOSED","RAD Closed")]):
        y=251+i*47
        f.text(641,y+7,label,19,N,700)
        a,b,d=[float(external[k][field]) for field in ("lo","hi","pp")]
        c=O if d<0 else G
        f.line(1007+119*a,y,1007+119*b,y,c,4)
        f.dot(1007+119*d,y,c)
        f.text(1167,y+7,f"{d:+.2f}",19,c,700,"end")
    f.text(32,476,"At fixed steps, more patients meant fewer repeats",19,S)
    f.text(32,504,"per slice. Absolute accuracy did not rise steadily.",19,S)
    f.text(641,476,"Lines show individual 95% intervals. No change",19,S)
    f.text(641,504,"passed the eight-test Holm correction.",19,S)
    f.save()


def transitions():
    t = Transitions.parse(read("transitions"))
    f = Figure("07-transitions", "Response correctness transition matrix", 738,
               f"Paired SFT vs. MATE-Med   /   {t.n:,} matched groups   /   Count and percentage within each row")
    f.text(32, 141, "Paired SFT", 21, N, 700)
    f.text(32, 168, "correct", 19, S)
    f.mid(443, 136, "Number of correct responses after MATE-Med", 22, N, 700)
    shades = [(222, 234, 245), (194, 221, 218), (248, 206, 186)]
    dark = [(65, 86, 106), (0, 111, 99), (173, 65, 37)]
    peak = max(map(max, t.cells))
    for j in range(5):
        f.mid(191 + j * 126, 173, j, 23, N, 700)
    for i, row in enumerate(t.cells):
        y = 187 + i * 93
        f.mid(72, y + 40, i, 25, N, 700)
        f.mid(72, y + 67, f"n={sum(row):,}", 17, S)
        for j, count in enumerate(row):
            x = 130 + j * 126
            kind = 0 if i == j else 1 if j > i else 2
            fraction = log1p(count) / log1p(peak)
            rgb = tuple(round(a + (b-a)*fraction) for a,b in zip(shades[kind], dark[kind]))
            def channel(v):
                return ((v/255 + .055)/1.055)**2.4 if v > 10 else v/3294.6
            lum = sum(w * channel(v) for w,v in zip((.2126,.7152,.0722),rgb))
            color = W if lum < .18 else "#071421"
            f.rect(x, y, 122, 89, "#%02x%02x%02x" % rgb, 3)
            f.mid(x + 61, y + 39, count, 29, color, 700)
            f.mid(x + 61, y + 68, f"{100 * count / sum(row):.1f}%", 20, color)
    f.line(797, 125, 797, 647)
    f.text(837, 146, "Four correct responses", 24, N, 700)
    for y, title, value, c in [
        (206, "Newly strict", f"{t.gained} groups", G),
        (320, "Previously three correct", f"{t.cells[3][4]} of {t.gained}  ({t.near_share:.2f}%)", G),
        (434, "Previously zero correct", f"{t.cells[0][4]} of {t.counts[0]} reached four", N),
        (548, "Lost strict status", f"{t.lost} groups", O)
    ]:
        f.text(837, y, title, 20, S)
        f.text(837, y+39, value, 25, c, 700)
    f.line(837, 610, 1166, 610)
    f.text(837, 645, f"Net change   {t.net:+d} groups", 24, N, 700)
    for x, label, c in [(34,"More correct",G),(255,"Unchanged count",S),(513,"Fewer correct",O)]:
        f.rect(x, 685, 19, 19, c, 3)
        f.text(x+29,702,label,19,N)
    f.text(837,702,"Shading uses log(1 + count).",19,S)
    f.save()
    if args.check:
        # Embed the exact vector source digest in the raster, independent of system fonts.
        svg = args.out / (f.name + ".svg")
        png = svg.with_suffix(".png").read_bytes()
        digest = hashlib.sha256(svg.read_text(encoding="utf-8").encode()).hexdigest().encode()
        pos = 8
        while pos < len(png):
            length = struct.unpack(">I", png[pos:pos + 4])[0]
            stop = pos + 8 + length
            if zlib.crc32(png[pos + 4:stop]) != struct.unpack(">I", png[stop:stop + 4])[0]:
                raise ValueError("Corrupt PNG chunk")
            pos = stop + 4
        if (not png.endswith(bytes.fromhex("0000000049454e44ae426082")) or
                png[:8] != bytes.fromhex("89504e470d0a1a0a") or
                struct.unpack(">II", png[16:24]) != (2400, 1476) or
                b"SVG-SHA256\0" + digest not in png):
            raise ValueError("Regenerate the transition PNG with node scripts/render_png.cjs")


for draw in (motivation, framework, mechanism, main_results, ablation, generalization, transitions):
    draw()
print("PASS | Seven SVG figures " + ("and PNG source digest verified." if args.check else "generated."))
